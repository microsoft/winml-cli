# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Shared build pipeline utilities.

Provides the optimize-analyze loop and the stage runner
(optimize -> quantize -> compile -> finalize) reused by both
:func:`build_hf_model` and :func:`build_onnx_model`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec

from google.protobuf.message import DecodeError

from ..analyze import analyze_onnx
from ..compiler import compile_onnx
from ..onnx import copy_onnx_model, get_onnx_model_hash, is_quantized_onnx
from ..onnx.external_data import _rebuild_dependencies
from ..optim import optimize_onnx
from ..quant import quantize_onnx
from ..utils.manifest import (
    _PUBLICATION_MARKER,
    MANIFEST_FILENAME,
    WinMLManifest,
    _artifact_lock,
    _check_publication,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..config import WinMLBuildConfig

logger = logging.getLogger(__name__)

_STAGE_MARKER = ".winml-private-workspace"


def _input_paths(source: Path) -> set[Path]:
    """Protect both filesystem and ONNX's lexical resolution of the source."""
    resolved = source.resolve(strict=True)
    lexical_parent = Path(os.path.abspath(source)).parent  # noqa: PTH100
    roots = {source.parent, resolved.parent, lexical_parent}
    weights, contexts = _rebuild_dependencies(source)
    return {resolved} | {(root / name).resolve() for root in roots for name in weights | contexts}


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _same_contents(left: Path, right: Path) -> bool:
    """Compare live bytes without caching a result by size and timestamp."""
    if not left.is_file() or left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as current, right.open("rb") as staged:
        while chunk := current.read(1024 * 1024):
            if chunk != staged.read(len(chunk)):
                return False
        return not staged.read(1)


def _preserve_artifact_access(original: Path, staged: Path) -> None:
    """Apply the original file's access controls while the replacement is private."""
    before, after = original.stat(), staged.stat()
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes as wintypes

        security = ctypes.WinDLL("advapi32", use_last_error=True)
        get = security.GetFileSecurityW
        get.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.LPDWORD,
        ]
        get.restype = wintypes.BOOL
        apply = security.SetFileSecurityW
        apply.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID]
        apply.restype = wintypes.BOOL

        def descriptor(path: Path, flags: int) -> bytes:
            size = wintypes.DWORD()
            get(str(path), flags, None, 0, ctypes.byref(size))
            if not size.value:
                raise ctypes.WinError(ctypes.get_last_error())
            data = ctypes.create_string_buffer(size.value)
            if not get(str(path), flags, data, size, ctypes.byref(size)):
                raise ctypes.WinError(ctypes.get_last_error())
            return data.raw

        # Only request ownership changes when necessary. Fail closed if the
        # filesystem cannot preserve the original owner, group or DACL.
        for flags in (1, 2, 4):
            baseline = descriptor(original, flags)
            if baseline != descriptor(staged, flags):
                update = flags
                if flags == 4:
                    # Preserve SE_DACL_PROTECTED when setting the access list.
                    control = wintypes.WORD()
                    revision = wintypes.DWORD()
                    if not security.GetSecurityDescriptorControl(
                        baseline, ctypes.byref(control), ctypes.byref(revision)
                    ):
                        raise ctypes.WinError(ctypes.get_last_error())
                    update |= 0x80000000 if control.value & 0x1000 else 0x20000000
                if not apply(str(staged), update, baseline):
                    raise ctypes.WinError(ctypes.get_last_error())
                effective = descriptor(staged, flags)
                # SetFileSecurity can clear SE_DACL_AUTO_INHERITED (0x0400).
                # Compare all entries and protection bits, ignoring only that
                # inheritance history bit in SECURITY_DESCRIPTOR.Control.
                if effective != baseline and not (
                    flags == 4
                    and baseline[:3] == effective[:3]
                    and baseline[3] ^ effective[3] == 0x04
                    and baseline[4:] == effective[4:]
                ):
                    raise PermissionError(f"Cannot preserve access controls for {original}")
    else:
        if (before.st_uid, before.st_gid) != (after.st_uid, after.st_gid):
            os.chown(staged, before.st_uid, before.st_gid)
        if sys.platform == "linux":
            import errno

            key = "system.posix_acl_access"

            def access_acl(path: Path) -> bytes | None:
                try:
                    return os.getxattr(path, key)
                except OSError as error:
                    if error.errno not in (errno.ENOTSUP, errno.ENODATA):
                        raise
                    return None

            acl = access_acl(original)
            if acl is not None:
                os.setxattr(staged, key, acl)
            elif access_acl(staged) is not None:
                os.removexattr(staged, key)
        staged.chmod(stat.S_IMODE(before.st_mode))


def _stage_input(
    source: Path, stage: Path, output_dir: Path, reserved: set[Path]
) -> tuple[set[Path], set[Path], set[str]]:
    """Copy the graph and its loader-visible dependencies without consolidating weights."""
    inputs = stage.parent / "input"
    inputs.mkdir()
    base = Path(os.path.abspath(source)).parent  # noqa: PTH100
    # Other directories may be read-only. Check file identities before and
    # after copying so a concurrent source publication cannot mix generations.
    for attempt in range(2):
        try:
            graph_path = source.resolve(strict=True)
            resolved = {source: graph_path}
            versions = {source: source.stat()}
            shutil.copyfile(source, inputs / source.name)
            weights, contexts = _rebuild_dependencies(inputs / source.name)
            for name in weights | contexts:
                relative = Path(name)
                if relative.anchor or ".." in relative.parts or relative == Path(source.name):
                    raise ValueError(f"Invalid staged input dependency: {name}")
                versions[base / relative] = (base / relative).stat()
                resolved[base / relative] = (base / relative).resolve(strict=True)
            for path in versions:
                if path == source:
                    continue
                target = inputs / path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            if all(
                resolved[path] == path.resolve(strict=True)
                and os.path.samestat(before, after := path.stat())
                and before.st_size == after.st_size
                and before.st_mtime_ns == after.st_mtime_ns
                and _same_contents(
                    path, inputs / (source.name if path == source else path.relative_to(base))
                )
                for path, before in versions.items()
            ):
                break
        except FileNotFoundError:
            if attempt:
                raise
    else:
        raise ValueError(f"Input changed while taking a build snapshot: {source}. Retry the build.")

    in_place: set[Path] = set()
    for name in contexts:
        relative = Path(name)
        destination = output_dir / relative
        if destination in reserved or any(parent in reserved for parent in destination.parents):
            raise ValueError(f"External context conflicts with a build destination: {name}")
        target = inputs / relative
        if destination.exists():
            if not destination.samefile(base / relative) and not _same_contents(
                destination, target
            ):
                raise ValueError(f"Rebuild would replace a different context: {destination}")
            in_place.add(relative)
        sibling = stage / relative
        sibling.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, sibling)
    return in_place, set(resolved.values()), contexts


def _surviving_dependencies(
    output_dir: Path,
    excluded: set[Path],
    *,
    preflight: bool = False,
    targets: set[Path] | None = None,
) -> dict[Path, set[Path]]:
    """Protect surviving graphs, including nested aliases, relative to their own directory."""
    dependencies: dict[Path, set[Path]] = {}
    visited: set[Path] = set()

    def scan_error(error: OSError) -> None:
        if not (preflight and isinstance(error, FileNotFoundError)):
            raise error

    replacing = targets is not None and any(target.is_file() for target in targets)

    def directories() -> Iterator[tuple[Path, list[str], list[str]]]:
        yield from output_dir.walk(follow_symlinks=True, on_error=scan_error)
        if replacing:
            # An ancestor graph can reference a weight in this output directory.
            # Inspect direct children only, without walking unrelated subtrees.
            # A link can expose the output through another parent's graph.
            parents = (*output_dir.absolute().parents, *output_dir.resolve().parents)
            # A neighboring model can point at a stale stage via a sibling link.
            # Check immediate siblings only, without walking a shared volume.
            for parent in {output_dir.absolute().parent, output_dir.resolve().parent}:
                for peer in parent.glob("*/*.onnx", case_sensitive=False, recurse_symlinks=False):
                    if (
                        peer.is_symlink()
                        and peer.is_file()
                        and peer.parent.resolve() != output_dir.resolve()
                    ):
                        dependencies[peer] = {peer.resolve()}
            for parent in dict.fromkeys(parents):
                yield (
                    parent,
                    [],
                    [
                        p.name
                        for p in parent.glob("*")
                        if p.suffix.lower() in {".onnx", ".mlir", ".mlirbc"}
                    ],
                )

    for root, dirs, files in directories():
        # Follow links to catch aliases of a stage, but visit a directory only once.
        try:
            resolved_root = root.resolve(strict=True)
        except FileNotFoundError:
            if not preflight:
                raise
            dirs.clear()
            continue
        if resolved_root in visited:
            dirs.clear()
            continue
        visited.add(resolved_root)
        dirs[:] = [
            d
            for d in dirs
            if not (d.startswith(".winml-rebuild-") and (root / d / _STAGE_MARKER).is_file())
        ]
        for name in files:
            graph = root / name
            if replacing and graph.suffix.lower() in {".mlir", ".mlirbc"}:
                if targets is not None and graph not in targets and graph.is_file():
                    from ..session.runtime_session import _cgc_external_tensors

                    try:
                        tensors = _cgc_external_tensors(graph)
                    except Exception as error:
                        raise ValueError(
                            f"Cannot verify conversion dependencies of {graph}"
                        ) from error
                    resolved = graph.resolve()
                    retained = {resolved}
                    for parent in {graph.parent, resolved.parent}:
                        retained.update((parent / tensor.file).resolve() for tensor in tensors)
                    dependencies[graph] = retained
                continue
            if graph.suffix.lower() != ".onnx" or graph in excluded or not graph.is_file():
                continue
            resolved = graph.resolve()
            retained = {resolved}
            try:
                weights, contexts = _rebuild_dependencies(graph)
            except FileNotFoundError:
                if not preflight:
                    raise
                # All staged writes are checked again under the publication lock.
                continue
            except (DecodeError, ValueError):
                pass  # A malformed sibling may still alias a stage path.
            else:
                for parent in {graph.parent, resolved.parent}:
                    retained.update((parent / loc).resolve() for loc in weights | contexts)
            dependencies[graph] = retained
    return dependencies


# A third-party build stage can change the process working directory.
# WinML itself uses explicit paths so concurrent readers keep their own inputs.
_BUILD_CWD_LOCK = threading.RLock()
_P = ParamSpec("_P")


def _check_source_identity(source: Path | None, expected: str | None) -> None:
    """Recheck a cache identity while the caller holds the artifact lock."""
    if source is not None and expected is not None:
        _check_publication(source.parent, graph=source)
        if get_onnx_model_hash(source, strict=True) != expected:
            raise ValueError(f"Source changed after configuration: {source}. Retry the build.")


def _check_build_paths(output_dir: Path, source: Path | None = None) -> None:
    """Check relative paths before config validation while the working directory is stable."""
    with _BUILD_CWD_LOCK, _artifact_lock(output_dir, graph=source):
        if source is not None:
            if not source.exists():
                raise FileNotFoundError(f"ONNX file not found: {source}")
            if not source.is_file():
                raise ValueError(f"ONNX path is not a file: {source}")
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError(f"Output path exists but is not a directory: {output_dir}")


def _serialize_workspaces(
    workspace: Callable[_P, Iterator[Path]],
) -> Callable[_P, Iterator[Path]]:
    """Guard the yielded stages as well as workspace setup and cleanup."""

    @wraps(workspace)
    def locked(*args: _P.args, **kwargs: _P.kwargs) -> Iterator[Path]:
        with _BUILD_CWD_LOCK:
            yield from workspace(*args, **kwargs)

    return locked


@contextmanager
@_serialize_workspaces
def _build_workspace(
    output_dir: Path,
    *,
    prefix: str,
    stage_prefix: str,
    config: WinMLBuildConfig,
    rebuild: bool,
    source: Path | None = None,
    metadata: tuple[Path, ...] = (),
    skip_optimize: bool = False,
    max_iterations: int = 3,
    skip_build: bool = False,
    expected_source_hash: str | None = None,
) -> Iterator[Path]:
    """Check all known writes and keep dependencies of the input and surviving graphs.

    Remove stale artifacts only for this build. Compilers can choose additional
    filenames at runtime, so defer all changes until their full bundle is known.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    optimized = output_dir / f"{stage_prefix}optimized.onnx"
    quantized = output_dir / f"{stage_prefix}quantized.onnx"
    compiled = output_dir / f"{stage_prefix}compiled.onnx"
    final = output_dir / f"{prefix}model.onnx"
    analyze_result_path = output_dir / f"{prefix}analyze_result.json"
    stages = {optimized, quantized, compiled, final}
    if source is None:
        export = output_dir / f"{prefix}export.onnx"
        stages.add(export)
        metadata += (export.with_name(f"{export.stem}_htp_metadata.json"),)
    if any(stage.parent != output_dir for stage in stages):
        raise ValueError("Build artifacts must be directly inside the output directory.")

    sidecars = {stage: stage.with_suffix(".onnx.data") for stage in stages}
    cleanup = stages.copy()
    if source is not None:
        cleanup.update(sidecars.values())

    compiling = not skip_build and config.compile is not None
    # Only CLI callers declare conversion outputs. A library config may also
    # carry conversion options without actually running an exporter.
    converting = any(path.suffix.lower() in {".mlir", ".mlirbc"} for path in metadata)
    if not rebuild and not converting:
        with _artifact_lock(output_dir, graph=final):
            if final.is_file():
                _check_source_identity(source, expected_source_hash)
                yield output_dir
                return
    protected: set[Path] = set()
    prequantized = False
    if source is not None:
        with _artifact_lock(source.parent, graph=source):
            resolved = source.resolve()
            if rebuild and any(resolved == stage.resolve() for stage in stages):
                raise ValueError(
                    "Input model would be overwritten. Choose another output directory."
                )
            protected.update(_input_paths(source))
            prequantized = is_quantized_onnx(source)

    if not rebuild and converting:
        with _artifact_lock(output_dir, graph=final):
            cached = final.is_file()
            if cached:
                _check_source_identity(source, expected_source_hash)
                for retained in _surviving_dependencies(output_dir, set()).values():
                    protected.update(retained)
                for path in metadata:
                    if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
                        raise ValueError(f"Cannot overwrite a linked build destination: {path}")
                    if path.resolve() in protected:
                        raise ValueError(f"Conversion would overwrite a protected file: {path}")
        if cached:
            # The converter takes its own snapshot and rechecks it at publication.
            yield output_dir
            return

    active = stages.copy()
    if skip_build:
        active.remove(optimized)
    if skip_build or config.quant is None or prequantized:
        active.remove(quantized)
    manifest_path = output_dir / f"{prefix}{MANIFEST_FILENAME}"
    track_artifacts = compiling or converting or manifest_path.is_file()
    if track_artifacts and manifest_path not in metadata:
        metadata += (manifest_path,)
    if not compiling:
        active.remove(compiled)
    else:
        metadata += (
            output_dir / "compile.log",
            compiled.with_name(f"{compiled.name}.publish.lock"),
        )
        if config.compile is not None and not config.compile.ep_config.embed_context:
            metadata += (compiled.with_suffix(".bin"),)
    if (
        config.auto
        and max_iterations > 0
        and not skip_build
        and not skip_optimize
        and not (prequantized and not config.is_cgc)
    ):
        metadata += (analyze_result_path,)

    active_sidecars = {sidecars[stage] for stage in active}
    writes = {path.resolve() for path in (*active, *active_sidecars, *metadata)}
    if source is not None and source.resolve() in writes:
        raise ValueError("Input model would be overwritten. Choose another output directory.")
    if protected & writes:
        raise ValueError("Input weights would be overwritten. Choose another output directory.")
    for target in (*metadata, *(active_sidecars - cleanup)):
        if target.is_symlink() or (target.exists() and target.stat().st_nlink > 1):
            raise ValueError(f"Cannot overwrite a linked build destination: {target}")

    excluded = stages if rebuild else active
    for graph, retained in _surviving_dependencies(output_dir, set(), preflight=True).items():
        if graph in excluded:
            if not rebuild:
                if graph == final:
                    raise ValueError(f"Another build published {graph}. Retry the build.")
                raise ValueError(
                    f"First build would overwrite an unrelated graph: {graph}. "
                    "Choose another directory or use --rebuild (rebuild=True) for a previous build."
                )
            continue
        if retained & writes:
            raise ValueError(
                f"Rebuild would overwrite files used by {graph}. Choose another output directory."
            )
        protected.update(retained)

    stale = {path for path in cleanup if path.resolve() not in protected}
    for path in stale | set(metadata) | active_sidecars:
        if path.exists(follow_symlinks=False) and not path.is_file():
            raise ValueError(f"Build destination is not a regular file: {path}")
    plan = _StagedRebuild(
        output_dir,
        protected,
        stale,
        set(),
        coordinate=True,
        source=source,
        new_final=None if rebuild else final,
        expected_source_hash=expected_source_hash,
    )
    reserved = stages | active_sidecars | set(metadata)
    with plan.stage(
        reserved=reserved,
        manifest_path=manifest_path,
    ) as staging:
        # Preserve a first-build input copy only for standalone output directories.
        if source is not None and not rebuild and not prefix:
            copy = output_dir / source.name
            data = copy.with_name(copy.name + ".data")
            if copy not in reserved and not any(
                path.exists(follow_symlinks=False)
                for path in (copy, data, staging / copy.name, staging / data.name)
            ):
                copy_onnx_model(staging.parent / "input" / source.name, staging / copy.name)
                plan.input_copy = copy
        yield staging
        if (
            track_artifacts
            and not (staging / manifest_path.name).exists()
            and (staging / final.name).is_file()
        ):
            # CLI builds also need a durable record for provider-selected aliases.
            WinMLManifest(
                source="onnx" if source is not None else "hf",
                final_artifact=final.name,
                task=config.loader.task if config.loader else None,
                cache_key=prefix.removesuffix("_") or None,
            ).save(staging / manifest_path.name)


@dataclass
class _StagedRebuild:
    """Check the entire provider-generated bundle before changing any previous stage."""

    output_dir: Path
    protected: set[Path]
    stale: set[Path]
    skip: set[Path]
    coordinate: bool = False
    source: Path | None = None
    # A first build cannot claim a pre-existing stage by its name alone.
    new_final: Path | None = None
    input_copy: Path | None = None
    verify_snapshot: bool = False
    expected_source_hash: str | None = None
    conversion_input: Path | None = None

    def _check_target(self, target: Path) -> None:
        if self.new_final is not None and self.new_final.is_file():
            raise ValueError(f"Another build published {self.new_final}. Retry the build.")
        relative = target.relative_to(self.output_dir)
        if not relative.parts or ".." in relative.parts:
            raise ValueError(f"Invalid build destination: {target}")
        if any(part.casefold() == _PUBLICATION_MARKER for part in relative.parts):
            raise ValueError(f"Build destination is reserved for publication: {target}")
        current = self.output_dir
        for part in relative.parts:
            current /= part
            if current.is_symlink() or current.is_junction():
                raise ValueError(f"Cannot publish through a linked build destination: {current}")
            if current != target and current.exists() and not current.is_dir():
                raise ValueError(f"Build destination parent is not a directory: {current}")
        resolved = target.resolve()
        if not resolved.is_relative_to(self.output_dir.resolve()) or resolved in self.protected:
            raise ValueError(f"Rebuild would overwrite a protected file: {target}")
        if target.exists():
            if not target.is_file() or target.stat().st_nlink > 1:
                raise ValueError(f"Cannot replace a linked or non-file destination: {target}")
            if target.suffix.lower() == ".onnx" and (
                self.new_final is not None or target not in self.stale
            ):
                raise ValueError(
                    f"Rebuild would overwrite an unrelated graph: {target}. "
                    "Choose another directory or use --rebuild (rebuild=True) for a previous build."
                )

    def _artifacts(self, stage: Path) -> dict[Path, Path]:
        if stage.is_symlink() or stage.is_junction():
            raise ValueError(f"Cannot publish from a linked staging directory: {stage}")
        files: dict[Path, Path] = {}
        pending = [stage]
        while pending:
            for path in pending.pop().iterdir():
                if path.is_symlink() or path.is_junction():
                    raise ValueError(f"Cannot publish a linked build artifact: {path}")
                if path.is_dir():
                    pending.append(path)
                    continue
                relative = path.relative_to(stage)
                if relative in self.skip:
                    continue
                if not path.is_file():
                    raise ValueError(f"Build artifact is not a regular file: {path}")
                if path.stat().st_nlink > 1:
                    # Restoring permissions would also modify the other links.
                    raise ValueError(f"Cannot publish a linked build artifact: {path}")
                files[self.output_dir / relative] = path
        # Only the declared stage graphs belong to the build. Compiler work
        # graphs and their private weights would look like neighbors next time.
        private: set[Path] = set()
        required: set[Path] = set()
        for target, path in files.items():
            if path.name.lower().endswith((".lock", ".onnx.meta.json")):
                private.add(path.resolve())
            if path.suffix.lower() != ".onnx":
                continue
            if target not in self.stale and target != self.input_copy:
                private.add(path.resolve())
                private.add(path.with_name(path.name + ".data").resolve())
            try:
                weights, contexts = _rebuild_dependencies(path)
            except (DecodeError, ValueError):
                continue
            if target in self.stale or target == self.input_copy:
                required.update((path.parent / name).resolve() for name in weights | contexts)
            else:
                # Context binaries can also be stable aliases of public generations.
                private.update((path.parent / name).resolve() for name in weights)
        private.difference_update(required)
        return {target: path for target, path in files.items() if path.resolve() not in private}

    @contextmanager
    def _locked(self, *, publish: bool = False) -> Iterator[None]:
        if not self.coordinate:
            yield
            return
        directory = self.output_dir if publish or self.source is None else self.source.parent
        with _artifact_lock(directory, publish=publish, graph=self.source):
            yield

    @contextmanager
    def stage(
        self,
        *,
        reserved: set[Path] | None = None,
        manifest_path: Path | None = None,
    ) -> Iterator[Path]:
        """Build privately on the destination volume and restore previous files on failure."""
        temporary = tempfile.mkdtemp(dir=self.output_dir, prefix=".winml-rebuild-")
        try:
            (Path(temporary) / _STAGE_MARKER).touch()
            stage = Path(temporary) / "artifacts"
            stage.mkdir()
            contexts: set[str] = set()
            if self.source is not None:
                # Copy the graph and dependencies from one published generation.
                with self._locked():
                    _check_source_identity(self.source, self.expected_source_hash)
                    shared, accepted, contexts = _stage_input(
                        self.source, stage, self.output_dir, reserved or self.stale
                    )
                    # Snapshot retries can have selected a newer source generation.
                    _check_source_identity(self.source, self.expected_source_hash)
                    self.skip.update(shared)
                    self.protected.update(accepted)
            yield stage

            for name in contexts:
                if not _same_contents(stage / name, stage.parent / "input" / name):
                    raise ValueError(f"Provider replaced a shared input dependency: {name}")
            files = self._artifacts(stage)
            # Hash auxiliary outputs only. Standard stage ownership is determined
            # by the build plan and the previously published graphs.
            manifest = None
            artifacts: dict[str, str | None] = {}
            if manifest_path is not None and manifest_path in files:
                manifest = WinMLManifest.load(files[manifest_path])
                for dest, payload in files.items():
                    # Cached conversion needs evidence before replacing any of
                    # its graph, metadata or weight files on a subsequent run.
                    standard = dest in (reserved or ()) or dest == self.input_copy
                    converted = dest.name.endswith((".mlir", ".mlir.data", "_metadata.json"))
                    digest = None if standard and not converted else _file_digest(payload)
                    artifacts[dest.relative_to(self.output_dir).as_posix()] = digest
            targets = set(files)
            if self.new_final is None:
                targets.update(self.stale - {self.output_dir / p for p in self.skip})
            for target in targets:
                self._check_target(target)

            # Different cache keys can publish the same provider-selected filename.
            with self._locked(publish=True):
                if manifest_path is not None and manifest is None and manifest_path.exists():
                    raise ValueError(
                        f"Build manifest changed during staging: {manifest_path}. Retry the build."
                    )
                # An input link or the graph's dependencies can change while
                # the compiler is using its private snapshot.
                if self.source is not None:
                    self.protected.update(_input_paths(self.source))
                if self.conversion_input is not None:
                    self.protected.update(_input_paths(self.conversion_input))
                if self.verify_snapshot and self.source is not None:
                    inputs = stage.parent / "input"
                    for snapshot in inputs.rglob("*"):
                        live = self.source.parent / snapshot.relative_to(inputs)
                        if snapshot.is_file() and not _same_contents(live, snapshot):
                            raise ValueError(f"Cached model changed during conversion: {live}")
                if self.input_copy is not None and self.input_copy.exists(follow_symlinks=False):
                    raise ValueError(
                        f"Build would overwrite a concurrent input copy: {self.input_copy}"
                    )
                for relative in self.skip:
                    target = self.output_dir / relative
                    snapshot = stage.parent / "input" / relative
                    if not _same_contents(target, snapshot):
                        raise ValueError(f"Input context changed during build: {target}")
                # A competing build may have published a graph since preflight.
                excluded = {p for p in self.stale & targets if p.suffix.lower() == ".onnx"}
                owned = set(reserved or ())
                claims: dict[Path, set[str]] = {}
                peers: list[Path] = []
                surviving = _surviving_dependencies(self.output_dir, set(), targets=targets)
                for graph, dependencies in surviving.items():
                    if graph in excluded:
                        owned.update(dependencies)
                        continue
                    self.protected.update(dependencies)
                    if graph.name.endswith("model.onnx"):
                        peers.append(graph)
                for graph in peers:
                    prefix = graph.name.removesuffix("model.onnx")
                    peer = graph.with_name(prefix + MANIFEST_FILENAME)
                    if peer == manifest_path or not peer.is_file(follow_symlinks=False):
                        continue
                    other = WinMLManifest._try_load(peer)
                    if other is None or other.final_artifact != graph.name:
                        continue
                    recorded = other.extras.get("published_artifacts")
                    if isinstance(recorded, dict):
                        root = peer.parent.resolve()
                        for name, digest in recorded.items():
                            path = Path(name)
                            if (
                                isinstance(digest, str)
                                and not path.anchor
                                and ".." not in path.parts
                            ):
                                claims.setdefault(root / path, set()).add(digest)
                previous: dict[str, Any] = {}
                if (
                    manifest is not None
                    and manifest_path is not None
                    and self.new_final is None
                    and manifest_path.is_file()
                ):
                    prior = WinMLManifest._try_load(manifest_path)
                    if prior is not None and prior.final_artifact == manifest.final_artifact:
                        recorded = prior.extras.get("published_artifacts")
                        if isinstance(recorded, dict):
                            previous = recorded
                # A different compiler can leave previous auxiliary files untouched.
                # Check the live digest when a later build attempts to replace one.
                for key, digest in previous.items():
                    if isinstance(digest, str):
                        artifacts.setdefault(key, digest)
                # Only trust entries matching a staged target and its prior bytes.
                # Never use manifest paths to choose files for cleanup.
                if reserved is not None:
                    for target in targets.copy():
                        relative = target.relative_to(self.output_dir)
                        digests = claims.get(target.resolve())
                        if not digests or not target.is_file():
                            continue
                        current = _file_digest(target)
                        if current not in digests:
                            continue
                        if target in files and artifacts.get(relative.as_posix()) != current:
                            raise ValueError(f"Build would overwrite a shared file: {target}")
                        # Reuse the existing bytes but keep this build's manifest entry.
                        files.pop(target, None)
                        targets.remove(target)
                    for target in list(files):
                        if not target.exists():
                            continue
                        key = target.relative_to(self.output_dir).as_posix()
                        digest = previous.get(key)
                        if not digest and (target in owned or target.resolve() in owned):
                            continue
                        self._check_target(target)
                        if digest and digest == _file_digest(target):
                            continue
                        if not _same_contents(target, files[target]):
                            raise ValueError(f"Build would overwrite an unrelated file: {target}")
                        del files[target]
                        targets.discard(target)
                if manifest is not None and manifest_path is not None:
                    manifest.extras["published_artifacts"] = artifacts
                    manifest.save(files[manifest_path])
                elif self.verify_snapshot and self.source is not None:
                    # A cached CLI conversion publishes only converted files and
                    # its ownership record. Keep the cached graph's other metadata.
                    prefix = self.source.name.removesuffix("model.onnx")
                    record = self.source.with_name(prefix + MANIFEST_FILENAME)
                    self._check_target(record)
                    prior = WinMLManifest.load(record) if record.exists() else WinMLManifest()
                    if prior.final_artifact not in (None, self.source.name):
                        raise ValueError(f"Manifest belongs to a different graph: {record}")
                    prior.final_artifact = self.source.name
                    recorded = prior.extras.setdefault("published_artifacts", {})
                    if not isinstance(recorded, dict):
                        raise ValueError(f"Invalid artifact ownership in {record}")
                    for target in targets:
                        self._check_target(target)
                        key = target.relative_to(self.output_dir).as_posix()
                        if target.exists() and recorded.get(key) != _file_digest(target):
                            raise ValueError(f"Cannot replace an unowned conversion file: {target}")
                        if target in files:
                            recorded[key] = _file_digest(files[target])
                        else:
                            recorded.pop(key, None)
                    files[record] = stage / record.name
                    targets.add(record)
                    prior.save(files[record])
                self._publish(files, targets)
        finally:
            try:
                # Keep publisher scans out while the workspace marker disappears.
                # A shared lock still allows model loads and other cleanups.
                with self._locked():
                    shutil.rmtree(temporary)
            except (OSError, RuntimeError):
                logger.warning("Could not clean build workspace %s", temporary, exc_info=True)

    def _publish(self, files: dict[Path, Path], targets: set[Path]) -> None:
        for target in targets:
            self._check_target(target)
        for directory in {target.parent for target in targets} - {self.output_dir}:
            _check_publication(directory)
        # Staging is removed on every exit. Keep originals outside it until
        # publication or rollback completes, with paths intact for recovery.
        backup_dir: Path | None = None
        cleanup_backups = False
        marker = self.output_dir / _PUBLICATION_MARKER
        marker_created = False
        errors: list[str] = []
        undo: dict[Path, Path | None] = {}
        created: list[Path] = []
        try:
            # A killed writer releases its lock without running rollback. Persist
            # the recovery information before the first rename, even on fresh builds.
            originals = {target for target in targets if target.exists()}
            with marker.open("x", encoding="utf-8") as journal:
                marker_created = True
                if originals:
                    backup_dir = Path(
                        tempfile.mkdtemp(dir=self.output_dir, prefix=".winml-rebuild-backup-")
                    )
                json.dump(
                    {
                        "backup": backup_dir.name if backup_dir else None,
                        "targets": sorted(
                            t.relative_to(self.output_dir).as_posix() for t in targets
                        ),
                        "originals": sorted(
                            t.relative_to(self.output_dir).as_posix() for t in originals
                        ),
                    },
                    journal,
                )
                journal.flush()
                os.fsync(journal.fileno())
            if backup_dir is not None:
                for target in originals:
                    saved = backup_dir / target.relative_to(self.output_dir)
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    # An interrupt can arrive after the rename but before Python resumes.
                    undo[target] = saved
                    target.replace(saved)
            # Publish binaries and weights before the graphs that reference them.
            for target in sorted(files, key=lambda p: p.suffix.lower() == ".onnx"):
                for relative in reversed(target.relative_to(self.output_dir).parents):
                    parent = self.output_dir / relative
                    if not parent.exists():
                        parent.mkdir()
                        created.append(parent)
                original = undo.setdefault(target, None)
                if original is not None:
                    _preserve_artifact_access(original, files[target])
                elif sys.platform == "win32":
                    # Same-volume renames retain the private workspace's DACL.
                    # Sample the inherited ACL using an empty file in the destination.
                    with tempfile.NamedTemporaryFile(
                        dir=target.parent, delete_on_close=False
                    ) as probe:
                        probe.close()
                        _preserve_artifact_access(Path(probe.name), files[target])
                files[target].replace(target)
        except BaseException as failure:
            for target, original in reversed(undo.items()):
                try:
                    if original is None:
                        # Only an absent staged file means the new rename committed.
                        try:
                            files[target].lstat()
                        except FileNotFoundError:
                            target.unlink(missing_ok=True)
                    else:
                        try:
                            original.lstat()
                        except FileNotFoundError:
                            # A failed backup rename left the original in place.
                            if not target.is_file():
                                raise
                        else:
                            original.replace(target)
                except OSError as error:
                    action = f"restore {target} from {original}" if original else f"remove {target}"
                    errors.append(f"{action}: {error}")
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except OSError as error:
                    errors.append(f"remove {directory}: {error}")
            if errors:
                raise OSError(
                    f"{failure}, rollback incomplete: {', '.join(errors)}. "
                    f"Inspect {marker} and restore the previous bundle before retrying."
                ) from failure
            cleanup_backups = True
            raise
        else:
            cleanup_backups = True
        finally:
            if marker_created and cleanup_backups:
                try:
                    marker.unlink()
                except OSError as error:
                    raise OSError(
                        f"Could not clear {marker}. Verify the bundle and remove the marker "
                        "before retrying."
                    ) from error
            # Preserve originals when rollback is incomplete. A cleanup failure
            # after a successful swap or restoration must not change its result.
            if backup_dir is not None and cleanup_backups:
                try:
                    shutil.rmtree(backup_dir)
                except OSError:
                    logger.warning("Could not clean build backups in %s", backup_dir, exc_info=True)


@dataclass
class StagesResult:
    """Outcome of :func:`run_build_stages`.

    Bundles the fields both build entry points need to persist into their
    build manifest and return via :class:`BuildResult`.
    """

    current_path: Path
    is_pre_quantized: bool
    stages_completed: list[str] = field(default_factory=list)
    stages_skipped: list[str] = field(default_factory=list)
    stage_timings: dict[str, float] = field(default_factory=dict)
    analyze_iterations: int = 0
    analyze_unsupported_nodes: int = 0
    analyze_details: dict = field(default_factory=dict)
    quant_result: Any = None


def run_build_stages(
    *,
    current_path: Path,
    optimized_path: Path,
    quantized_path: Path,
    compiled_path: Path,
    final_path: Path,
    config: WinMLBuildConfig,
    config_path: Path,
    ep: str | None = None,
    device: str | None = None,
    hack_max_optim_iterations: int = 3,
    skip_optimize: bool = False,
    allow_unsupported_nodes: bool = False,
    analyze_result_path: Path | None = None,
    onnx_kwargs: dict[str, Any] | None = None,
) -> StagesResult:
    """Run the shared build stages: optimize -> quantize -> compile -> finalize.

    Extracted from :func:`build_hf_model` and :func:`build_onnx_model` per
    the FIXMEs in ``build/hf.py`` and ``build/onnx.py``. Behaviour is
    identical to the previous inline blocks.

    Args:
        current_path: Path to the ONNX model at the start of the stages
            (post-export for HF, post-copy for ONNX). Mutated in place as
            the pipeline advances.
        optimized_path: Destination path for the optimize stage.
        quantized_path: Destination path for the quantize stage.
        compiled_path: Destination path for the compile stage.
        final_path: Destination for the finalize stage (``model.onnx``).
        config: Full build config; ``config.optim`` / ``config.quant`` /
            ``config.compile`` gate the individual stages.
        config_path: Where the resolved config is persisted after
            optimize (autoconf may have expanded ``config.optim``).
        ep, device: Passed through to :func:`run_optimize_analyze_loop`.
        hack_max_optim_iterations: Max analyzer autoconf rounds.
        skip_optimize: When True, bypasses optimize.
        onnx_kwargs: ONNX-level kwargs forwarded to optimize/quantize.
    """
    onnx_kwargs = onnx_kwargs or {}
    result = StagesResult(
        current_path=current_path,
        is_pre_quantized=is_quantized_onnx(current_path),
    )

    # =========================================================================
    # OPTIMIZE + ANALYZE
    # =========================================================================
    if result.is_pre_quantized or skip_optimize:
        if result.is_pre_quantized:
            logger.info("Pre-quantized model detected (QDQ nodes present).")
        else:
            logger.info("Optimize skipped (skip_optimize=True).")
        result.stages_skipped.append("optimize")
        (
            result.current_path,
            _,
            result.analyze_iterations,
            result.analyze_unsupported_nodes,
            result.analyze_details,
        ) = run_optimize_analyze_loop(
            model_path=result.current_path,
            optimized_path=optimized_path,
            config=config,
            ep=ep,
            device=device,
            max_optim_iterations=hack_max_optim_iterations,
            allow_unsupported_nodes=allow_unsupported_nodes,
            skip_optimize=True,
            analyze_output_path=analyze_result_path,
            **onnx_kwargs,
        )
    else:
        logger.info("Optimizing ONNX model...")
        (
            result.current_path,
            opt_elapsed,
            result.analyze_iterations,
            result.analyze_unsupported_nodes,
            result.analyze_details,
        ) = run_optimize_analyze_loop(
            model_path=result.current_path,
            optimized_path=optimized_path,
            config=config,
            ep=ep,
            device=device,
            max_optim_iterations=hack_max_optim_iterations,
            allow_unsupported_nodes=allow_unsupported_nodes,
            analyze_output_path=analyze_result_path,
            **onnx_kwargs,
        )
        result.stage_timings["optimize"] = opt_elapsed
        result.stages_completed.append("optimize")
        logger.info("Optimize done (%.1fs) -> %s", opt_elapsed, optimized_path)

    # Persist config AFTER autoconf — includes discovered optimization flags
    config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    logger.debug("Config persisted: %s", config_path)

    # =========================================================================
    # QUANTIZE (optional — config.quant=None means skip)
    # =========================================================================
    if result.is_pre_quantized:
        if "quantize" not in result.stages_skipped:
            result.stages_skipped.append("quantize")
        logger.info("Quantize skipped (pre-quantized model)")
    elif config.quant is not None:
        # Defensive fallback: catches the edge case where a direct caller
        # provides config.quant != None but the model already has QDQ nodes.
        if is_quantized_onnx(result.current_path):
            logger.warning(
                "Model already contains QDQ nodes, skipping quantization. "
                "Set config.quant=None to silence this warning."
            )
            result.stages_skipped.append("quantize")
        else:
            logger.info("Quantizing model...")
            t0 = time.monotonic()
            result.quant_result = quantize_onnx(
                model_path=result.current_path,
                output_path=quantized_path,
                config=config.quant,
                **onnx_kwargs,
            )
            if not result.quant_result.success:
                errors = (
                    ", ".join(result.quant_result.errors)
                    if result.quant_result.errors
                    else "Unknown"
                )
                raise RuntimeError(f"Quantization failed: {errors}")
            result.current_path = quantized_path
            result.stage_timings["quantize"] = time.monotonic() - t0
            result.stages_completed.append("quantize")
            logger.info(
                "Quantize done (%.1fs) -> %s",
                result.stage_timings["quantize"],
                quantized_path,
            )
    else:
        result.stages_skipped.append("quantize")
        logger.info("Quantize skipped (config.quant is None)")

    # =========================================================================
    # COMPILE (optional — config.compile=None means skip)
    # =========================================================================
    if config.compile is not None:
        logger.info("Compiling model...")
        t0 = time.monotonic()
        compile_result = compile_onnx(
            model_path=result.current_path,
            output_path=compiled_path,
            config=config.compile,
        )
        if hasattr(compile_result, "success") and not compile_result.success:
            errors = ", ".join(compile_result.errors) if compile_result.errors else "Unknown"
            raise RuntimeError(f"Compilation failed: {errors}")
        if compile_result.output_path and Path(compile_result.output_path) != compiled_path:
            copy_onnx_model(compile_result.output_path, compiled_path)
        if compiled_path.exists():
            result.current_path = compiled_path
        result.stage_timings["compile"] = time.monotonic() - t0
        result.stages_completed.append("compile")
        logger.info(
            "Compile done (%.1fs) -> %s", result.stage_timings["compile"], result.current_path
        )
    else:
        result.stages_skipped.append("compile")
        logger.info("Compile skipped (config.compile is None)")

    # =========================================================================
    # FINALIZE — Copy last stage output as model.onnx
    # =========================================================================
    if result.current_path != final_path:
        copy_onnx_model(result.current_path, final_path)
    result.current_path = final_path

    return result


def ensure_pre_quantized_stamped(
    config: WinMLBuildConfig, onnx_path: Path, *, force: bool = False
) -> None:
    """Stamp ``config.skip_optimize`` and clear ``config.quant`` for quantized ONNX.

    Args:
        config: Build config to stamp in place.
        onnx_path: Path to the ONNX file under consideration.
        force: When True, stamp unconditionally without running
            ``is_quantized_onnx`` (used to honor the legacy
            ``skip_optimize=True`` kwarg from direct callers).
    """
    if force:
        config.skip_optimize = True
        config.quant = None
        return

    if is_quantized_onnx(onnx_path):
        config.skip_optimize = True
        config.quant = None
        logger.info(
            "Pre-quantized model detected (QDQ or QOperator nodes present). "
            "Skipping optimize + quantize stages."
        )


def run_optimize_analyze_loop(
    model_path: Path,
    optimized_path: Path,
    config: WinMLBuildConfig,
    *,
    ep: str | None = None,
    device: str | None = None,
    max_optim_iterations: int = 0,
    allow_unsupported_nodes: bool = False,
    skip_optimize: bool = False,
    on_ep_start: Any = None,
    on_node_result: Any = None,
    on_iteration_start: Any = None,
    on_patterns_discovered: Any = None,
    on_reoptimize: Any = None,
    analyze_output_path: Path | None = None,
    **onnx_kwargs: Any,
) -> tuple[Path, float, int, int, dict]:
    """Optimize an ONNX model, analyze, and optionally re-optimize via autoconf.

    Flow:
        1. Optimize with ``config.optim`` flags (skipped if ``skip_optimize=True``)
        2. Analyze the result (lint + autoconf discovery)
        3. For up to ``max_optim_iterations``: if autoconf found new flags,
           re-optimize and re-analyze
        4. Wrap up: persist flags, check unsupported nodes, build manifest details

    Args:
        model_path: Path to the input ONNX model.
        optimized_path: Path where the optimized model should be written.
        config: Build configuration. ``config.optim`` provides optimization
            flags and may be mutated to include discovered autoconf flags.
        ep: Target execution provider for the analyzer.
        device: Target device for the analyzer.
        max_optim_iterations: Maximum autoconf re-optimization rounds.
            0 disables the autoconf re-optimize/analyze loop entirely
            (i.e. ``_run_analyze_loop`` is not invoked), in which case
            this function performs the initial ``optimize_onnx`` pass
            only (or, when ``skip_optimize=True``, just copies the input
            to ``optimized_path``).
        allow_unsupported_nodes: If True, log a warning instead of raising when
            unsupported nodes persist after analysis, letting the build proceed
            (the EP may still run them, e.g. via CPU fallback).
        analyze_output_path: Optional path to write the full analysis result as
            JSON. Written after every analyze pass; each pass overwrites the
            previous one so the file always reflects the most recent analysis.
        skip_optimize: When True, skip the initial ``optimize_onnx`` call.
        **onnx_kwargs: Additional ONNX-level kwargs.

    Returns:
        ``(optimized_path, elapsed, analyze_count, unsupported_node_count, details)``

    Raises:
        RuntimeError: If unsupported nodes persist after analysis.
    """
    # Respect auto=False: flags are pre-configured, skip autoconf
    if not config.auto:
        max_optim_iterations = 0

    # If optimize is bypassed, autoconf must not re-run it.
    if skip_optimize:
        max_optim_iterations = 0

    t0 = time.monotonic()

    # 1. Optimize
    if skip_optimize:
        if model_path.resolve() != optimized_path.resolve():
            copy_onnx_model(model_path, optimized_path)
    else:
        optimize_onnx(
            model=model_path,
            output=optimized_path,
            **onnx_kwargs,
            **config.optim,
        )
    current_path = optimized_path

    # Autoconf: analyze model, discover missing optimizations, re-optimize
    if max_optim_iterations > 0:
        analyze_iterations, analyze_black_nodes, analyze_details = _run_analyze_loop(
            optimized_path=optimized_path,
            ep=ep,
            device=device,
            max_optim_iterations=max_optim_iterations,
            allow_unsupported_nodes=allow_unsupported_nodes,
            config=config,
            on_ep_start=on_ep_start,
            on_node_result=on_node_result,
            on_iteration_start=on_iteration_start,
            on_patterns_discovered=on_patterns_discovered,
            on_reoptimize=on_reoptimize,
            analyze_output_path=analyze_output_path,
            **onnx_kwargs,
        )
    else:
        analyze_iterations, analyze_black_nodes, analyze_details = 0, 0, {}

    elapsed = time.monotonic() - t0

    return current_path, elapsed, analyze_iterations, analyze_black_nodes, analyze_details


def _run_analyze_loop(
    *,
    optimized_path: Path,
    ep: str | None,
    device: str | None,
    max_optim_iterations: int,
    config: WinMLBuildConfig,
    allow_unsupported_nodes: bool = False,
    on_ep_start: Any = None,
    on_node_result: Any = None,
    on_iteration_start: Any = None,
    on_patterns_discovered: Any = None,
    on_reoptimize: Any = None,
    analyze_output_path: Path | None = None,
    **kwargs: Any,
) -> tuple[int, int, dict]:
    """Run iterative analyzer autoconf loop in a temp folder.

    Each iteration applies ONLY the autoconf flags (not merged with original).
    A separate dict accumulates all discovered flags for persistence.
    """
    analyze_iterations = 0
    analyze_black_nodes = 0
    discovered_optim: dict[str, bool] = {}
    analysis = None
    _not_converged = False

    # 3. Autoconf re-optimization loop
    with tempfile.TemporaryDirectory() as tmp:
        iter_model = Path(tmp) / "iter.onnx"
        copy_onnx_model(optimized_path, iter_model)

        for _iteration in range(max_optim_iterations):
            # Notify: iteration starting
            if on_iteration_start is not None:
                on_iteration_start(
                    _iteration + 1,
                    max_optim_iterations,
                )

            analysis = analyze_onnx(
                iter_model,
                ep=ep,
                device=device,
                run_unknown_op=False,
                on_ep_start=on_ep_start,
                on_node_result=on_node_result,
                output_path=analyze_output_path,
            )
            analyze_iterations += 1

            optim_config = analysis.optimization_config
            if not optim_config:
                break

            logger.info(
                "Autoconf iteration %d: discovered %s",
                _iteration + 1,
                optim_config.to_dict(),
            )

            # Notify: patterns discovered
            if on_patterns_discovered is not None:
                on_patterns_discovered(optim_config)

            # Notify: re-optimizing with discovered flags
            if on_reoptimize is not None:
                on_reoptimize(optim_config)

            # Re-optimize with ONLY the autoconf flags (not merged with original)
            optimize_onnx(
                model=iter_model,
                output=iter_model,
                **kwargs,
                **optim_config,
            )
            discovered_optim.update(optim_config)
        else:
            logger.warning(
                "Autoconf did not converge after %d iteration(s)",
                max_optim_iterations,
            )
            _not_converged = True

        # Always analyze final state (validates after last optimize).
        # Pass a no-op on_node_result to suppress tqdm (which would
        # break the Rich Live display). No on_ep_start to avoid
        # duplicate EP bars.
        analysis = analyze_onnx(
            iter_model,
            ep=ep,
            device=device,
            run_unknown_op=False,
            on_node_result=lambda _: None,
            output_path=analyze_output_path,
        )

        copy_onnx_model(iter_model, optimized_path)

    # 4. Wrap up
    if discovered_optim:
        config.optim.update(discovered_optim)
        logger.info("  [autoconf] final config: %s", discovered_optim)

    # analysis is None only when max_optim_iterations == 0 (the loop body never
    # ran, so analyze_onnx was never called).
    final_optim_config = analysis.optimization_config if analysis else None
    if final_optim_config:
        logger.warning(
            "Analysis still has autoconf suggestions: %s",
            final_optim_config.to_dict(),
        )

    if analysis is not None and analysis.has_errors:
        message = (
            f"Unsupported nodes persist after {analyze_iterations} analyze "
            f"pass(es): {analysis.lint.error_patterns}"
        )
        if allow_unsupported_nodes:
            logger.warning(
                "%s. Continuing anyway (allow_unsupported_nodes=True); the EP may "
                "fall back to another device for these nodes.",
                message,
            )
        else:
            raise RuntimeError(message)

    analyze_black_nodes = analysis.lint.errors if analysis else 0

    # Build details for manifest
    details: dict = {}
    if analysis:
        details = {
            "lint": {
                "errors": analysis.lint.errors,
                "warnings": analysis.lint.warnings,
                "passed": analysis.lint.passed,
                "error_patterns": analysis.lint.error_patterns,
                "warning_patterns": analysis.lint.warning_patterns,
            },
            "autoconf": discovered_optim or {},
            "autoconf_not_converged": _not_converged,
        }

    return analyze_iterations, analyze_black_nodes, details
