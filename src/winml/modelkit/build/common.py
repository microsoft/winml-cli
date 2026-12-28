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

import filecmp
import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import FileLock
from google.protobuf.message import DecodeError, Message
from onnx import NodeProto, TensorProto, external_data_helper

from ..analyze import analyze_onnx
from ..compiler import compile_onnx
from ..onnx import copy_onnx_model, is_quantized_onnx, load_onnx
from ..optim import optimize_onnx
from ..quant import quantize_onnx


if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..config import WinMLBuildConfig

logger = logging.getLogger(__name__)


def _rebuild_dependencies(path: Path) -> tuple[set[str], bool]:
    """Collect weight and context files without changing tensor-copy semantics."""
    dependencies: set[str] = set()
    has_weights = False
    pending: list[Message] = [load_onnx(path, load_weights=False, validate=False)]
    while pending:
        item = pending.pop()
        if isinstance(item, TensorProto):
            if external_data_helper.uses_external_data(item):
                dependencies.add(external_data_helper.ExternalDataInfo(item).location)
                has_weights = True
            continue
        if isinstance(item, NodeProto):
            attrs = {attr.name: attr for attr in item.attribute}
            ref = attrs.get("ep_cache_context")
            mode = attrs.get("embed_mode")
            if ref is not None and ref.s and mode is not None and mode.i == 0:
                dependencies.add(ref.s.decode("utf-8"))
        # Include sparse values and indices, subgraphs, attributes and local functions.
        for descriptor, value in item.ListFields():
            if descriptor.message_type is not None:
                pending.extend(value if descriptor.is_repeated else (value,))
    return dependencies, has_weights


def _check_staged_copy(source: Path, copied: Path, has_weights: bool) -> None:
    """Only reuse a prior staged input that still matches the requested source."""
    data = copied.with_name(copied.name + ".data")
    if not copied.exists():
        if has_weights and data.exists():
            raise ValueError(f"Rebuild would overwrite a different input sidecar: {data}")
        return
    if not has_weights and filecmp.cmp(source, copied, shallow=False):
        return
    if has_weights:
        # The copy helper can rename or consolidate external files. Compare the
        # actual staged representation, including weights, before accepting it.
        with tempfile.TemporaryDirectory(dir=copied.parent) as tmp:
            expected = Path(tmp) / copied.name
            copy_onnx_model(source, expected)
            if (
                data.is_file()
                and filecmp.cmp(expected, copied, shallow=False)
                and filecmp.cmp(expected.parent / data.name, data, shallow=False)
            ):
                return
    raise ValueError(f"Rebuild would overwrite a different input copy: {copied}")


def _clean_rebuild_outputs(
    output_dir: Path,
    optimized: Path,
    quantized: Path,
    compiled: Path,
    final: Path,
    *,
    config: WinMLBuildConfig,
    source: Path | None = None,
    export: Path | None = None,
    metadata: tuple[Path, ...] = (),
    analyze_result_path: Path | None = None,
    skip_optimize: bool = False,
    max_iterations: int = 3,
    skip_build: bool = False,
) -> _StagedRebuild | None:
    """Check all known writes and keep dependencies of the input and surviving graphs.

    Remove stale artifacts only for this build. Compilers can choose additional
    filenames at runtime, so defer all changes until their full bundle is known.
    """
    stages = {optimized, quantized, compiled, final}
    if export is not None:
        stages.add(export)
        metadata += (export.with_name(f"{export.stem}_htp_metadata.json"),)
    if any(stage.parent != output_dir for stage in stages):
        raise ValueError("Build artifacts must be directly inside the output directory.")

    sidecars = {stage: stage.with_suffix(".onnx.data") for stage in stages}
    cleanup = stages.copy()
    copied = None
    copy_targets: tuple[Path, ...] = ()
    if source is not None:
        cleanup.update(sidecars.values())
        copied = output_dir / source.name
        if copied.resolve() != source.resolve():
            copy_targets = (copied, copied.with_name(f"{copied.name}.data"))

    compiling = not skip_build and config.compile is not None
    candidates = (*stages, *sidecars.values(), *metadata, *copy_targets, analyze_result_path)
    if not compiling and not any(
        p is not None and p.exists(follow_symlinks=False) for p in candidates
    ):
        return None

    protected: set[Path] = set()
    skip: set[Path] = set()
    if source is not None:
        resolved = source.resolve()
        if any(resolved == stage.resolve() for stage in stages):
            raise ValueError("Input model would be overwritten. Choose another output directory.")
        protected.add(resolved)
        # ONNX normalizes '..' lexically for external data while opening the graph
        # through the supplied path. A symlink can make those directories differ.
        lexical_parent = Path(os.path.abspath(source)).parent  # noqa: PTH100
        roots = {source.parent, resolved.parent, lexical_parent}
        if not copy_targets:
            roots.add(output_dir)
            skip.update((Path(source.name), Path(source.name + ".data")))
        locations, has_weights = _rebuild_dependencies(source)
        if not has_weights:
            copy_targets = copy_targets[:1]
        protected.update((root / name).resolve() for root in roots for name in locations)

    active = stages.copy()
    prequantized = source is not None and is_quantized_onnx(source)
    if skip_build:
        active.remove(optimized)
    if skip_build or config.quant is None or prequantized:
        active.remove(quantized)
    lock = compiled.with_name(f"{compiled.name}.publish.lock")
    if not compiling:
        active.remove(compiled)
    else:
        metadata += (output_dir / "compile.log", lock)
        if config.compile is not None and not config.compile.ep_config.embed_context:
            metadata += (compiled.with_suffix(".bin"),)
    if (
        analyze_result_path is not None
        and config.auto
        and max_iterations > 0
        and not skip_build
        and not skip_optimize
        and not (prequantized and not config.is_cgc)
    ):
        metadata += (analyze_result_path,)

    active_sidecars = {sidecars[stage] for stage in active}
    writes = {path.resolve() for path in (*active, *active_sidecars, *metadata, *copy_targets)}
    if source is not None and source.resolve() in writes:
        raise ValueError("Input model would be overwritten. Choose another output directory.")
    if protected & writes:
        raise ValueError("Input weights would be overwritten. Choose another output directory.")
    for target in (*metadata, *copy_targets, *(active_sidecars - cleanup)):
        if target.is_symlink() or (target.exists() and target.stat().st_nlink > 1):
            raise ValueError(f"Cannot overwrite a linked build destination: {target}")

    # Provider binaries can be published in nested directories.
    for graph in output_dir.glob("**/*.onnx" if compiling else "*.onnx", case_sensitive=False):
        if graph in stages or graph == copied or not graph.is_file():
            continue
        try:
            locations, _ = _rebuild_dependencies(graph)
        except (DecodeError, ValueError):
            continue  # Unrelated, incomplete ONNX files are left alone.
        roots = {graph.parent, graph.resolve().parent}
        retained = {(root / name).resolve() for root in roots for name in locations}
        retained.add(graph.resolve())
        if retained & writes:
            raise ValueError(
                f"Rebuild would overwrite files used by {graph}. Choose another output directory."
            )
        protected.update(retained)

    # An input named model.onnx can share its basename with the previous final
    # graph, which is expected to differ after optimization or quantization.
    if source is not None and copy_targets and copied not in stages:
        _check_staged_copy(source, copy_targets[0], len(copy_targets) > 1)
    stale = {path for path in cleanup if path.resolve() not in protected}
    if compiling:
        return _StagedRebuild(output_dir, protected, stale | set(copy_targets), skip, lock)
    for path in stale:
        path.unlink(missing_ok=True)
    return None


@dataclass
class _StagedRebuild:
    """Check the entire provider-generated bundle before changing any previous stage."""

    output_dir: Path
    protected: set[Path]
    stale: set[Path]
    skip: set[Path]
    lock: Path | None = None

    def _check_target(self, target: Path) -> None:
        relative = target.relative_to(self.output_dir)
        if not relative.parts or ".." in relative.parts:
            raise ValueError(f"Invalid build destination: {target}")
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
            if target.suffix.lower() == ".onnx" and target not in self.stale:
                raise ValueError(f"Rebuild would overwrite an unrelated graph: {target}")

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
                if relative in self.skip or path.suffix.lower() == ".lock":
                    continue
                if not path.is_file():
                    raise ValueError(f"Build artifact is not a regular file: {path}")
                files[self.output_dir / relative] = path
        return files

    @contextmanager
    def stage(self) -> Iterator[Path]:
        """Build privately on the destination volume and restore previous files on failure."""
        with tempfile.TemporaryDirectory(dir=self.output_dir) as temporary:
            stage = Path(temporary) / "artifacts"
            stage.mkdir()
            yield stage

            files = self._artifacts(stage)
            targets = (self.stale | files.keys()) - {self.output_dir / p for p in self.skip}
            for target in targets:
                self._check_target(target)

            # The compiler's own lock lives inside the temporary directory.
            # Serialize the final swap at the original publication path too.
            if self.lock is not None:
                self._check_target(self.lock)
            with FileLock(self.lock) if self.lock is not None else nullcontext():
                self._publish(files, targets, Path(temporary))

    def _publish(self, files: dict[Path, Path], targets: set[Path], temporary: Path) -> None:
        for target in targets:
            self._check_target(target)
        backups: dict[Path, Path] = {}
        published: list[Path] = []
        created: list[Path] = []
        try:
            for target in targets:
                if target.exists():
                    saved = temporary / str(len(backups))
                    target.replace(saved)
                    backups[target] = saved
            # Publish binaries and weights before the graphs that reference them.
            for target in sorted(files, key=lambda p: p.suffix.lower() == ".onnx"):
                for relative in reversed(target.relative_to(self.output_dir).parents):
                    parent = self.output_dir / relative
                    if not parent.exists():
                        parent.mkdir()
                        created.append(parent)
                files[target].replace(target)
                published.append(target)
        except BaseException:
            for target in reversed(published):
                target.unlink(missing_ok=True)
            for target, saved in backups.items():
                saved.replace(target)
            for directory in reversed(created):
                directory.rmdir()
            raise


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
    config_path.write_text(json.dumps(config.to_dict(), indent=2))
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
