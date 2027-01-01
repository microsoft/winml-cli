# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""WinML manifest: machine-readable provenance for build and export outputs.

``build_manifest.json`` sits alongside every ONNX artifact produced by
``winml build`` or the Python-API equivalents.  It records *what* was
built, *how* (which pipeline stages ran), and *when*, so downstream
tools (``winml inspect``, ``winml serve``, the inference engine) can
discover model metadata without re-running the pipeline.

The :class:`WinMLManifest` dataclass is the single source of truth for the
manifest schema.  All producers **must** construct a ``WinMLManifest``
instance and call :meth:`save`; all consumers **should** use
:meth:`load` / :meth:`find` instead of hand-parsing the JSON.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterator


logger = logging.getLogger(__name__)


_active_lock = threading.local()
_PUBLICATION_MARKER = ".winml-publication-in-progress"


def _check_publication(directory: Path, graph: Path | None = None) -> None:
    """A killed writer releases its lock but can leave a partial bundle."""
    roots = {directory.absolute(), directory.resolve()}
    if graph is not None:
        # A graph symlink can cross publication roots. ONNX opens external
        # data beside the lexical graph path, even when the graph is a link.
        roots.add(graph.resolve().parent)
        roots.add(Path(os.path.abspath(graph)).parent)  # noqa: PTH100
    for root in roots:
        for parent in (root, *root.parents):
            marker = parent / _PUBLICATION_MARKER
            try:
                marker.lstat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            raise RuntimeError(
                f"Unfinished model publication in {parent}. Inspect {marker} and restore "
                "the bundle before retrying. See docs/reference/output-layout.md."
            )


def _selected_graph(path: Path) -> os.stat_result | None:
    """Remember the graph selected by a factory before a deferred native open."""
    if getattr(_active_lock, "publishing", None) is False and path.is_file():
        return path.stat()
    return None


def _check_selected_graph(path: Path, selected: os.stat_result | None) -> None:
    if selected is None:
        return
    live = path.stat()
    if (
        not os.path.samestat(selected, live)
        or selected.st_size != live.st_size
        or selected.st_mtime_ns != live.st_mtime_ns
    ):
        raise RuntimeError(f"Selected model changed before loading: {path}. Reload the model.")


def _artifact_lock_path() -> Path:
    """Use persistent coordination state separate from user-controlled output names."""
    override = os.environ.get("WINML_ARTIFACT_LOCK_DIR")
    if override:
        root = Path(override)
        if not root.is_absolute():
            raise ValueError("WINML_ARTIFACT_LOCK_DIR must be an absolute directory")
        return root / "publication.sqlite3"
    return Path.home() / ".cache" / "winml" / "artifact-locks" / "publication.sqlite3"


@contextmanager
def _artifact_lock(
    directory: Path, *, publish: bool = False, graph: Path | None = None
) -> Iterator[None]:
    """Allow parallel loads, but exclude publication across nested or aliased paths."""
    from filelock import ReadWriteLock, Timeout

    # A load can open a session, and a cached conversion can read its own model.
    # Never promote a reader in place as it could deadlock another reader.
    held = getattr(_active_lock, "publishing", None)
    if held is not None:
        if publish and not held:
            raise RuntimeError("Cannot publish while loading model artifacts")
        if not held:
            _check_publication(directory, graph)
        yield
        return

    # The same graph may be opened via a symlink, or use weights in another
    # output tree. One reader/writer lock avoids lock ordering across paths.
    import sqlite3

    with ExitStack() as stack:
        try:
            path = _artifact_lock_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = ReadWriteLock(path, is_singleton=False)
            stack.callback(lock.close)
            acquire = lock.acquire_write if publish else lock.acquire_read
            try:
                hold = acquire(timeout=0)
            except Timeout:
                logger.warning("Waiting for model artifact access in %s", directory)
                hold = acquire()
            stack.enter_context(hold)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            raise RuntimeError(
                f"Cannot acquire model lock: {exc}. Set WINML_ARTIFACT_LOCK_DIR to the same "
                "writable local directory for all readers and builders."
            ) from exc
        _check_publication(directory, graph)
        _active_lock.publishing = publish
        try:
            yield
        finally:
            del _active_lock.publishing


MANIFEST_FILENAME = "build_manifest.json"
"""Bare manifest filename (no cache-key prefix)."""

SCHEMA_VERSION = 1


def _sanitize_value(value: Any) -> Any:
    """Coerce non-JSON-native types to JSON-safe primitives.

    Handles ``Path`` (→ ``str``) and numpy scalars (→ native Python
    numbers/bools) so that numeric metrics are never accidentally
    serialised as strings by the ``default=str`` fallback.
    """
    from pathlib import PurePath

    # CLI helpers import the manifest types while loading commands. Only
    # serialization needs NumPy scalar support, not GGUF command startup.
    import numpy as np

    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sanitize_stage_dict(stage: dict[str, Any]) -> dict[str, Any]:
    """Compact a stage dict: drop ``None``, merge ``extras``, sanitize values."""
    extras = stage.pop("extras", {})
    d = {k: _sanitize_value(v) for k, v in stage.items() if v is not None}
    d.update({k: _sanitize_value(v) for k, v in extras.items()})
    return d


@dataclass
class ManifestStage:
    """One pipeline stage entry inside the manifest."""

    name: str
    status: str  # "completed" | "skipped"
    filename: str | None = None
    elapsed_seconds: float | None = None

    # Optional quantize metrics (populated only for the "quantize" stage).
    nodes_quantized: int | None = None
    nodes_skipped: int | None = None
    calibration_time_seconds: float | None = None
    qdq_insertion_time_seconds: float | None = None

    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class WinMLManifest:
    """Machine-readable provenance for a single ONNX artifact.

    Attributes:
        source: How the artifact was produced (``"hf"``, ``"onnx"``,
            ``"export"``).
        final_artifact: Filename of the deployment-ready ONNX
            (e.g. ``"model.onnx"``).
        stages: Ordered list of pipeline stages that ran (or were skipped).
        model_id: HuggingFace model ID or user-supplied label.
        task: Pipeline task (e.g. ``"image-classification"``).
        cache_key: Build-cache key (build pipelines only).
        config_hash: Trailing hash portion of *cache_key*.
        input_onnx: Path to the source ONNX file (``source="onnx"`` only).
        elapsed_seconds: Total wall-clock time in seconds.
        timestamp: ISO-8601 UTC timestamp of manifest creation.
        analyze_iterations: Number of optimize-analyze loop iterations.
        analyze_unsupported_node_count: Unsupported-node count from the
            final analysis pass.
        analyze_details: Free-form analysis metadata.
        export_stats: Statistics dict from HTPExporter (``source="export"``
            only).
        extras: Catch-all for forward-compatible fields that this version
            of the code does not model explicitly.
    """

    source: str | None = None
    final_artifact: str | None = None
    stages: list[ManifestStage] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    model_id: str | None = None
    task: str | None = None
    cache_key: str | None = None
    config_hash: str | None = None
    input_onnx: str | None = None
    elapsed_seconds: float | None = None
    timestamp: str | None = None

    # Analyze loop metadata
    analyze_iterations: int | None = None
    analyze_unsupported_node_count: int | None = None
    analyze_details: dict[str, Any] | None = None

    # Export-only
    export_stats: dict[str, Any] | None = None

    extras: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict (``schema_version`` injected)."""
        raw = asdict(self)
        extras = raw.pop("extras", {})
        # schema_version is placed first for readability; remaining fields follow.
        d: dict[str, Any] = {"schema_version": raw.pop("schema_version")}
        # Drop None values for a compact JSON representation.
        d.update({k: _sanitize_value(v) for k, v in raw.items() if v is not None})
        # Stage entries: also drop None fields inside each stage, merge extras.
        if "stages" in d:
            d["stages"] = [_sanitize_stage_dict(s) for s in d["stages"]]
        d.update({k: _sanitize_value(v) for k, v in extras.items()})
        return d

    def save(self, path: Path) -> None:
        """Write the manifest as indented JSON to *path*."""
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        logger.debug("Manifest persisted: %s", path)

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> WinMLManifest:
        """Deserialise from a JSON file on disk."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WinMLManifest:
        """Construct from a raw JSON dict (as stored on disk)."""
        data = dict(data)  # shallow copy — don't mutate caller's dict

        stages_raw = data.pop("stages", [])
        stage_known = set(ManifestStage.__dataclass_fields__) - {"extras"}
        stages = []
        for s in stages_raw:
            s = dict(s)  # shallow copy
            known_stage = {k: s.pop(k) for k in list(s) if k in stage_known}
            stages.append(ManifestStage(**known_stage, extras=s))

        known = set(cls.__dataclass_fields__) - {"stages", "extras"}
        known_kwargs = {k: data.pop(k) for k in list(data) if k in known}
        extras = data  # anything left is forward-compat extras

        return cls(stages=stages, extras=extras, **known_kwargs)

    @classmethod
    def find(cls, directory: Path) -> list[WinMLManifest]:
        """Discover and load all ``*build_manifest.json`` in *directory*."""
        results: list[WinMLManifest] = []
        for p in sorted(directory.glob(f"*{MANIFEST_FILENAME}")):
            m = cls._try_load(p)
            if m is not None:
                results.append(m)
        return results

    @classmethod
    def _try_load(cls, path: Path) -> WinMLManifest | None:
        """Load a manifest, returning ``None`` on read/parse failure."""
        try:
            return cls.load(path)
        except (json.JSONDecodeError, TypeError, ValueError, OSError) as exc:
            logger.warning("Skipping unreadable manifest %s: %s", path, exc)
            return None
