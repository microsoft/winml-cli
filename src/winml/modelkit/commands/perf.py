# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Performance benchmarking command.

Benchmarks model inference performance using WinMLAutoModel and WinMLSession.

Usage:
    winml perf -m microsoft/resnet-50
    winml perf -m microsoft/resnet-50 --device npu --iterations 100
    winml perf -m microsoft/resnet-50 --module ResNetConvLayer
    winml perf -m bert-base-uncased --task text-classification
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import click
from rich.markup import escape
from rich.table import Table

from ..utils import OPENVINO_TRACE_DEVICES
from ..utils import cli as cli_utils
from ..utils.console import SafeConsole
from ..utils.constants import (
    ACCELERATOR_DEVICE_TYPES,
    RUNTIME_BACKENDS,
    RUNTIME_NAMES,
    EPName,
    EPNameOrAlias,
    RuntimeBackend,
    RuntimeName,
    resolve_runtime_api_backend,
)
from ..utils.logging import (
    configure_logging,
    suppress_huggingface_warning_logs,
    suppress_third_party_progress,
)
from ..utils.model_input import ModelInputKind, classify_model_input
from ..utils.native_stderr import suppress_native_warnings
from ._ep_arg import EpAtSourceParamType
from ._pre_bench import print_pre_bench_block


if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable, Iterator, Sequence
    from typing import IO

    import numpy as np
    from rich.console import Console

    from ..datasets import PromptSet
    from ..models.winml.base import WinMLPreTrainedModel
    from ..models.winml.composite_model import WinMLCompositeModel
    from ..session import EPDeviceTarget, WinMLDevice, WinMLEPDevice
    from ..session.monitor import ProcessMemoryTracker
    from ..session.monitor.ep_monitor import WinMLEPMonitor
    from ..session.monitor.op_metrics import TraceFallbackReason
    from ..session.stats import PerfStats

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

# Hardware monitor polling interval (milliseconds)
_HW_POLL_INTERVAL_MS = 200
_RUNTIME_TYPE: RuntimeName = "winml-ort"


def _resolve_runtime(runtime: RuntimeName, model: str) -> RuntimeName:
    """Resolve ``auto`` from the model artifact, preserving explicit choices."""
    if runtime != "auto":
        return runtime

    model_path = Path(model)
    if model_path.is_dir() and (model_path / "genai_config.json").is_file():
        return "ort-genai"
    if model_path.suffix.lower() in (".mlir", ".gguf"):
        return "winml-runtime"
    return "winml-ort"


def _detail_fallback_guidance(reason: TraceFallbackReason | None) -> str:
    """Return actionable guidance for a structured detail-trace fallback."""
    from ..session.monitor.op_metrics import TraceFallbackReason

    guidance: dict[TraceFallbackReason, str] = {
        TraceFallbackReason.QNN_LOG_MISSING: "the QNN optrace log was not produced",
        TraceFallbackReason.SCHEMATIC_MISSING: (
            "the compiled EPContext has no optrace schematic; rerun detail "
            "profiling from the raw ONNX so WinML can compile it with optrace enabled"
        ),
        TraceFallbackReason.SDK_MISSING: (
            "the QNN SDK was not found; set QNN_SDK_ROOT to enable QHAS"
        ),
        TraceFallbackReason.VIEWER_FAILED: "the QHAS viewer did not produce an output",
        TraceFallbackReason.SCHEMATIC_PUBLISH_FAILED: (
            "could not copy the QNN optrace schematic next to the profiling artifacts"
        ),
        TraceFallbackReason.QHAS_OUTPUT_MISSING: "the requested QHAS output was not found",
        TraceFallbackReason.QHAS_PARSE_FAILED: "the QHAS output could not be parsed",
        TraceFallbackReason.MULTIPLE_PARTITIONS: (
            "the model contains multiple EPContext partitions; QHAS currently "
            "reports only one partition"
        ),
    }
    if reason is None:
        return "QHAS post-processing was unavailable"
    return guidance.get(reason, "QHAS post-processing was unavailable")


class _NativeWarningFilteredPerfContext:
    """Filter native warnings from session.perf enter/exit without wrapping the loop."""

    def __init__(self, perf_context: Any) -> None:
        self._perf_context = perf_context

    def __enter__(self) -> Any:
        with suppress_native_warnings(enabled=True):
            return self._perf_context.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> Any:
        with suppress_native_warnings(enabled=True):
            return self._perf_context.__exit__(exc_type, exc, traceback)


def _native_warning_filtered_perf(session: Any, **kwargs: Any) -> _NativeWarningFilteredPerfContext:
    return _NativeWarningFilteredPerfContext(session.perf(**kwargs))


# =============================================================================
# Monitor JSON Dispatch (v2.4 — typed accessor + transitional to_dict)
# =============================================================================


def _monitor_to_json_dict(monitor: WinMLEPMonitor) -> dict[str, Any]:
    """Extract JSON-serializable monitor data via typed accessors (v2.4).

    Op-tracing monitors expose data via ``monitor.result`` (returns
    :class:`OpTraceResult`).  Proof-of-execution monitors (VitisAI,
    OpenVINO) still expose theirs via ``to_dict()`` transitionally — to be
    replaced by a typed ``proof`` accessor in a follow-up PR (see PRD
    OQ-6).  ``NullEPMonitor`` returns an empty dict (no monitor data to
    surface).

    Order matters:

    1. ``monitor.result`` first — catches QNNMonitor (and any future
       op-tracing monitor); ``result.to_dict()`` returns the
       :class:`OpTraceResult` nested schema.
    2. ``hasattr(monitor, "to_dict")`` — VitisAI / OpenVINO transitional
       path until they expose a typed ``proof`` accessor.
    3. ``{}`` — :class:`NullEPMonitor` (no data to surface).

    Error containment (Bundle B): a regression in any monitor's serializer
    must not crash ``wmk perf`` mid-output after the benchmark already ran.
    Exceptions raised by either ``result.to_dict()`` or ``monitor.to_dict()``
    are logged at WARNING (so the regression is diagnosable) and surfaced
    as a sentinel ``{"error": "monitor_serialization_failed: ..."}`` dict
    so the JSON report still serialises successfully.
    """
    try:
        result = monitor.result
        if result is not None:
            return result.to_dict()
        if hasattr(monitor, "to_dict"):
            return monitor.to_dict()
    except Exception as exc:
        logger.warning(
            "Monitor JSON serialization failed for %s: %s",
            type(monitor).__name__,
            exc,
        )
        return {"error": f"monitor_serialization_failed: {exc}"}
    return {}


# =============================================================================
# Constants for Data Generation
# =============================================================================

# Default values for dynamic dimensions (by position)
DYNAMIC_DIM_DEFAULTS = {
    0: 1,  # Batch dimension
    1: 128,  # Sequence length or channels
    2: 224,  # Height
    3: 224,  # Width
}


# =============================================================================
# EP Monitor Dispatch
# =============================================================================


def _resolve_ep_monitor(
    ep: str | None,
    op_tracing: str | None,
    output_dir: Path,
    device: str | None = None,
) -> Any:
    """Pick the WinMLEPMonitor for the requested EP and optional op-tracing level.

    Explicit dispatch — no registry, no plugin loading. Case-insensitive EP
    match. When ``op_tracing`` is set and ``ep`` is empty, ``device`` is
    consulted to pick the first monitor whose ``is_available()`` returns True.

    Returns NullEPMonitor when no monitor applies; raises RuntimeError when
    op-tracing is requested but no supporting monitor is available on this
    system.
    """
    with suppress_native_warnings(enabled=True):
        from ..session import short_ep_name
        from ..session.monitor.ep_monitor import NullEPMonitor

    # Normalize the EP to its short catalog alias so a canonical ORT name
    # ("QNNExecutionProvider"), a short alias ("qnn"), or any-case variant all
    # route to the same monitor. short_ep_name is catalog-driven (EP_ALIASES),
    # never raises, and collapses the "...ExecutionProvider" suffix for unknown
    # names — so no EP string is hardcoded here.
    ep_norm = short_ep_name(ep) if ep else ""
    device_norm = (device or "").lower()

    if op_tracing:
        if ep_norm == "vitisai":
            from ..session.monitor import VitisAIOpMonitor

            if op_tracing != "basic":
                raise RuntimeError("VitisAI op-tracing currently supports only level 'basic'.")
            if device_norm not in ("npu", "auto", ""):
                raise RuntimeError("VitisAI op-tracing requires --device npu.")
            if not VitisAIOpMonitor.is_available():
                raise RuntimeError(
                    "Op-tracing --ep vitisai requested but VitisAI is not available "
                    "on this system. Install it through Windows ML EP Catalog "
                    "or a compatible BYO plugin."
                )
            return VitisAIOpMonitor(output_dir=output_dir)

        if ep_norm == "nvtensorrtrtx":
            from ..session.monitor import NvTensorRTRTXMonitor

            if op_tracing != "basic":
                raise RuntimeError("TensorRT RTX op-tracing currently supports only level 'basic'.")
            if device_norm not in ("gpu", "auto", ""):
                raise RuntimeError("TensorRT RTX op-tracing requires --device gpu.")
            if not NvTensorRTRTXMonitor.is_available():
                raise RuntimeError(
                    "Op-tracing --ep nv_tensorrt_rtx requested but TensorRT RTX is not "
                    "available on this system. Install it through Windows ML EP Catalog "
                    "or a compatible BYO plugin."
                )
            return NvTensorRTRTXMonitor(output_dir=output_dir)

        if ep_norm == "openvino":
            from ..session.monitor.openvino_monitor import OpenVinoMonitor

            if op_tracing != "basic":
                raise RuntimeError("OpenVINO op-tracing currently supports only level 'basic'.")
            if device_norm not in OPENVINO_TRACE_DEVICES:
                raise RuntimeError(
                    "OpenVINO op-tracing currently supports only --device cpu or --device npu."
                )
            OpenVinoMonitor.validate_runtime_version()
            if not OpenVinoMonitor.is_available():
                raise RuntimeError(
                    "Op-tracing --ep openvino requested but OpenVINO is not available "
                    "on this system."
                )
            return OpenVinoMonitor(
                level="basic",
                output_dir=output_dir,
                device=device_norm,
            )

        if (ep_norm and ep_norm != "qnn") or (
            not ep_norm and device_norm not in ("npu", "auto", "")
        ):
            raise RuntimeError(
                f"Op-tracing not available for EP {ep!r} on device {device!r}. "
                "Supported EPs: qnn, vitisai (basic on npu), openvino (basic on cpu/npu), "
                "nv_tensorrt_rtx (basic on gpu)."
            )

        from ..session.monitor.qnn_monitor import QNNMonitor

        qnn_available: bool | None = None

        def is_qnn_available() -> bool:
            nonlocal qnn_available
            if qnn_available is None:
                with suppress_native_warnings(enabled=True):
                    qnn_available = QNNMonitor.is_available()
            return qnn_available

        if not ep_norm and device_norm in ("npu", "auto", "") and is_qnn_available():
            ep_norm = "qnn"

        if ep_norm == "qnn":
            if not is_qnn_available():
                raise RuntimeError(
                    "Op-tracing --ep qnn requested but QNN is not available on "
                    "this system. Install QNN through Windows ML EP Catalog or a "
                    "compatible BYO plugin, or run `wmk perf` without --op-tracing."
                )
            return QNNMonitor(
                level=cast(Literal["basic", "detail"], op_tracing),  # noqa: TC006
                output_dir=output_dir,
            )

        raise RuntimeError(
            f"Op-tracing not available for EP {ep!r} on device {device!r}. "
            "Supported EPs: qnn, vitisai (basic on npu), openvino (basic on cpu/npu), "
            "nv_tensorrt_rtx (basic on gpu)."
        )

    # Proof-of-execution monitors (no op-tracing)
    if ep_norm == "vitisai":
        from ..session.monitor.vitisai_monitor import VitisAIMonitor

        if VitisAIMonitor.is_available():
            return VitisAIMonitor()
    return NullEPMonitor()


def _pre_bench_kwargs_from_ep_device(
    ep_device: WinMLEPDevice,
    *,
    model_id: str | None,
    task: str | None,
    opset: int | None,
    inputs: list | None,
    outputs: list | None,
    cached_onnx_path: str | None,
    onnx_file: str | None,
) -> dict[str, Any]:
    """Return the identity-block kwargs shared by both benchmark call sites.

    The six ``ep_device``-derived fields (``device``, ``hardware_name``,
    ``ep``, ``ep_source``, ``ep_version``, ``ep_dll_path``) are
    identical in the HF and ONNX pre-benchmark blocks; extracting them
    keeps the two callers in sync.
    """
    return {
        "model_id": model_id,
        "task": task,
        "opset": opset,
        "inputs": inputs,
        "outputs": outputs,
        "cached_onnx_path": cached_onnx_path,
        "onnx_file": onnx_file,
        "device": ep_device.device.device_type.lower(),
        "hardware_name": ep_device.device.hardware_name or "",
        "ep": ep_device.ep_short_name,
        "ep_source": ep_device.source_tag,
        "ep_version": ep_device.version,
        "ep_dll_path": "" if ep_device.is_builtin else str(ep_device.dll_path),
    }


class _ProviderBinding(NamedTuple):
    device: WinMLDevice | None
    device_kind: str | None
    selected_by_options: bool = False


def _get_provider_bound_device(
    ep_device: WinMLEPDevice | None,
    provider_options: dict[str, str] | None = None,
) -> _ProviderBinding:
    """Resolve provider selectors to the actual candidate and device kind."""
    if ep_device is None:
        return _ProviderBinding(None, None)

    device = ep_device.device
    has_provider_selector, provider_device = _get_provider_selected_device(
        ep_device,
        provider_options,
    )
    if has_provider_selector and provider_device is None:
        return _ProviderBinding(None, None)

    if provider_options:
        candidates = [
            candidate
            for candidate in ep_device.ep.devices
            if provider_device is None or candidate.device_type.lower() == provider_device
        ]
        if not candidates:
            return _ProviderBinding(None, provider_device)
        candidate_options = [
            (
                candidate,
                {str(key): str(value) for key, value in candidate.ort_handle.ep_options.items()},
            )
            for candidate in candidates
        ]
        advertised_keys = {key for _, options in candidate_options for key in options}
        device_selectors = {
            key: str(value) for key, value in provider_options.items() if key in advertised_keys
        }
        if device_selectors or has_provider_selector:
            matches = [
                candidate
                for candidate, options in candidate_options
                if all(options.get(key) == value for key, value in device_selectors.items())
            ]
            if len(matches) == 1:
                device = matches[0]
                return _ProviderBinding(device, device.device_type.lower(), True)
            if device not in matches:
                return _ProviderBinding(None, provider_device)

    return _ProviderBinding(device, device.device_type.lower())


def _get_ep_device_binding(
    ep_device: WinMLEPDevice | None,
    provider_options: dict[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Return the effective LUID and device kind for a concrete EP binding."""
    from ..sysinfo import get_ep_device_luid

    binding = _get_provider_bound_device(ep_device, provider_options)
    if binding.device is None:
        return None, binding.device_kind
    if binding.device_kind not in ACCELERATOR_DEVICE_TYPES:
        has_provider_selector, _ = _get_provider_selected_device(ep_device, provider_options)
        return (None, binding.device_kind) if has_provider_selector else (None, None)
    return get_ep_device_luid(binding.device.ort_handle), binding.device_kind


def _get_provider_selected_device(
    ep_device: WinMLEPDevice | None,
    provider_options: dict[str, str] | None,
) -> tuple[bool, str | None]:
    """Return whether provider options select a device and the resolved kind."""
    if ep_device is None or not provider_options:
        return False, None

    from ..session import device_from_provider_option_hints

    return device_from_provider_option_hints(
        ep_device.device.ep_name,
        provider_options,
    )


def _get_monitor_binding(
    ep_device: WinMLEPDevice | None,
    requested_device: str,
    provider_options: dict[str, str] | None,
) -> tuple[str, str | None, str | None]:
    """Return the safe monitor device, LUID, and bound adapter device."""
    adapter_luid, adapter_device = _get_ep_device_binding(
        ep_device,
        provider_options,
    )
    # A concrete EP binding is authoritative; missing metadata must not
    # trigger heuristic discovery of a different adapter.
    if ep_device is not None and adapter_luid is None:
        return "cpu", None, None

    monitor_device = adapter_device or requested_device
    return (
        monitor_device,
        adapter_luid,
        adapter_device if adapter_luid is not None else None,
    )


def _resolve_perf_ep_device(
    target: EPDeviceTarget,
    device_luid: str | None,
    provider_options: dict[str, str] | None,
) -> WinMLEPDevice:
    """Bind one runtime device and surface ambiguous or conflicting selection."""
    from ..session import WinMLEPRegistry
    from ..sysinfo import get_ep_device_luid

    registry = WinMLEPRegistry.instance()
    selected = (
        registry.auto_device(target, device_luid=device_luid)
        if device_luid is not None
        else registry.auto_device(target)
    )
    binding = _get_provider_bound_device(selected, provider_options)
    if (
        provider_options
        and binding.device_kind is not None
        and binding.device_kind != target.device
    ):
        raise ValueError(
            f"--ep-options select device {binding.device_kind!r}, but the resolved device is "
            f"{target.device!r}. Use --device {binding.device_kind} or remove the conflicting "
            "provider options so build and runtime use the same device kind."
        )
    if device_luid is not None:
        if binding.device is not selected.device:
            raise ValueError(
                "--ep-options conflict with --device-luid or do not identify the pinned "
                "adapter unambiguously. Remove the device-selecting provider options."
            )
        return selected
    if binding.device is not None and binding.device is not selected.device:
        selected = replace(selected, device=binding.device)
    if binding.selected_by_options:
        return selected

    # Multiple EP routes to one known adapter are not multiple adapters.
    identities = {
        get_ep_device_luid(device.ort_handle) or id(device)
        for device in selected.ep.devices
        if device.device_type.lower() == target.device
    }
    if len(identities) > 1:
        logger.warning(
            "Multiple devices match %s/%s; default ORT device: %s (LUID: %s). "
            "Pass --device-luid <LUID> to select an adapter; run 'winml sys' to list LUIDs.",
            target.ep,
            target.device,
            selected.device.hardware_name or "unnamed",
            get_ep_device_luid(selected.device.ort_handle) or "unavailable",
        )
    return selected


def _open_ep_monitor_or_exit(
    *,
    op_tracing: str | None,
    ep: str | None,
    device: str | None,
    output_dir: Path,
) -> Any:
    """Resolve an EP monitor or exit the CLI on a RuntimeError.

    Shared entry point for the HF and ONNX benchmark pipelines. Any
    RuntimeError raised by :func:`_resolve_ep_monitor` is surfaced as a
    red-tagged stderr line and terminates the process with exit code 1,
    which is the intent at both call sites.
    """
    try:
        return _resolve_ep_monitor(
            ep=ep,
            op_tracing=op_tracing,
            output_dir=output_dir,
            device=device,
        )
    except RuntimeError as e:
        SafeConsole(stderr=True).print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark execution."""

    model_id: str
    runtime: RuntimeName = "winml-ort"
    backend: RuntimeBackend | None = None
    task: str | None = None
    submodel: str | None = None
    device: str = "auto"
    precision: str = "auto"
    iterations: int = 100
    warmup: int = 10
    warmup_seconds: float = 0.0
    # When set, the benchmark phase runs for this many wall-clock seconds (after
    # warmup) instead of a fixed ``iterations`` count. Ideal with --monitor,
    # whose PDH counters need time to emit real utilization data.
    duration: float | None = None
    batch_size: int = 1
    output_path: Path | None = None
    no_quantize: bool = False
    no_optimize: bool = False
    no_analyze: bool = False
    max_optim_iterations: int | None = None
    no_compile: bool = True
    rebuild: bool = False
    use_cache: bool = True
    skip_build: bool = True
    allow_unsupported_nodes: bool = False
    monitor: bool = False
    memory: bool = True
    memory_backend: str = "pdh"
    ep: EPNameOrAlias | None = None
    ep_source: str | None = None  # parsed from '--ep <name>@<source>' syntax
    device_luid: str | None = None
    ep_options: dict[str, str] | None = None
    compile_ep_options: dict[str, str] | None = None
    shape_config: dict | None = None
    op_tracing: str | None = None
    export_overrides: dict[str, Any] | None = None
    # Path to a .npz file of real input tensors. When set, benchmarking uses
    # these instead of randomly generated inputs (single-model path only).
    input_data: Path | None = None


@dataclass
class BenchmarkResult:
    """Results from benchmark execution."""

    # Benchmark config
    config: BenchmarkConfig
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    # Model info
    input_names: list[str] = field(default_factory=list)
    input_shapes: list[list[int]] = field(default_factory=list)
    input_types: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    output_shapes: list[list[int]] = field(default_factory=list)

    # Resolved model precision from io_config (None if the model does not
    # expose one). Distinct from the requested config.precision policy.
    model_precision: str | None = None

    # Latency stats (milliseconds)
    mean_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    std_ms: float = 0.0

    # Warmup latency
    warmup_mean_ms: float = 0.0

    # Raw samples (for advanced analysis)
    raw_samples_ms: list[float] = field(default_factory=list)
    gpu_execution: dict[str, Any] | None = None
    warmup_measurement: dict[str, Any] | None = None

    # Throughput
    samples_per_sec: float = 0.0
    batches_per_sec: float = 0.0

    # Batch dimension the session actually ran. Equals config.batch_size when
    # the model's leading input dim is dynamic; falls back to the model's
    # static batch (often 1) otherwise. samples_per_sec is scaled by this, not
    # by the requested config.batch_size.
    effective_batch_size: int = 1

    # Actual values used (after auto-detection)
    actual_device: str = ""
    actual_task: str = ""
    actual_ep: EPName | None = None

    # ONNX model ORT actually loaded (may be an EPContext model, differing
    # from the input model_id when compiled or a cached one is reused)
    running_model_path: str = ""

    # Hardware monitor metrics (from HWMonitor.to_dict())
    hw_monitor: dict[str, Any] | None = None

    # Memory profile dict (rss deltas from memory_tracker)
    memory_profile: dict[str, float | None] | None = None
    memory_measurement: dict[str, Any] | None = None
    process_memory: dict[str, Any] | None = None
    load_memory: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {
            "schema_version": 2,
            **({"gpu_execution": self.gpu_execution} if self.gpu_execution is not None else {}),
            **({"warmup_measurement": self.warmup_measurement} if self.warmup_measurement else {}),
            "benchmark_info": {
                "runtime": self.config.runtime,
                "timing_scope": (
                    "runtime-feed-infer-fetch"
                    if self.config.runtime == "winml-runtime"
                    else "ort-feed-infer-fetch"
                ),
                "backend": resolve_runtime_api_backend(
                    self.config.runtime, self.config.model_id, self.config.backend
                ),
                "model_id": self.config.model_id,
                "running_model_path": self.running_model_path,
                "task": self.actual_task,
                "device": self.actual_device,
                "ep": self.actual_ep,
                "ep_source": self.config.ep_source,
                "device_luid": self.config.device_luid,
                "ep_options": self.config.ep_options,
                "precision": self.config.precision,
                # Duration and DXGI minima can extend the requested count, so
                # report the actual number of timed (post-warmup) samples rather
                # than the unused ``--iterations`` default.
                "iterations": (
                    len(self.raw_samples_ms)
                    if self.config.duration is not None or self.config.memory_backend == "dxgi"
                    else self.config.iterations
                ),
                "warmup": self.config.warmup,
                "duration_sec": self.config.duration,
                "batch_size": self.config.batch_size,
                "effective_batch_size": self.effective_batch_size,
                "timestamp": self.timestamp,
            },
            "model_info": {
                "input_names": self.input_names,
                "input_shapes": self.input_shapes,
                "input_types": self.input_types,
                "output_names": self.output_names,
                "output_shapes": self.output_shapes,
                "precision": self.model_precision,
            },
            "latency_ms": {
                "mean": round(self.mean_ms, 3),
                "min": round(self.min_ms, 3),
                "max": round(self.max_ms, 3),
                "p50": round(self.p50_ms, 3),
                "p90": round(self.p90_ms, 3),
                "p95": round(self.p95_ms, 3),
                "p99": round(self.p99_ms, 3),
                "std": round(self.std_ms, 3),
                "warmup_mean": round(self.warmup_mean_ms, 3),
            },
            "throughput": {
                "samples_per_sec": round(self.samples_per_sec, 2),
                "batches_per_sec": round(self.batches_per_sec, 2),
            },
            "raw_samples_ms": [round(s, 3) for s in self.raw_samples_ms],
        }
        if self.hw_monitor:
            result["hw_monitor"] = self.hw_monitor
        if self.memory_profile:
            result["memory"] = self.memory_profile
        if self.memory_measurement:
            result["memory_measurement"] = self.memory_measurement
        if self.process_memory:
            result["process_memory"] = self.process_memory
        if self.load_memory:
            result["load_memory"] = self.load_memory
        return result


# =============================================================================
# Data Generation
# =============================================================================


def generate_random_inputs(
    io_config: dict[str, Any],
    batch_size: int = 1,
    shape_config: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Generate random inputs based on model io_config.

    Uses modelkit.core.model_input_generator for spec-driven generation.
    Returns numpy arrays directly (no torch dependency).

    Args:
        io_config: Model I/O configuration from WinMLSession.io_config.
            Expected keys: ``input_names``, ``input_shapes``, ``input_types``.
            Optional keys: ``input_value_ranges`` -- a dict mapping input
            names to ``[low, high)`` integer ranges sourced from the build
            config; ``input_symbolic_shapes`` -- a list of shapes whose
            dynamic dims hold the declared symbolic dim_param name.
        batch_size: Override batch dimension
        shape_config: Optional overrides for dynamic dimensions. Two forms
            are supported and may be mixed:

            * Per-input full-shape override:
              ``{"input_points": [1, 1, 1, 2], ...}`` -- the value is used
              as the resolved shape verbatim.
            * Symbolic dim override:
              ``{"num_points_per_image": 1, "num_boxes_per_image": 1}`` --
              applied to any dim whose ``dim_param`` matches the key.

            Symbolic overrides take precedence over positional defaults.

    Returns:
        Dictionary of input_name -> numpy array
    """
    import numpy as np

    from ..core import generate_dummy_inputs_from_specs

    symbolic_shapes = io_config.get("input_symbolic_shapes") or [
        [None] * len(s) for s in io_config["input_shapes"]
    ]
    overrides = shape_config or {}

    specs: dict[str, dict[str, Any]] = {}
    for name, shape, symbolic, dtype_str in zip(
        io_config["input_names"],
        io_config["input_shapes"],
        symbolic_shapes,
        io_config["input_types"],
        strict=True,
    ):
        resolved_shape = _resolve_shape(
            shape=shape,
            symbolic_shape=symbolic,
            input_name=name,
            batch_size=batch_size,
            shape_config=overrides,
        )

        np_dtype = np.dtype(dtype_str)
        if np.issubdtype(np_dtype, np.integer) or np_dtype == np.bool_:
            gen_dtype = "int"
        else:
            gen_dtype = "float"

        specs[name] = {
            "dtype": gen_dtype,
            "shape": list(resolved_shape),
        }

    return generate_dummy_inputs_from_specs(specs)


def _resolve_shape(
    shape: list | tuple | None,
    input_name: str,
    batch_size: int,
    symbolic_shape: list | tuple | None = None,
    shape_config: dict[str, Any] | None = None,
) -> tuple[int, ...]:
    """Resolve dynamic dimensions in shape.

    Resolution priority for each dim:
      1. ``shape_config[input_name]`` -- full per-input shape override.
      2. ``shape_config[dim_param]`` -- symbolic dim override (when the
         ONNX graph exposed a ``dim_param`` for this dim).
      3. ``batch_size`` for the first dim.
      4. ``DYNAMIC_DIM_DEFAULTS`` positional fallback (defaults to 128).
    """
    overrides = shape_config or {}

    # Form 1: full per-input shape override.
    if input_name in overrides and isinstance(overrides[input_name], (list, tuple)):
        return tuple(int(d) for d in overrides[input_name])

    if shape is None:
        logger.warning("Shape unknown for '%s', using (batch_size,)", input_name)
        return (batch_size,)

    sym = list(symbolic_shape) if symbolic_shape is not None else [None] * len(shape)
    resolved = []
    for i, dim in enumerate(shape):
        if dim is None or dim == -1 or isinstance(dim, str):
            # Dynamic dimension - resolve
            sym_name = sym[i] if i < len(sym) else None
            if isinstance(sym_name, str) and sym_name in overrides:
                value = overrides[sym_name]
                if isinstance(value, (list, tuple, dict)):
                    raise click.ClickException(
                        f"--shape-config symbolic dimension '{sym_name}' must be "
                        f"a scalar integer, got {type(value).__name__}. Use the "
                        f"input name '{input_name}' for full-shape overrides."
                    )
                if isinstance(value, bool):
                    raise click.ClickException(
                        f"--shape-config symbolic dimension '{sym_name}' must be "
                        f"a scalar integer, got {value!r}."
                    )
                try:
                    coerced_value = int(value)
                except (OverflowError, TypeError, ValueError) as e:
                    raise click.ClickException(
                        f"--shape-config symbolic dimension '{sym_name}' must be "
                        f"a scalar integer, got {value!r}."
                    ) from e
                try:
                    is_integral = isinstance(value, str) or value == coerced_value
                except (TypeError, ValueError):
                    is_integral = False
                if not is_integral:
                    raise click.ClickException(
                        f"--shape-config symbolic dimension '{sym_name}' must be "
                        f"a scalar integer, got {value!r}."
                    )
                resolved.append(coerced_value)
            elif i == 0:
                # First dimension is almost always batch
                resolved.append(batch_size)
            else:
                # Use position-based default
                default = DYNAMIC_DIM_DEFAULTS.get(i, 128)
                resolved.append(default)
                logger.debug(
                    "Resolved dynamic dim %d for '%s' to %d",
                    i,
                    input_name,
                    default,
                )
        else:
            resolved.append(int(dim))

    return tuple(resolved)


def load_input_data(
    path: Path,
    io_config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Load benchmark inputs from a ``.npz`` file, validated against the model.

    Thin wrapper over the shared
    :func:`winml.modelkit.datasets.input_data.load_input_data`, which is also
    used by ``winml eval --mode compare --input-data``. Imported lazily so
    ``winml perf`` startup does not pull in the datasets package unless
    ``--input-data`` is actually used.
    """
    from ..datasets.input_data import load_input_data as _load_input_data

    return _load_input_data(path, io_config)


def _runtime_input_shapes(
    model_path: Path, input_data: Path | None, shape_config: dict | None, batch_size: int
) -> tuple[dict[str, tuple[int, ...]], dict[str, int]]:
    """Resolve source-ONNX shapes before compilation without allocating input tensors."""
    import zipfile

    from ..onnx import get_io_config
    from ..session.runtime_session import _symbolic_dimensions_for_inputs

    io_config = get_io_config(model_path)
    if not any(dim is None for shape in io_config["input_shapes"] for dim in shape):
        return {}, {}
    shapes: dict[str, tuple[int, ...]] = {}
    if input_data is not None:
        import numpy as np

        if input_data.suffix.lower() != ".npz":
            raise click.UsageError("--input-data must be a named .npz archive.")
        try:
            with zipfile.ZipFile(input_data) as archive:
                members = archive.namelist()
                expected = [name + ".npy" for name in io_config["input_names"]]
                if len(members) != len(expected) or set(members) != set(expected):
                    raise ValueError("archive keys must exactly match ONNX input names")
                for name in io_config["input_names"]:
                    with archive.open(name + ".npy") as stream:
                        version = np.lib.format.read_magic(stream)
                        shape, _, dtype = _read_numpy_header(stream, version)
                        if dtype.hasobject:
                            raise ValueError("object input arrays are unsupported")
                        shapes[name] = shape
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise click.UsageError(f"Cannot read concrete --input-data shapes: {exc}") from exc
    else:
        for name, shape, symbolic in zip(
            io_config["input_names"],
            io_config["input_shapes"],
            io_config["input_symbolic_shapes"],
            strict=True,
        ):
            full_shape = (shape_config or {}).get(name)
            if isinstance(full_shape, (list, tuple)):
                # Preserve original values for strict integer/static-axis validation.
                shapes[name] = tuple(full_shape)
            else:
                shapes[name] = _resolve_shape(
                    shape, name, batch_size, symbolic_shape=symbolic, shape_config=shape_config
                )
    return shapes, _symbolic_dimensions_for_inputs(io_config, shapes)


def _read_numpy_header(
    stream: IO[bytes], version: tuple[int, int]
) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read only a bounded NPY header using NumPy's public format API."""
    import numpy as np

    if version == (3, 0):
        from io import BytesIO

        # V3 uses V2's layout but UTF-8 rather than Latin-1. Escape Unicode in the
        # literal header so the public V2 parser preserves field names exactly.
        size_bytes = stream.read(4)
        if len(size_bytes) != 4:
            raise EOFError("Truncated NPY header length")
        size = int.from_bytes(size_bytes, "little")
        if size > 10_000:
            raise ValueError("NPY header exceeds the 10000-byte safety limit")
        header = stream.read(size)
        if len(header) != size:
            raise EOFError("Truncated NPY header")
        ascii_header = header.decode("utf-8").encode("ascii", "backslashreplace")
        stream = BytesIO(len(ascii_header).to_bytes(4, "little") + ascii_header)
        version = (2, 0)

    if version == (1, 0):
        result: tuple[tuple[int, ...], bool, np.dtype] = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        result = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY version: {version}")
    return result


def _ort_options_for_dimensions(dimensions: dict[str, int]) -> Any:
    """Create fresh ORT options with concrete dimensions before eager session creation."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    for name, extent in dimensions.items():
        options.add_free_dimension_override_by_name(name, extent)
    return options


def effective_batch_size(
    inputs: dict[str, np.ndarray],
    input_names: list[str],
    requested: int,
) -> int:
    """The batch dimension actually present in the generated inputs.

    The requested ``--batch-size`` only lands on inputs whose leading
    dimension is dynamic; a model with a statically-fixed batch dim ignores
    it (see :func:`_resolve_shape`). Throughput (samples/sec) must be scaled
    by what the session actually ran, not by what was asked, or a static-batch
    model reports ``requested / latency`` while only processing one batch per
    call -- inflating samples/sec by ``requested``.

    Reads the leading dim back from the first batched (rank >= 1) input,
    matching the "first dim is batch" convention used throughout this module.
    Falls back to ``requested`` when no batched input exists (e.g. all-scalar
    inputs), which preserves the prior behavior for that edge case.

    Single-input assumption: only the first batched input is inspected. For
    multimodal or encoder-decoder models whose batched inputs disagree on the
    leading dim (e.g. an image batch of 4 alongside a differently batched
    tensor), the reported value reflects only the first batched input.
    """
    for name in input_names:
        arr = inputs.get(name)
        if arr is not None and arr.ndim >= 1:
            return int(arr.shape[0])
    return requested


# =============================================================================
# Benchmark Engine
# =============================================================================


class PerfBenchmark:
    """Performance benchmarking engine.

    Orchestrates model loading, data generation, benchmark execution,
    and result collection.

    Example:
        >>> config = BenchmarkConfig(model_id="microsoft/resnet-50", device="npu")
        >>> benchmark = PerfBenchmark(config)
        >>> result = benchmark.run()
        >>> print(f"Mean latency: {result.mean_ms:.2f} ms")  # ~2ms on NPU/QNN EP
    """

    def __init__(self, config: BenchmarkConfig) -> None:
        """Initialize benchmark with configuration."""
        self.config = config
        self._model: WinMLPreTrainedModel | WinMLCompositeModel | None = None
        self._inputs: dict[str, np.ndarray] | None = None
        self._ep_device: WinMLEPDevice | None = None
        self._effective_batch: int = config.batch_size
        self._memory: dict[str, float | None] | None = None
        self._memory_measurement: dict[str, Any] | None = None
        self._process_memory: dict[str, Any] | None = None
        self._memory_tracker: ProcessMemoryTracker | None = None
        self._load_memory: dict[str, Any] | None = None
        self._runtime_backend = resolve_runtime_api_backend(
            config.runtime, config.model_id, config.backend
        )
        # Concrete device + EP resolved from the config's request, populated by
        # _resolve_device_ep() on the first call (before the build). The config
        # keeps the raw request (e.g. "auto"); these hold what actually drives
        # the build and inference.
        self._resolved_device: str | None = None
        self._resolved_ep: EPNameOrAlias | None = None
        self._initial_ep_monitor: WinMLEPMonitor | None = None
        self._traced_ep: str | None = None

    def _resolve_device_ep(self) -> None:
        """Resolve the concrete target device + EP, failing fast on a bad combo.

        Idempotent: resolves once, then returns cached values. Called at the
        start of model loading so an unavailable/invalid device+EP raises here —
        before the export/optimize/quantize/compile pipeline runs — instead of
        only surfacing at session.compile(). Deriving a concrete EP also lets the
        build's static analyzer target one EP instead of aggregating across all
        of them (WinMLAutoModel itself stays permissive: ep=None is a valid
        library mode).

        For ``winml-runtime``, the Runtime native payload is loaded before
        ``auto_device()`` can register an EP DLL. This pins the Runtime's matched
        native dependencies and makes the load-order requirement part of target
        resolution instead of relying on every caller to remember it.

        Raises:
            ValueError: If the requested device/EP combination is unavailable
                or invalid (propagated from ``resolve_device``).
        """
        if self._resolved_device is not None:
            return

        with suppress_native_warnings(enabled=True):
            from ..session import EPDeviceTarget, resolve_device

        with suppress_native_warnings(enabled=True):
            # resolve_device() availability-checks even when --ep is explicit, so a
            # named-but-absent EP is caught here too.
            target = resolve_device(
                EPDeviceTarget(
                    ep=self.config.ep or "auto",
                    device=self.config.device or "auto",
                    source=self.config.ep_source,
                ),
                backend=self._runtime_backend,
            )
            self._ep_device = _resolve_perf_ep_device(
                target, self.config.device_luid, self.config.ep_options
            )
        self._resolved_device = target.device
        self._resolved_ep = cast("EPNameOrAlias", target.ep)

    @property
    def resolved_device(self) -> str | None:
        """Concrete device driving the build/inference (``None`` until resolved)."""
        return self._resolved_device

    @property
    def resolved_ep(self) -> EPNameOrAlias | None:
        """Concrete EP driving the build/inference (``None`` until resolved)."""
        return self._resolved_ep

    def close(self) -> None:
        """Release native sessions held by the benchmarked model."""
        model = self._model
        self._model = None
        self._inputs = None
        if model is not None:
            self._release_model_sessions(model)

    def _release_model_sessions(self, model: Any) -> None:
        sub_models = getattr(model, "sub_models", None)
        if isinstance(sub_models, dict):
            for sub_model in sub_models.values():
                self._release_model_sessions(sub_model)

        session = getattr(model, "_session", None)
        if session is not None:
            with suppress_native_warnings(enabled=True):
                session.reset()

    @property
    def _is_composite(self) -> bool:
        """Composite models orchestrate multiple sub-sessions (e.g. CLIP/SigLIP).

        Uses a concrete ``isinstance(..., WinMLCompositeModel)`` check rather
        than duck-typing on ``sub_models`` so a future single-session model
        carrying an unrelated ``sub_models`` attribute can't be misrouted.
        Keep the import local so command discovery does not load model wrappers.
        """
        from ..models.winml.composite_model import WinMLCompositeModel

        return isinstance(self._model, WinMLCompositeModel)

    @property
    def _sub_models(self) -> dict[str, WinMLPreTrainedModel]:
        """Sub-models of a composite model (only valid when ``_is_composite``)."""
        from ..models.winml.composite_model import WinMLCompositeModel

        assert isinstance(self._model, WinMLCompositeModel)
        return self._model.sub_models

    @property
    def _single(self) -> WinMLPreTrainedModel:
        """The model under benchmark, narrowed to a single-session model.

        Only valid for non-composite models: composites dispatch to
        ``_run_sub_models``, which benchmarks each sub-model through a child
        ``PerfBenchmark`` whose ``_model`` is itself single-session. Exposes
        ``io_config`` / ``device`` / ``ep_name`` / ``task`` directly (the
        session caches ``io_config``), so callers read ``self._single.*``
        rather than going through per-attribute wrappers.
        """
        assert self._model is not None
        return cast("WinMLPreTrainedModel", self._model)

    def run(self) -> BenchmarkResult | dict[str, BenchmarkResult]:
        """Run with the model-free baseline device retained through final measurements."""
        try:
            with ExitStack() as stack:
                if self.config.op_tracing == "basic" and self.config.runtime == "winml-ort":
                    from ..session import short_ep_name

                    ep = short_ep_name(self.config.ep) if self.config.ep else "auto"
                    if ep in ("vitisai", "auto") and self.config.device.lower() in ("auto", "npu"):
                        from ..ep_path import EP_CATALOG
                        from ..session.monitor import VitisAIOpMonitor

                        # Hardware discovery does not load the EP or initialize XRT.
                        # Non-AMD auto runs must not depend on XRT configuration.
                        if ep == "vitisai" or EP_CATALOG.is_compatible(
                            "VitisAIExecutionProvider", device_type="npu"
                        ):
                            output_dir = (
                                self.config.output_path.parent
                                if self.config.output_path
                                else Path.cwd()
                            )
                            stack.enter_context(VitisAIOpMonitor.profiling_environment(output_dir))
                return self._run_with_memory()
        finally:
            if self._memory_tracker is not None:
                self._memory_tracker.close()

    def _run_with_memory(self) -> BenchmarkResult | dict[str, BenchmarkResult]:
        """Execute full benchmark pipeline.

        Returns:
            A single ``BenchmarkResult`` for single-session models, or a
            ``{sub_model_name: BenchmarkResult}`` mapping for composite models
            (e.g. CLIP/SigLIP dual-encoders). Composite models have no single
            ORT session, so each sub-model is benchmarked individually rather
            than timing the aggregate ``forward()`` pass.
        """
        self._memory = self._memory_measurement = self._process_memory = None
        self._load_memory = None
        if self.config.memory:
            from ..session.monitor import ProcessMemoryTracker

            self._memory_tracker = ProcessMemoryTracker(
                backend=self.config.memory_backend,
                interval=0.01 if self.config.memory_backend == "dxgi" else 0.05,
            )
            self._memory_tracker.start()
        try:
            # [1] Load model (build pipeline: optimize, cache, etc.)
            logger.info("Loading model: %s", self.config.model_id)
            self._load_model()
            if self._memory_tracker is not None:
                self._memory_tracker.checkpoint("after_load")
            assert self._model is not None

            if self._is_composite:
                # Composite-ness is only known after _load_model, so this guard
                # can't live with the up-front --module / --runtime checks. Without
                # it, each sub-model's child benchmark calls load_input_data with a
                # single .npz that can't match two different encoders' input names,
                # surfacing as a re-wrapped "Sub-model '…' failed" RuntimeError
                # instead of a clean up-front error.
                if self.config.input_data is not None:
                    raise click.UsageError(
                        "--input-data is not supported for composite (dual-encoder) "
                        "models; each sub-model has its own inputs that a single "
                        ".npz cannot address."
                    )
                # Components were constructed together; do not attribute the parent
                # model-load baseline to each already-loaded child.
                if self._memory_tracker is not None:
                    self._memory_tracker.stop()
                    self._memory_tracker = None
                return self._run_sub_models()
            return self._run_single()
        finally:
            if self._memory_tracker is not None:
                self._memory_tracker.stop()
                self._memory_tracker = None

    def _run_sub_models(self) -> dict[str, BenchmarkResult]:
        """Benchmark each sub-model of a composite individually.

        Each sub-model is itself a single-session ``WinMLAutoModel``, so it is
        benchmarked through the standard single-model pipeline by spawning a
        child ``PerfBenchmark`` with the already-loaded sub-model. Results are
        keyed by sub-model name for per-component reporting.
        """
        results: dict[str, BenchmarkResult] = {}
        for name, sub in self._sub_models.items():
            logger.info("Benchmarking sub-model '%s'", name)
            SafeConsole(stderr=True).print(f"\n[bold]Sub-model:[/bold] {name}")
            child = PerfBenchmark(replace(self.config, op_tracing=None))
            child._model = sub
            # A composite is resolved once (via the parent's _load_model); each
            # sub-model shares that resolved target. Copy the parent's resolved
            # device/EP state so the child's pre-benchmark block and downstream
            # logic see a fully-initialized target instead of the constructor
            # defaults (None), which would trip the _run_single invariant.
            child._ep_device = self._ep_device
            child._resolved_device = self._resolved_device
            child._resolved_ep = self._resolved_ep
            try:
                results[name] = child._run_single()
            except Exception as exc:
                logger.error("Benchmarking sub-model '%s' failed", name)
                raise RuntimeError(f"Sub-model '{name}' failed: {exc}") from exc
        return results

    def _run_single(self) -> BenchmarkResult:
        """Benchmark a single session and clean up memory tracking on failure."""
        if self.config.memory and self._memory_tracker is None:
            from ..session.monitor import ProcessMemoryTracker

            self._memory_tracker = ProcessMemoryTracker(
                adapter_luid=self._resolve_adapter_luid(),
                scope="already_loaded_component_through_inference",
                backend=self.config.memory_backend,
            )
            self._memory_tracker.start()
            self._memory_tracker.checkpoint("after_load")
        try:
            return self._run_single_impl()
        finally:
            if self._memory_tracker is not None:
                self._memory_tracker.stop()
                self._memory_tracker = None

    def _run_single_impl(self) -> BenchmarkResult:
        """Run with the lifecycle baseline captured before model construction."""
        assert self._model is not None

        # Compile session early so model.device is resolved for display.
        with suppress_native_warnings(enabled=True):
            self._single._session.compile()

        if self._memory_tracker is not None:
            self._memory_tracker.record_model_ready()
            self._load_memory = self._memory_tracker.load_memory()
            self._memory_tracker.checkpoint("after_compile")

        # Inputs must not inflate the model load footprint.
        logger.info("Generating benchmark inputs")
        self._generate_inputs()

        # Pre-benchmark identity block (model + device sub-blocks).
        # opset is not currently extracted on this path; pass None.
        io_cfg = self._single.io_config
        pre_bench_common: dict[str, Any] = {
            "model_id": self.config.model_id,
            "task": self._single.task or self.config.task,
            "opset": None,
            "inputs": _io_specs_from_config(io_cfg, prefix="input"),
            "outputs": _io_specs_from_config(io_cfg, prefix="output"),
            "cached_onnx_path": (
                str(self._single._onnx_path) if getattr(self._single, "_onnx_path", None) else None
            ),
            "onnx_file": None,
        }
        assert self._ep_device is not None
        pre_bench_kwargs = _pre_bench_kwargs_from_ep_device(self._ep_device, **pre_bench_common)
        print_pre_bench_block(
            SafeConsole(stderr=True),
            runtime_api_backend=self._runtime_backend,
            **pre_bench_kwargs,
        )

        # [3] Run benchmark
        if self.config.duration is not None:
            logger.info(
                "Running benchmark: %gs duration + %d warmup",
                self.config.duration,
                self.config.warmup,
            )
        else:
            logger.info(
                "Running benchmark: %d iterations + %d warmup",
                self.config.iterations,
                self.config.warmup,
            )
        stats = self._run_benchmark()

        if self._memory_tracker is not None:
            self._memory_tracker.checkpoint("after_inference")
            self._memory_tracker.stop()
            self._memory = self._memory_tracker.to_dict()
            self._memory_measurement = self._memory_tracker.metadata()
            self._process_memory = self._memory_tracker.sampled()

        # [4] Collect results
        logger.info("Collecting results")
        return self._collect_results(stats)

    def _load_model(self) -> None:
        """Load model via WinMLAutoModel.

        Both HF model IDs and pre-exported .onnx files flow through this
        single path so latency numbers stay comparable: HF runs export →
        optimize → [quantize] → [compile], and ONNX runs the same pipeline
        minus export.
        """
        with suppress_native_warnings(enabled=True):
            from ..config import WinMLBuildConfig
            from ..models import WinMLAutoModel

        # Resolve the concrete device + EP first so a bad combo fails fast,
        # before from_pretrained/from_onnx kick off the build pipeline.
        self._resolve_device_ep()
        if self._memory_tracker is not None:
            _, bound_device = _get_ep_device_binding(self._ep_device, self.config.ep_options)
            self._memory_tracker.bind_before_load(
                self._resolve_adapter_luid(),
                device=bound_device or self._resolved_device or self.config.device or "auto",
            )
        assert self._ep_device is not None

        if (
            self.config.op_tracing == "basic"
            and self.config.runtime == "winml-ort"
            and self._ep_device.device.ep_name == "VitisAIExecutionProvider"
        ):
            self._initial_ep_monitor = _open_ep_monitor_or_exit(
                op_tracing=self.config.op_tracing,
                ep=self._ep_device.device.ep_name,
                device=self._ep_device.device.device_type.lower(),
                output_dir=(
                    self.config.output_path.parent if self.config.output_path else Path.cwd()
                ),
            )

        model_id = self.config.model_id
        model_path = Path(model_id)
        is_onnx = model_path.suffix.lower() == ".onnx"
        is_mlir = model_path.suffix.lower() == ".mlir"
        if (is_onnx or is_mlir) and not model_path.exists():
            # Surface a clear error for programmatic callers. The CLI guards
            # this earlier, but without this check from_pretrained would fall
            # through to HF loading and produce a confusing "not a valid JSON
            # file" error from AutoConfig.
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Composite auto-detection. A bare seq2seq model such as T5 auto-detects
        # to a granular single-model task (text2text-generation) and would
        # benchmark only the decoder.
        #
        # Why this differs from build/export: those commands *fan out* into one
        # independent build per sub-model, so they use resolve_composite_components
        # -> a {name: sub_model_task} map (encoder=feature-extraction,
        # decoder=text2text-generation) and never construct a composite object.
        # perf instead loads ONE live WinMLCompositeModel and benchmarks its
        # sub-models, which requires a registered composite *pipeline* task
        # (translation/summarization) to route WinMLAutoModel.from_pretrained --
        # a different namespace from the sub-model tasks. resolve_composite_load_task
        # bridges detection to that loadable pipeline task. Explicit --task and
        # ONNX inputs keep their resolved task untouched.
        resolved_task = self.config.task
        if not is_onnx and not is_mlir and resolved_task is None:
            from ..loader.resolution import resolve_composite_load_task

            try:
                resolved_task = resolve_composite_load_task(model_id)
            except OSError as e:
                # Config not resolvable (e.g. invalid or unreachable model id).
                # Fall back to single-model loading; from_pretrained re-attempts
                # the config load and surfaces a clear error if the id is truly
                # bad. Mirrors build's composite-detection guard.
                logger.debug("Composite detection unavailable (config not resolvable): %s", e)

        # Only override config for explicitly requested build/export changes.
        override: WinMLBuildConfig | dict[str, Any] | None = None
        if self.config.export_overrides:
            if is_onnx:
                raise ValueError(
                    "Export overrides are only supported for HuggingFace model inputs."
                )
            override_dict: dict[str, Any] = {"export": self.config.export_overrides}
            if self.config.no_quantize:
                override_dict["quant"] = None
            override = override_dict
        elif self.config.no_quantize:
            override = WinMLBuildConfig(quant=None)

        common_kwargs: dict[str, Any] = {
            "task": resolved_task,
            "config": override,
            "ep_device": self._ep_device,
            "device": self.config.device,
            "ep": self.config.ep,
            "precision": self.config.precision,
            "provider_options": self.config.ep_options,
            **cli_utils.cache_extra_kwargs(
                use_cache=self.config.use_cache,
                rebuild=self.config.rebuild,
            ),
            "shape_config": self.config.shape_config,
            "allow_unsupported_nodes": self.config.allow_unsupported_nodes,
            "no_compile": self.config.no_compile,
            "runtime": self.config.runtime,
            "backend": self._runtime_backend,
            # optimize/analyze/max-optim toggles, forwarded by WinMLAutoModel to
            # build_hf_model / build_onnx_model. Shared mapping with build/eval.
            **cli_utils.build_pipeline_extra_kwargs(
                optimize=not self.config.no_optimize,
                analyze=not self.config.no_analyze,
                max_optim_iterations=self.config.max_optim_iterations,
            ),
        }
        if self._initial_ep_monitor is not None:
            from ..compiler import EPConfig

            # AMD workaround: XRT's first session must already be profiled.
            # Keep the monitor out of model-loading APIs; pass ordinary options.
            initial_monitor = self._initial_ep_monitor
            common_kwargs["ep_config"] = EPConfig(enable_ep_context=False)
            common_kwargs["provider_options"] = {
                **(self.config.ep_options or {}),
                **initial_monitor.get_provider_options(),
            }

            def profiling_session_options() -> Any:
                import onnxruntime as ort

                options = ort.SessionOptions()
                initial_monitor.configure_session_options(options)
                return options

            common_kwargs["session_options"] = profiling_session_options

        if is_onnx:
            runtime_shapes: dict[str, tuple[int, ...]] = {}
            runtime_cgc = self.config.runtime == "winml-runtime" and self._runtime_backend == "cgc"
            ort_cgc = (
                self.config.runtime == "winml-ort"
                and self._ep_device.device.ep_name == "WinMLCGExecutionProvider"
            )
            if runtime_cgc or ort_cgc:
                runtime_shapes, dimensions = _runtime_input_shapes(
                    model_path,
                    self.config.input_data,
                    self.config.shape_config,
                    self.config.batch_size,
                )
                if ort_cgc and dimensions:
                    common_kwargs["session_options"] = lambda: _ort_options_for_dimensions(
                        dimensions
                    )
            with suppress_native_warnings(enabled=True):
                self._model = WinMLAutoModel.from_onnx(
                    onnx_path=model_path,
                    skip_build=self.config.skip_build,
                    compile_provider_options=self.config.compile_ep_options,
                    **common_kwargs,
                )
            if runtime_cgc and runtime_shapes:
                from ..session.runtime_session import WinMLRuntimeSession

                # Keep the lazy import visible to CodeQL as well as type checkers.
                runtime_session = cast(WinMLRuntimeSession, self._single._session)  # noqa: TC006
                runtime_session.set_input_shapes(runtime_shapes)
        elif is_mlir:
            with suppress_native_warnings(enabled=True):
                self._model = WinMLAutoModel.from_mlir(
                    mlir_path=model_path,
                    ep_device=self._ep_device,
                    task=resolved_task,
                    runtime=self.config.runtime,
                    backend="cgc",
                )
        else:
            with suppress_native_warnings(enabled=True):
                self._model = WinMLAutoModel.from_pretrained(
                    model_id,
                    **common_kwargs,
                )

    def _generate_inputs(self) -> None:
        """Generate random inputs, or load real inputs from a .npz file."""
        io_config = self._single.io_config
        if self.config.input_data is not None:
            self._inputs = load_input_data(self.config.input_data, io_config)
            self._effective_batch = effective_batch_size(
                self._inputs,
                io_config["input_names"],
                self.config.batch_size,
            )
            logger.info(
                "Loaded benchmark inputs from %s (effective batch %d)",
                self.config.input_data,
                self._effective_batch,
            )
            return

        self._inputs = generate_random_inputs(
            io_config=io_config,
            batch_size=self.config.batch_size,
            shape_config=self.config.shape_config,
        )
        self._effective_batch = effective_batch_size(
            self._inputs,
            io_config["input_names"],
            self.config.batch_size,
        )
        if self._effective_batch != self.config.batch_size:
            logger.warning(
                "Requested --batch-size %d could not be applied: the model's "
                "leading input dimension is statically %d. Throughput is scaled "
                "by the actual batch (%d), not the requested value.",
                self.config.batch_size,
                self._effective_batch,
                self._effective_batch,
            )

    def _resolve_adapter_luid(self) -> str | None:
        """Use only the bound adapter's LUID for VRAM queries."""
        if sys.platform != "win32":
            return None

        bound_luid, _ = _get_ep_device_binding(
            self._ep_device,
            self.config.ep_options,
        )
        return bound_luid

    def _run_benchmark(self) -> PerfStats:
        """Execute benchmark iterations with timing.

        Dispatches to the monitored path whenever ``--monitor`` was passed OR
        ``--op-tracing`` was requested. Op-tracing requires the EP monitor to
        wrap ``session.perf()``, so the simple no-monitor path cannot fulfill
        it; routing both flags through the same code path guarantees parity.
        """
        if self.config.monitor or self.config.op_tracing:
            return self._run_benchmark_monitored()
        return self._run_benchmark_simple()

    def _run_benchmark_simple(self) -> PerfStats:
        """Execute benchmark without live monitoring."""
        assert self._inputs is not None
        total_iterations = self.config.warmup + self.config.iterations

        session = self._single._session
        with _native_warning_filtered_perf(session, warmup=self.config.warmup) as ctx:
            if self.config.warmup_seconds > 0:
                started = time.perf_counter()
                count = 0
                while (
                    count < self.config.warmup
                    or time.perf_counter() - started < self.config.warmup_seconds
                ):
                    ctx.stats.warmup = count + 1
                    session.run(self._inputs)
                    count += 1
                self._timed_warmup = {
                    "count": count,
                    "duration_ms": (time.perf_counter() - started) * 1000,
                    "minimum_count": self.config.warmup,
                    "minimum_seconds": self.config.warmup_seconds,
                }
                total_iterations = self.config.iterations
                if self._memory_tracker is not None:
                    self._memory_tracker.checkpoint("steady_inference")
            if self.config.memory_backend == "dxgi":
                steady_start = time.perf_counter()
                measured = 0
                minimum_seconds = max(10.0, self.config.duration or 0.0)
                while (
                    measured < self.config.iterations
                    or time.perf_counter() - steady_start < minimum_seconds
                ):
                    session.run(self._inputs)
                    measured += 1
                self._steady_measurement = {
                    "count": measured,
                    "duration_ms": (time.perf_counter() - steady_start) * 1000,
                }
            else:
                _run_simple_loop(
                    session,
                    self._inputs,
                    total_iterations,
                    warmup=0 if self.config.warmup_seconds > 0 else self.config.warmup,
                    duration_sec=self.config.duration,
                )

        # Expose ctx for post-benchmark reporting (parity with monitored path).
        self._perf_ctx = ctx
        return cast("PerfStats", ctx.stats)

    def _run_benchmark_monitored(self) -> PerfStats:
        """Execute benchmark with live hardware monitoring and/or op-tracing.

        Resolves the EP-specific monitor (e.g., QNNMonitor, VitisAIMonitor)
        via :func:`_resolve_ep_monitor` (NullEPMonitor when nothing applies).
        The EP monitor is integrated into ``session.perf()`` so op-tracing
        observes the user's actual benchmark iterations.

        HWMonitor (system-wide CPU/RAM/NPU metrics) is engaged only when
        ``--monitor`` was set. Op-tracing still uses the EP monitor required to
        collect its profiling artifacts, without enabling hardware telemetry.
        """
        from ..session.monitor.hw_monitor import HWMonitor

        assert self._inputs is not None
        total_iterations = self.config.warmup + self.config.iterations

        output_dir = self.config.output_path.parent if self.config.output_path else Path.cwd()
        # Route the monitor off the *resolved* EP/device (what the session
        # actually bound), not the raw request. This keeps a canonical EP name,
        # a short alias, or an auto-resolved target all dispatching to the
        # correct EP monitor (e.g. QNN op-tracing) instead of the raw string.
        resolved_ep = self._single.ep_name or self._resolved_ep or self.config.ep
        resolved_device = self._single.device or self._resolved_device or self.config.device
        ep_monitor = self._initial_ep_monitor or _open_ep_monitor_or_exit(
            op_tracing=self.config.op_tracing,
            ep=resolved_ep,
            device=resolved_device,
            output_dir=output_dir,
        )

        # Keep system telemetry under explicit --monitor control. The EP monitor
        # remains active independently when op-tracing needs profiling data.
        hw_available = self.config.monitor and HWMonitor.is_available()
        if self.config.monitor and not hw_available:
            SafeConsole(stderr=True).print(
                "[yellow]Warning:[/yellow] HWMonitor unavailable on this system. "
                "Running without hardware monitoring."
            )

        # Monitor the bound adapter's LUID; without one, disable adapter
        # sampling rather than discovering a different GPU/NPU by EP name.
        ep_name = cast("EPName | None", self._single.ep_name)
        monitor_device = self._single.device or self.config.device or "auto"
        effective_monitor_device, adapter_luid, adapter_device = _get_monitor_binding(
            self._ep_device,
            monitor_device,
            self.config.ep_options,
        )

        session = self._single._session
        # Remove this opt-in once AMD supports profiling after session rebuilds.
        reuse_options = {"reuse_session": True} if self._initial_ep_monitor is not None else {}
        if hw_available:
            hw_monitor = HWMonitor(
                poll_interval_ms=_HW_POLL_INTERVAL_MS,
                device=effective_monitor_device,
                ep_name=ep_name,
                adapter_luid=adapter_luid,
                adapter_device=adapter_device if adapter_luid is not None else None,
            )
            with (
                _native_warning_filtered_perf(
                    session, warmup=self.config.warmup, monitor=ep_monitor, **reuse_options
                ) as ctx,
                hw_monitor as hw,
            ):
                self._traced_ep = self._single.ep_name
                _run_monitored_loop(
                    session,
                    self._inputs,
                    ctx.stats,
                    hw,
                    total_iterations=total_iterations,
                    warmup=self.config.warmup,
                    model_id=self.config.model_id,
                    device=monitor_device,
                    duration_sec=self.config.duration,
                )
                self._hw_metrics = hw.to_dict()

            # EP proof / op-trace data — dispatch via typed accessor when
            # available, falling through to to_dict() for transitional
            # proof-of-execution monitors. See _monitor_to_json_dict.
            ep_dict = _monitor_to_json_dict(ctx.monitor)
            if ep_dict:  # NullEPMonitor returns {}, real monitors return data
                self._hw_metrics["ep_proof"] = ep_dict
        else:
            # No --monitor (or HWMonitor unavailable): run with the EP monitor
            # only so op-tracing and proof-of-execution still work.
            with _native_warning_filtered_perf(
                session, warmup=self.config.warmup, monitor=ep_monitor, **reuse_options
            ) as ctx:
                self._traced_ep = self._single.ep_name
                _run_simple_loop(
                    session,
                    self._inputs,
                    total_iterations,
                    warmup=self.config.warmup,
                    duration_sec=self.config.duration,
                )
            ep_dict = _monitor_to_json_dict(ctx.monitor)
            if ep_dict:
                self._hw_metrics = {"ep_proof": ep_dict}

        # Store the op-trace context for post-benchmark reporting
        self._perf_ctx = ctx
        return cast("PerfStats", ctx.stats)

    def _collect_results(self, stats: PerfStats) -> BenchmarkResult:
        """Collect benchmark results from PerfStats."""
        import numpy as np

        io_config = self._single.io_config

        # Calculate throughput. Scale by the batch the session actually ran
        # (self._effective_batch), not the requested config.batch_size, which a
        # static-batch model silently ignores during input generation.
        mean_latency_sec = stats.mean_ms / 1000.0
        samples_per_sec = self._effective_batch / mean_latency_sec if mean_latency_sec > 0 else 0
        batches_per_sec = 1.0 / mean_latency_sec if mean_latency_sec > 0 else 0

        # Calculate standard deviation
        samples = stats.samples_ms
        std_ms = float(np.std(samples)) if samples else 0.0

        # Calculate warmup mean latency
        warmup_samples = stats.all_samples_ms[: stats.warmup]
        warmup_mean_ms = float(np.mean(warmup_samples)) if warmup_samples else 0.0

        return BenchmarkResult(
            config=self.config,
            warmup_measurement=getattr(self, "_timed_warmup", None),
            # Model info
            input_names=io_config["input_names"],
            input_shapes=[list(s) if s else [] for s in io_config["input_shapes"]],
            input_types=[str(t) for t in io_config["input_types"]],
            output_names=io_config["output_names"],
            output_shapes=[list(s) if s else [] for s in io_config["output_shapes"]],
            model_precision=io_config.get("precision"),
            # Latency stats
            mean_ms=stats.mean_ms,
            min_ms=stats.min_ms,
            max_ms=stats.max_ms,
            p50_ms=stats.p50_ms,
            p90_ms=stats.p90_ms,
            p95_ms=stats.p95_ms,
            p99_ms=stats.p99_ms,
            std_ms=std_ms,
            warmup_mean_ms=warmup_mean_ms,
            raw_samples_ms=stats.samples_ms,
            # Throughput
            samples_per_sec=samples_per_sec,
            batches_per_sec=batches_per_sec,
            effective_batch_size=self._effective_batch,
            # Actual values (resolved after build + compile)
            actual_device=self._single.device,
            actual_task=self._single.task or self.config.task or "auto-detected",
            actual_ep=cast("EPName | None", self._single.ep_name or self._traced_ep),
            running_model_path=str(self._single.running_model_path),
            # Hardware monitor metrics (only present when --monitor is used)
            hw_monitor=getattr(self, "_hw_metrics", None),
            # Memory profile (only present when --memory is used)
            memory_profile=self._memory,
            memory_measurement=self._memory_measurement,
            process_memory=self._process_memory,
            load_memory=self._load_memory,
        )


# =============================================================================
# Per-Module Perf
# =============================================================================


def _perf_modules(
    *,
    hf_model: str,
    module_class: str,
    task: str | None,
    iterations: int,
    warmup: int,
    duration: float | None = None,
    batch_size: int,
    no_quantize: bool,
    no_optimize: bool,
    no_analyze: bool,
    max_optim_iterations: int | None,
    no_compile: bool,
    output: Path | None,
    verbose: bool,
    console: Console,
    monitor: bool = False,
    device: str = "auto",
    ep: EPNameOrAlias | None = None,
    ep_source: str | None = None,
    device_luid: str | None = None,
    ep_options: dict[str, str] | None = None,
    precision: str = "auto",
    allow_unsupported_nodes: bool = False,
    rebuild: bool = False,
    use_cache: bool = True,
) -> None:
    """Run per-module build and benchmark for matching submodules.

    Generates module configs via generate_build_config(module=...), builds
    each submodule ONNX, then benchmarks via WinMLSession. Results are
    displayed in a summary table and saved to JSON.

    Args:
        hf_model: HuggingFace model ID.
        module_class: Module class name to match (e.g., "BertAttention").
        task: Explicit task override, or None for auto-detection.
        iterations: Number of benchmark iterations.
        warmup: Number of warmup iterations.
        duration: When set, run the benchmark phase for this many wall-clock
            seconds (after warmup) instead of a fixed ``iterations`` count.
        batch_size: Batch size for input generation.
        no_quantize: If True, skip quantization during the per-module build.
        no_optimize: If True, skip graph optimization during the per-module build.
        no_analyze: If True, skip the analyzer loop (forces max_optim_iterations=0).
        max_optim_iterations: Max autoconf re-optimization rounds (None = default 3).
        no_compile: If True, skip the build's compile stage for each module.
        output: Output JSON path, or None for auto-generated path.
        verbose: If True, log exceptions at DEBUG level.
        console: Rich console for output.
        monitor: If True, wrap each per-module benchmark with HWMonitor.
        device: Target device policy ("auto", "cpu", "gpu", "npu").
        ep: Explicit execution provider (e.g., "qnn", "dml"). Overrides
            device-to-provider mapping when set. When ``None``, a concrete EP is
            derived from the resolved device so the analyzer targets one EP.
        ep_source: Optional EP source tag parsed from ``--ep <name>@<source>``,
            threaded into device resolution to pin a specific EP registration.
        device_luid: Adapter LUID from ``winml sys`` to pin runtime inference.
        ep_options: Runtime EP provider options (e.g. QNN
            ``htp_performance_mode``) forwarded to each per-module session.
        precision: Precision mode passed through to the build stage.
        allow_unsupported_nodes: If True, warn instead of failing the build when
            the analyzer reports unsupported nodes that persist.
        rebuild: If True, overwrite cached per-module artifacts and re-run the
            build (mirrors the single-model ``--rebuild``).
        use_cache: If False, build each module in a throwaway temp dir and
            always rebuild, discarding artifacts afterward.
    """
    import contextlib
    import difflib
    import json as json_mod
    import tempfile

    import numpy as np

    from ..build import build_hf_model
    from ..cache import get_cache_dir, get_cache_key, get_model_dir
    from ..config import SubmoduleClassNotFoundError, generate_hf_build_config
    from ..loader.task import get_task_abbrev
    from ..session import (
        DeviceNotFound,
        EPDeviceTarget,
        UnknownListingPick,
        WinMLEPNotDiscovered,
        WinMLEPRegistrationFailed,
        resolve_device,
    )
    from .build import _instantiate_parent_model

    request_device = (device or "auto").lower()
    request_ep = ep
    try:
        resolved_target = resolve_device(
            EPDeviceTarget(ep=request_ep or "auto", device=request_device, source=ep_source)
        )
        resolved_ep_device = _resolve_perf_ep_device(resolved_target, device_luid, ep_options)
    except (
        DeviceNotFound,
        UnknownListingPick,
        WinMLEPNotDiscovered,
        WinMLEPRegistrationFailed,
        ValueError,
    ) as exc:
        raise click.ClickException(f"Error resolving benchmark device: {exc}") from exc
    resolved_device = resolved_target.device
    ep = cast("EPName", resolved_target.ep)

    console.print(f"[dim]Generating module configs for {module_class}...[/dim]")

    try:
        module_configs = generate_hf_build_config(
            model_id=hf_model,
            task=task,
            module=module_class,
            device=resolved_device,
            precision=precision,
            ep=ep,
            export_policy_target=(request_device, request_ep),
        )
    except SubmoduleClassNotFoundError as e:
        # User-error: --module pattern didn't match. List what's available so
        # the user can correct the typo without re-discovering classes manually.
        msg = [f"No modules matching '{e.class_name}' found."]
        suggestions = difflib.get_close_matches(e.class_name, e.available_classes, n=5)
        if suggestions:
            msg.append(f"Did you mean: {', '.join(suggestions)}?")
        if e.available_classes:
            msg.append("Available module class names in this model:")
            msg.append("  " + "\n  ".join(e.available_classes))
        raise click.UsageError("\n".join(msg)) from e
    except Exception as e:
        if verbose:
            logger.exception("Module config generation failed")
        raise click.ClickException(f"Error generating module configs: {e}") from e

    if not module_configs:
        # Defense-in-depth: _find_submodules_by_class now raises on no match,
        # but keep this branch for builders that might bypass it.
        raise click.UsageError(f"No modules matching '{module_class}' found")

    console.print(f"[dim]Found {len(module_configs)} {module_class} instances[/dim]")

    # Instantiate parent with init weights (no pretrained download).
    # Submodule configs intentionally drop `loader.task`, so re-resolve the
    # parent task from the model_id — the same path `generate_hf_build_config`
    # used to compute module_path. Without this, models whose `architectures`
    # field maps to a different task than `get_supported_tasks(model_type)[0]`
    # instantiate the wrong parent class and `get_submodule()` raises
    # AttributeError.
    model_type = module_configs[0].loader.model_type
    if not model_type:
        raise click.ClickException("module configs missing model_type")

    from ..loader import resolve_loader_config

    parent_loader_cfg, _, _, _resolution = resolve_loader_config(model_id=hf_model, task=task)
    parent_model = _instantiate_parent_model(model_type, task=parent_loader_cfg.task)

    # Cache control mirrors auto.py / the single-model path:
    #   --no-use-cache -> build each module in a throwaway temp dir, always
    #                     rebuild, discard afterward
    #   --rebuild      -> reuse the persistent model dir but overwrite artifacts
    # Each module's cache_key folds in loader.module_path (and its I/O shapes),
    # so sibling instances of the same class get distinct keys and coexist in
    # the shared model dir without colliding.
    force_rebuild = cli_utils.cache_extra_kwargs(
        use_cache=use_cache,
        rebuild=rebuild,
    )["force_rebuild"]
    task_abbrev = get_task_abbrev(parent_loader_cfg.task) if parent_loader_cfg.task else "module"
    cache_model_dir = get_model_dir(hf_model, cache_dir=get_cache_dir()) if use_cache else None

    # Optimize/analyze toggles aren't part of ``cfg``; fold them into the cache
    # key so e.g. a later ``--no-optimize`` run doesn't silently reuse a cached
    # optimized artifact (mirrors the single-model path in auto.py).
    build_control_kwargs = cli_utils.build_pipeline_extra_kwargs(
        optimize=not no_optimize,
        analyze=not no_analyze,
        max_optim_iterations=max_optim_iterations,
    )

    all_results: list[dict[str, Any]] = []
    for i, cfg in enumerate(module_configs):
        module_path = cfg.loader.module_path
        if not module_path:
            console.print(f"[red]  Config #{i} missing loader.module_path[/red]")
            all_results.append(
                {
                    "module_path": "unknown",
                    "mean_ms": -1,
                    "p90_ms": -1,
                    "min_ms": -1,
                    "max_ms": -1,
                    "error": "Missing module_path",
                }
            )
            continue
        label = f"{module_class}[{module_path}]"
        console.print(f"[dim]  [{i + 1}/{len(module_configs)}] {label}[/dim]")

        submodule = parent_model.get_submodule(module_path)

        # Skip quant/compile for faster iteration when requested. Quantization
        # and compilation are independent toggles (mirrors the single-model path).
        if no_quantize:
            cfg.quant = None
        if no_compile:
            cfg.compile = None

        # Compute the cache key AFTER the quant/compile mutations above so it
        # reflects what is actually built. Build controls (optimize/analyze
        # toggles) are folded in too since they aren't part of ``cfg``.
        cache_key = get_cache_key(task_abbrev, cfg.generate_cache_key(), build_control_kwargs)

        # Persistent model dir (reused across runs) when caching, else a
        # throwaway temp dir that is removed when the with-block exits.
        build_dir_ctx: Any = (
            contextlib.nullcontext(cache_model_dir)
            if use_cache
            else tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        )
        with build_dir_ctx as build_dir_raw:
            build_dir = Path(build_dir_raw)
            try:
                build_result = build_hf_model(
                    config=cfg,
                    output_dir=build_dir,
                    pytorch_model=submodule,
                    rebuild=force_rebuild,
                    cache_key=cache_key,
                    ep=ep,
                    device=resolved_device,
                    allow_unsupported_nodes=allow_unsupported_nodes,
                    **build_control_kwargs,
                )

                # Benchmark using WinMLSession. Pass the resolved device + EP
                # (and any runtime provider options) through the ergonomic
                # entry so the session binds the same target the build used,
                # instead of pinning CPU regardless of --device/--ep.
                from ..session import WinMLSession

                session = WinMLSession(
                    str(build_result.final_onnx_path),
                    ep_device=resolved_ep_device,
                    provider_options=ep_options,
                )
                io_cfg = session.io_config
                inputs = generate_random_inputs(io_cfg, batch_size=batch_size)

                # Compile session early so session.device is resolved for display
                with suppress_native_warnings(enabled=True):
                    session.compile()

                total_iters = warmup + iterations
                hw_ctx = None
                hw_metrics = None

                if monitor:
                    from ..session.monitor.hw_monitor import HWMonitor

                    if HWMonitor.is_available():
                        (
                            effective_monitor_device,
                            adapter_luid,
                            adapter_device,
                        ) = _get_monitor_binding(
                            resolved_ep_device,
                            resolved_device,
                            ep_options,
                        )
                        hw_ctx = HWMonitor(
                            poll_interval_ms=_HW_POLL_INTERVAL_MS,
                            device=effective_monitor_device,
                            ep_name=cast("EPName | None", session.ep_name),
                            adapter_luid=adapter_luid,
                            adapter_device=(adapter_device if adapter_luid is not None else None),
                        )

                if hw_ctx:
                    # Drive the same live chart single-model mode uses so
                    # --monitor renders a per-module HW utilization chart
                    # instead of silently dumping metrics to JSON (issue #654).
                    with _native_warning_filtered_perf(session, warmup=warmup) as ctx, hw_ctx as hw:
                        _run_monitored_loop(
                            session,
                            inputs,
                            ctx.stats,
                            hw,
                            total_iterations=total_iters,
                            warmup=warmup,
                            model_id=label,
                            device=resolved_device,
                            duration_sec=duration,
                        )
                        # Collect inside the `with` block: hw_ctx.__exit__
                        # stops the monitor, so to_dict() must read while it's
                        # still live (mirrors the single-model path).
                        hw_metrics = hw.to_dict()
                    mod_stats = ctx.stats
                else:
                    with _native_warning_filtered_perf(session, warmup=warmup) as ctx:
                        _run_simple_loop(
                            session,
                            inputs,
                            total_iters,
                            warmup=warmup,
                            duration_sec=duration,
                        )
                    mod_stats = ctx.stats
                result_entry: dict[str, Any] = {
                    "module_path": module_path,
                    "running_model_path": str(session.running_model_path),
                    "mean_ms": round(mod_stats.mean_ms, 3),
                    "p50_ms": round(mod_stats.p50_ms, 3),
                    "p90_ms": round(mod_stats.p90_ms, 3),
                    "p95_ms": round(mod_stats.p95_ms, 3),
                    "p99_ms": round(mod_stats.p99_ms, 3),
                    "min_ms": round(mod_stats.min_ms, 3),
                    "max_ms": round(mod_stats.max_ms, 3),
                    "std_ms": round(
                        float(np.std(mod_stats.samples_ms)) if mod_stats.samples_ms else 0.0,
                        3,
                    ),
                    "throughput_sps": (
                        round(1000.0 / mod_stats.mean_ms, 2) if mod_stats.mean_ms > 0 else 0.0
                    ),
                    # Actual timed sample count. Under a --duration budget each
                    # module runs a different number of iterations, so this is
                    # recorded per instance rather than as one top-level value.
                    "iterations": len(mod_stats.samples_ms),
                }
                if hw_metrics:
                    result_entry["hw_monitor"] = hw_metrics
                all_results.append(result_entry)
            except Exception as e:
                console.print(f"[red]  {label}: Failed ({e})[/red]")
                all_results.append(
                    {
                        "module_path": module_path,
                        "mean_ms": -1,
                        "p90_ms": -1,
                        "min_ms": -1,
                        "max_ms": -1,
                        "error": str(e),
                    }
                )

    # Display results table
    table = Table(title=f"Per-module perf: {module_class}", show_header=True)
    table.add_column("Module path", style="cyan")
    table.add_column("Mean (ms)", justify="right")
    table.add_column("P90 (ms)", justify="right")
    table.add_column("Min (ms)", justify="right")
    table.add_column("Max (ms)", justify="right")

    for r in all_results:
        if r.get("error"):
            table.add_row(r["module_path"], "[red]FAIL[/red]", "", "", "")
        else:
            table.add_row(
                r["module_path"],
                f"{r['mean_ms']:.2f}",
                f"{r['p90_ms']:.2f}",
                f"{r['min_ms']:.2f}",
                f"{r['max_ms']:.2f}",
            )

    console.print()
    console.print(table)
    console.print()

    # Write JSON report
    if output is None:
        output = generate_output_path(hf_model, module_class=module_class)

    module_report = {
        "model_id": hf_model,
        "module_class": module_class,
        "instance_count": len(all_results),
        # Duration mode has no single iteration count (each instance runs its
        # own — see per-instance "iterations"), so the top-level value is null.
        "iterations": None if duration is not None else iterations,
        "warmup": warmup,
        "duration_sec": duration,
        "instances": all_results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json_mod.dump(module_report, f, indent=2)
    console.print(f"[green]Results saved to:[/green] {output}")


# =============================================================================
# Report Generation
# =============================================================================


def _device_string(req_device: str, act_device: str, ep_name: EPName | None) -> str:
    device_str = f"{req_device} ({act_device})" if req_device != act_device else act_device
    if ep_name:
        device_str = f"{device_str} / {ep_name}"
    return device_str


def display_console_report(result: BenchmarkResult, console: SafeConsole) -> None:
    """Display benchmark results in formatted console output.

    Device/EP/DLL/hardware and I/O tensor identity are rendered before
    the benchmark by :func:`print_pre_bench_block`; this function starts
    at the latency table and continues with throughput + hardware
    summary + save-to footer.

    ``BenchmarkResult.actual_device`` / ``actual_task`` remain in the
    JSON report (see the ``config`` block in :meth:`BenchmarkResult.to_dict`)
    even though they no longer render to stdout — the data model is
    unchanged, only the console rendering was pruned.
    """
    if result.gpu_execution is not None:
        gpu = result.gpu_execution
        console.print("\n[bold]GPU execution time (ms; inference body)[/bold]")
        console.print(
            f"Mean {gpu['mean_ms']:.6f} | P50 {gpu['median_ms']:.6f} | "
            f"P95 {gpu['p95_ms']:.6f} | Valid Runs {gpu['valid_runs']}/{gpu['expected_runs']}"
        )
        console.print(f"ETW lost: {gpu['events_lost']} | Recorded excluded: {gpu['recorded_runs']}")
    # Latency table
    console.print()
    console.print("[bold]Latency (ms)[/bold]")

    table = Table(show_header=True, header_style="bold cyan")
    for col in ["Avg", "P50", "P90", "P95", "P99", "Min", "Max", "Std"]:
        table.add_column(col, justify="right")

    table.add_row(
        f"{result.mean_ms:.2f}",
        f"{result.p50_ms:.2f}",
        f"{result.p90_ms:.2f}",
        f"{result.p95_ms:.2f}",
        f"{result.p99_ms:.2f}",
        f"{result.min_ms:.2f}",
        f"{result.max_ms:.2f}",
        f"{result.std_ms:.2f}",
    )

    console.print(table)

    if result.warmup_mean_ms > 0:
        console.print(
            f"  [dim]Warmup: {result.warmup_mean_ms:.2f} ms avg "
            f"(first {result.config.warmup} iterations)[/dim]"
        )

    # Throughput
    console.print()
    throughput_line = f"[bold]Throughput:[/bold] {result.samples_per_sec:.2f} samples/sec"
    if result.effective_batch_size != 1:
        throughput_line += f" [dim](batch {result.effective_batch_size})[/dim]"
    console.print(throughput_line)
    # Flag when the requested batch couldn't be honored so a static-batch model
    # doesn't look like it silently ran the requested batch.
    if result.config.batch_size != result.effective_batch_size:
        console.print(
            f"  [yellow]Note:[/yellow] requested batch {result.config.batch_size} "
            f"could not be applied (model has a static batch of "
            f"{result.effective_batch_size})."
        )

    # Hardware section (only when monitoring was active)
    if result.hw_monitor:
        console.print()
        console.print("[bold]Hardware (during benchmark)[/bold]")
        cpu = result.hw_monitor.get("cpu", {})
        ram = result.hw_monitor.get("ram", {})
        ram_text = f"{ram['used_mb']:.0f}" if ram.get("used_mb") is not None else "unavailable"
        # ``hw_monitor["gpu"]`` is aggregate GPU telemetry. Selected-adapter
        # telemetry lives under the stable ``"adapter"`` key, with a fallback
        # to the legacy dynamic device-kind block for compatibility.
        # device_kind is None when CPU/RAM-only — drop the adapter line entirely
        # rather than printing zeroed adapter metrics.
        device_kind = result.hw_monitor.get("device_kind")
        if device_kind in ACCELERATOR_DEVICE_TYPES:
            adapter = result.hw_monitor.get("adapter") or result.hw_monitor.get(device_kind, {})
            console.print(
                f"  {device_kind.upper()}: {adapter.get('mean_pct', 0):.1f}% avg, "
                f"{adapter.get('peak_pct', 0):.1f}% peak  |  "
                f"CPU: {cpu.get('mean_pct', 0):.1f}% avg  |  "
                f"RAM: {ram_text} MiB"
            )
        else:
            console.print(f"  CPU: {cpu.get('mean_pct', 0):.1f}% avg  |  RAM: {ram_text} MiB")

    # Memory section (only when --memory is enabled)
    if result.load_memory and result.load_memory.get("status") == "measured":
        console.print()
        console.print("[bold]Model loading memory (observed):[/bold]")
        for family, label in (
            ("rss", "RAM (RSS)"),
            ("vram_local", "GPU local"),
            ("vram_shared", "GPU shared"),
        ):
            observation = result.load_memory[family]
            peak, ready = observation["peak_extra_mb"], observation["ready_extra_mb"]
            peak_text = "N/A" if peak is None else f"{peak:.1f}"
            ready_text = "N/A" if ready is None else f"{ready:+.1f}"
            console.print(
                f"  {label}: peak extra {peak_text} MiB | ready net change {ready_text} MiB"
            )
        console.print(
            "  Includes this path's required load/compile work; excludes inputs/inference."
        )
    if result.memory_profile:
        mem = result.memory_profile
        console.print()
        console.print("[bold]Memory:[/bold]")

        def memory_value(key: str, *, signed: bool = False) -> str:
            value = mem.get(key)
            return "N/A" if value is None else format(value, "+.1f" if signed else ".1f")

        console.print(
            f"  RAM (RSS): {memory_value('rss_after_inference_mb')} MiB | "
            f"load/build net change: {memory_value('rss_model_load_delta_mb', signed=True)} MiB | "
            f"inference net change: {memory_value('rss_inference_delta_mb', signed=True)} MiB | "
            f"total net change: {memory_value('rss_total_delta_mb', signed=True)} MiB"
        )
        console.print(
            f"  GPU memory L/S: {memory_value('vram_local_after_inference_mb')}/"
            f"{memory_value('vram_shared_after_inference_mb')} MiB | "
            f"net change: {memory_value('vram_local_total_delta_mb', signed=True)}/"
            f"{memory_value('vram_shared_total_delta_mb', signed=True)} MiB"
        )
        if result.memory_measurement:
            console.print(f"  Memory scope: {result.memory_measurement['scope']}")
            missing = result.memory_measurement.get("missing_reasons", {})
            if any(missing.values()):
                console.print("  N/A memory counters: see memory_measurement.missing_reasons")

    console.print()


def write_json_report(result: BenchmarkResult, output_path: Path) -> None:
    """Write benchmark results to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)


def _composite_report_dict(
    results: dict[str, BenchmarkResult],
    *,
    model_id: str,
    task: str | None,
) -> dict[str, Any]:
    """Build the combined JSON report for a composite model's sub-models."""
    return {
        "model_id": model_id,
        "task": task,
        "component_count": len(results),
        "components": {name: result.to_dict() for name, result in results.items()},
    }


def report_composite_results(
    results: dict[str, BenchmarkResult],
    *,
    console: Console,
    json_mode: bool,
    output_path: Path,
    model_id: str,
    task: str | None,
) -> None:
    """Display and persist per-sub-model results for a composite model.

    Composite models (e.g. CLIP/SigLIP dual-encoders) have no single ORT
    session; each sub-model is benchmarked individually (like ``--module``)
    and reported as its own summary row rather than timing the aggregate
    ``forward()`` pass. The combined JSON nests each sub-model's full
    ``BenchmarkResult.to_dict()`` under ``components``.
    """
    combined = _composite_report_dict(results, model_id=model_id, task=task)

    if json_mode:
        click.echo(json.dumps(combined, indent=2))
    else:
        table = Table(title="Per-sub-model perf", show_header=True)
        table.add_column("Sub-model", style="cyan")
        table.add_column("Task")
        table.add_column("Device")
        table.add_column("Mean (ms)", justify="right")
        table.add_column("P90 (ms)", justify="right")
        table.add_column("Min (ms)", justify="right")
        table.add_column("Max (ms)", justify="right")
        for name, result in results.items():
            device_str = _device_string(
                result.config.device, result.actual_device, result.actual_ep
            )
            table.add_row(
                name,
                result.actual_task,
                device_str,
                f"{result.mean_ms:.2f}",
                f"{result.p90_ms:.2f}",
                f"{result.min_ms:.2f}",
                f"{result.max_ms:.2f}",
            )
        console.print()
        console.print(table)
        console.print()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)


def generate_output_path(
    model_id: str, *, module_class: str | None = None, submodel: str | None = None
) -> Path:
    r"""Generate default output path under the user's cache directory.

    Returns ``~/.cache/winml/perf/<slug>[/<module_class>][/<submodel>]/<timestamp>.json``
    so repeated runs accumulate under a stable per-model directory without
    polluting CWD (see #551). The timestamp is generated at call time using
    local time, format ``YYYYMMDD-HHMMSS``.

    For ONNX, MLIR, and GGUF inputs, the file stem is used as the slug
    (e.g., ``model.onnx`` -> ``model``). An existing folder (a checkpoint or a
    build output) is named by its resolved name, never its full path (e.g.,
    ``.`` -> the current folder's name). For HF model IDs, ``/`` and ``\``
    are replaced with ``_`` (e.g., ``microsoft/resnet-50`` ->
    ``microsoft_resnet-50``). A ``submodel`` (composite sub-component) is nested
    under its own directory so per-sub-model reports don't collide.
    """
    p = Path(model_id)
    if p.suffix.lower() in {".onnx", ".mlir", ".gguf"}:
        slug = p.stem
    elif p.is_dir():
        # A drive root has no name.
        slug = p.resolve().name or "model"
    else:
        slug = model_id.replace("/", "_").replace("\\", "_")

    out_dir = Path.home() / ".cache" / "winml" / "perf" / slug
    if module_class:
        out_dir = out_dir / module_class
    if submodel:
        out_dir = out_dir / submodel

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return out_dir / f"{timestamp}.json"


# =============================================================================
# Shared benchmark helpers
# =============================================================================


def _io_specs_from_config(
    io_config: dict, *, prefix: str
) -> list[tuple[str, str, tuple[int | str, ...]]] | None:
    """Project io_config into (name, dtype, shape) triples for the pre-bench panel.

    ``prefix`` is ``"input"`` or ``"output"``; selects the matching name/
    shape/type lists. Returns ``None`` when names are missing so the
    pre-bench helper can omit the row entirely.

    Dynamic dims (``None`` in shape) render as the string sentinel ``"?"``
    rather than collapsing to integer ``0`` (which readers misinterpret
    as a fixed batch=0).
    """
    names = io_config.get(f"{prefix}_names") or []
    if not names:
        return None
    shapes = io_config.get(f"{prefix}_shapes") or []
    types = io_config.get(f"{prefix}_types") or []
    specs: list[tuple[str, str, tuple[int | str, ...]]] = []
    for i, name in enumerate(names):
        shape = shapes[i] if i < len(shapes) else ()
        dtype = str(types[i]) if i < len(types) else ""
        shape_tuple: tuple[int | str, ...] = (
            tuple(int(d) if d is not None else "?" for d in shape) if shape else ()
        )
        specs.append((str(name), dtype, shape_tuple))
    return specs


def _print_save_to_footer(
    console: Console,
    *,
    profiling_csv: str | None,
    profiling_json: str | None = None,
) -> None:
    """Print the raw profiling artifact path after the op-trace report."""
    if profiling_csv:
        console.print(f"[dim]Profiling CSV:[/dim] {profiling_csv}")
    if profiling_json:
        console.print(f"[dim]Profiling JSON:[/dim] {profiling_json}")


@dataclass
class _BenchmarkClock:
    """Shared wall-clock start for a timed benchmark phase.

    ``_benchmark_indices`` stamps ``start`` the instant warmup ends — the same
    instant its own budget clock begins — so consumers (the debug-progress log
    and the live monitor chart) measure elapsed time against the exact budget
    the loop terminates on, rather than re-stamping a clock that lags by one
    inference.
    """

    start: float | None = None


def _benchmark_indices(
    total_iterations: int,
    warmup: int,
    duration_sec: float | None,
    clock: _BenchmarkClock | None = None,
) -> Iterator[int]:
    """Yield 0-based iteration indices for a benchmark run.

    Always yields ``warmup`` warmup indices first (these fall inside the
    PerfStats warmup window and are excluded from statistics). Then:

    * ``duration_sec is None`` -> yields indices up to ``total_iterations``.
    * ``duration_sec`` set -> keeps yielding until that many wall-clock seconds
      elapse, measured from the end of warmup, always running at least one
      benchmark iteration so stats are never empty.

    When ``clock`` is provided, its ``start`` is stamped at the benchmark-phase
    boundary so callers can report elapsed time against the same reference.
    """
    i = 0
    while i < warmup:
        yield i
        i += 1
    start = time.perf_counter()
    if clock is not None:
        clock.start = start
    if duration_sec is None:
        while i < total_iterations:
            yield i
            i += 1
        return
    while True:
        yield i
        i += 1
        if time.perf_counter() - start >= duration_sec:
            return


def _run_monitored_loop(
    session: Any,
    inputs: dict[str, Any],
    stats: PerfStats,
    hw: Any,
    *,
    total_iterations: int,
    warmup: int,
    model_id: str,
    device: str,
    duration_sec: float | None = None,
) -> None:
    """Run the benchmark iteration loop with live hardware monitoring."""
    from ._live_chart import LiveMonitorDisplay

    # In duration mode the display and the loop share one benchmark-phase clock
    # so the progress bar tracks the same budget the loop stops on.
    clock = _BenchmarkClock() if duration_sec is not None else None
    display = LiveMonitorDisplay(
        total_iterations=total_iterations,
        warmup=warmup,
        model_id=model_id,
        device=device,
        device_kind=getattr(hw, "device_kind", None),
        duration_sec=duration_sec,
        clock=clock,
    )
    with display:
        for i in _benchmark_indices(total_iterations, warmup, duration_sec, clock):
            session.run(inputs)

            latest_latency = stats.all_samples_ms[-1] if stats.all_samples_ms else 0
            display.update(
                iteration=i + 1,
                latency_ms=latest_latency,
                util_samples=hw.utilization_samples,
                memory_local_mb=hw.peak_memory_local_mb,
                memory_shared_mb=hw.peak_memory_shared_mb,
                cpu_pct=hw.mean_cpu_pct,
                ram_mb=hw.ram_used_mb,
                cpu_samples=hw.cpu_samples,
                gpu_samples=hw.gpu_samples,
                gpu_pct=hw.mean_gpu_pct,
            )


def _run_simple_loop(
    session: Any,
    inputs: dict[str, Any],
    total_iterations: int,
    *,
    warmup: int = 0,
    duration_sec: float | None = None,
) -> None:
    """Run the benchmark iteration loop with periodic debug logging.

    When ``duration_sec`` is set, the benchmark phase (after ``warmup``) runs
    until the wall-clock duration elapses instead of a fixed iteration count,
    and progress is logged as elapsed/total time (the iteration count is
    unbounded and its ``total_iterations`` denominator is meaningless).
    """
    if duration_sec is None:
        bench_total = total_iterations - warmup
        for i in _benchmark_indices(total_iterations, warmup, duration_sec):
            session.run(inputs)
            # Log benchmark-only progress (warmup indices are excluded).
            bench_done = i - warmup + 1
            if bench_done >= 1 and bench_done % max(1, bench_total // 10) == 0:
                logger.debug("Progress: %d/%d", bench_done, bench_total)
        return

    clock = _BenchmarkClock()
    next_log = 0.0
    log_step = max(duration_sec / 10.0, 0.1)
    for _ in _benchmark_indices(total_iterations, warmup, duration_sec, clock):
        session.run(inputs)
        if clock.start is None:
            continue
        elapsed = time.perf_counter() - clock.start
        if elapsed >= next_log:
            logger.debug("Progress: %.1f/%.0fs", min(elapsed, duration_sec), duration_sec)
            next_log += log_step


# =============================================================================
# CLI Command
# =============================================================================


# perf() param names for WinML-only options that a prebuilt genai bundle
# ignores. Mapped to the user-facing flag for the warning message.
# NB: ``--ep`` is intentionally absent — it is honored for ort-genai as an EP
# override (explicit --ep > concrete --device > respect config).
_GENAI_IGNORED_FLAGS: dict[str, str] = {
    "task": "--task",
    "precision": "--precision",
    "shape_config_path": "--shape-config",
    "input_specs": "--input-specs",
    "export_config": "--export-config",
    "dynamic_axes": "--dynamic-axes",
    "quant": "--quant/--no-quantize",
    "optimize": "--optimize/--no-optimize",
    "analyze": "--analyze/--no-analyze",
    "max_optim_iterations": "--max-optim-iterations",
    "rebuild": "--rebuild",
    "use_cache": "--use-cache/--no-use-cache",
    "skip_build": "--skip-build",
    "allow_unsupported_nodes": "--allow-unsupported-nodes",
    "batch_size": "--batch-size",
    "duration": "--duration",
    "op_tracing": "--op-tracing",
}

# Subsets of the above that the model-id auto-build path honors, so they are
# excluded from the ignored-flags warning when a bundle is auto-built. A prebuilt
# bundle still ignores them all.
#
# * ``--rebuild`` forces the auto-build path and is honored whenever it runs.
#   Model build cache controls are deferred for GenAI (issue #1275).
# * Artifact-shaping flags only take effect when a build actually runs; a cache
#   hit reuses a bundle keyed by the model id alone and silently drops them, so
#   they are still reported as ignored in that case.
_GENAI_BUILD_CONTROL_FLAGS: frozenset[str] = frozenset({"rebuild"})
_GENAI_BUILD_INPUT_FLAGS: frozenset[str] = frozenset({"task", "precision"})


def _warn_ignored_genai_flags(
    ctx: click.Context, console: Console, *, autobuilt: bool = False, built_fresh: bool = False
) -> None:
    """Warn about WinML-only flags the user passed that genai ignores.

    When the bundle was auto-built from a model id (``autobuilt``), the
    ``--rebuild`` is honored by the build. Model build cache controls are
    deferred for GenAI (issue #1275).
    The artifact-shaping flags (task/precision) are honored only when a fresh
    build actually ran (``built_fresh``); on a cache hit the model-id-keyed bundle
    is reused as-is, so those flags are reported as ignored. A prebuilt bundle
    ignores them all.
    """
    honored: set[str] = set()
    if autobuilt:
        honored |= _GENAI_BUILD_CONTROL_FLAGS
        if built_fresh:
            honored |= _GENAI_BUILD_INPUT_FLAGS
    ignored = [
        flag
        for param, flag in _GENAI_IGNORED_FLAGS.items()
        if cli_utils.is_cli_provided(ctx, param) and param not in honored
    ]
    if ignored:
        console.print(
            "[yellow]Warning:[/yellow] the following options are ignored with "
            f"--runtime ort-genai: {', '.join(sorted(ignored))}"
        )


def _autobuild_genai_bundle(
    ctx: click.Context,
    *,
    model: str,
    ep: EPNameOrAlias | None,
    device: str,
    console: Console,
    stack: contextlib.ExitStack,
) -> tuple[Path, bool]:
    """Build (or reuse) a genai bundle for a HuggingFace model id.

    Mirrors the winml runtime's on-the-fly build: when ``-m`` is a model id
    rather than a prebuilt bundle directory, emit a genai bundle and benchmark
    it. Cache handling matches the single-model path:

    * a plain run reuses a bundle keyed by model id and any explicit EP/device;
    * ``--rebuild`` overwrites that cached bundle in place;

    An explicit runtime target also selects the transformer build target.
    Without an override, keep the default QNN/NPU bundle and its legacy cache
    location; prebuilt bundles keep their own per-stage routing.

    The imports are function-local so ``winml perf --help`` does not pay their
    cost and so a bundle-directory run never imports the build stack.

    Returns a ``(bundle_dir, built_fresh)`` pair. ``built_fresh`` is ``True`` when
    a build actually ran and ``False`` when the managed-cache fast-path reused an
    existing bundle (in which case task/precision were not applied to it).
    """
    from ..cache import get_cache_dir, get_model_dir
    from ..session import EPDeviceTarget, ep_to_device, resolve_device, short_ep_name
    from ..utils.constants import normalize_ep_name

    p = ctx.params

    cache_dir = get_cache_dir()
    bundle_dir = get_model_dir(model, cache_dir=cache_dir) / "genai-bundle"
    build_ep, build_device = "qnn", "npu"
    if ep is not None:
        try:
            target = resolve_device(
                EPDeviceTarget(
                    ep=ep,
                    device=ep_to_device(ep) if device in ("config", "auto") else device,
                )
            )
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        build_ep, build_device = short_ep_name(target.ep), target.device
        # Do not reuse a bundle exported for a different execution provider.
        bundle_dir = bundle_dir.with_name(f"genai-bundle-{build_ep}-{build_device}")
    build_cache_dir = cache_dir
    # --rebuild overwrites the cached bundle; a plain run reuses it. Checked
    # before any model resolution so a cache hit never touches the network.
    force_rebuild = bool(p.get("rebuild"))
    if (bundle_dir / "genai_config.json").exists() and not force_rebuild:
        console.print(f"[dim]Reusing cached genai bundle:[/dim] {bundle_dir}")
        return bundle_dir, False

    from ..loader import resolve_loader_config
    from ..models.winml import build_genai_bundle, resolve_genai_bundle

    # Cache miss (or forced rebuild): resolve the model family so its
    # genai-bundle recipe can drive the build.
    try:
        loader_cfg, hf_config, *_rest = resolve_loader_config(model_id=model, task=p.get("task"))
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.UsageError(
            f"Could not resolve '{model}' for a genai bundle build ({exc}). Pass a "
            "prebuilt genai bundle *directory* produced by a winml-cli export instead."
        ) from exc

    model_type = getattr(hf_config, "model_type", None) or loader_cfg.model_type
    recipe = resolve_genai_bundle(model_type)
    if recipe is None:
        raise click.UsageError(
            f"--runtime ort-genai cannot auto-build '{model}': no genai bundle recipe "
            f"is registered for model type '{model_type or 'unknown'}'. Pass a prebuilt "
            "genai bundle *directory* (e.g. from "
            f"'winml build -m {model} -o <dir> --device npu --ep qnn')."
        )

    if not any(
        normalize_ep_name(target.ep) == normalize_ep_name(build_ep)
        and target.device == build_device
        for target in recipe.supported_targets
    ):
        supported = ", ".join(
            f"--ep {target.ep} --device {target.device}" for target in recipe.supported_targets
        )
        raise click.UsageError(
            f"The genai bundle recipe for '{model_type}' does not support "
            f"--ep {build_ep} --device {build_device} (supported: {supported}). "
            "Pass a prebuilt bundle directory to override its runtime routing."
        )

    precision = p["precision"] if cli_utils.is_cli_provided(ctx, "precision") else None
    bundle_dir.mkdir(parents=True, exist_ok=True)
    console.print(
        f"[dim]Building genai bundle for[/dim] {model} "
        f"[dim](model_type={model_type}) ->[/dim] {bundle_dir}"
    )
    build_genai_bundle(
        model,
        bundle_dir,
        recipe,
        ep=build_ep,
        device=build_device,
        precision=precision,
        force_rebuild=force_rebuild,
        cache_dir=build_cache_dir,
        emit=lambda msg: console.print(msg, markup=False),
    )
    return bundle_dir, True


def _resolve_prompt(ctx: click.Context) -> str:
    """Return the generation prompt from ``--prompt`` or ``--prompt-file``.

    Shared by the generation runtimes (``ort-genai`` and GGUF).
    """
    p = ctx.params
    prompt: str = p["prompt"]
    prompt_file: Path | None = p.get("prompt_file")
    if prompt_file is not None:
        if cli_utils.is_cli_provided(ctx, "prompt"):
            raise click.UsageError("--prompt and --prompt-file are mutually exclusive.")
        try:
            prompt = prompt_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise click.ClickException(
                f"Could not read prompt file '{prompt_file}': {exc}"
            ) from exc
    return prompt


def _run_genai_runtime(
    ctx: click.Context, *, model: str, console: Console, json_mode: bool
) -> None:
    """Validate folder input and dispatch to the ort-genai benchmark path.

    The genai imports are function-local so ``winml perf --help`` does not pay
    their import cost (see tests/cli/test_import_time.py).
    """
    import contextlib

    from ..session import short_ep_name
    from ._perf_genai import (
        GenaiPerfConfig,
        _resolve_genai_target,
        genai_output_path,
        run_genai_perf,
    )

    p = ctx.params
    # --module walks a live nn.Module graph; meaningless for a prebuilt bundle.
    if p.get("module_class"):
        raise click.UsageError("--module is not supported with --runtime ort-genai.")

    # --submodel narrows a composite into a single sub-component benchmarked as a
    # standalone session; a genai bundle is already the full composite generation
    # pipeline, so selecting one sub-component is meaningless. Reject rather than
    # silently ignore (this return runs before the winml-path --submodel handling).
    if p.get("submodel"):
        raise click.UsageError("--submodel is not supported with --runtime ort-genai.")

    # Resolve once, before auto-building, so export and inference share the EP.
    # Omitted --device respects the bundle; an explicit --ep takes precedence
    # over device-based EP selection.
    device = p["device"].lower() if cli_utils.is_cli_provided(ctx, "device") else "config"
    ep: EPNameOrAlias | None
    if cli_utils.is_cli_provided(ctx, "ep"):
        ep_part, _ep_source = p["ep"] if p["ep"] else (None, None)
        ep = cast("EPNameOrAlias | None", ep_part)
    else:
        try:
            target = _resolve_genai_target(device)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        if target is None and device != "config":
            raise click.UsageError(f"No execution provider available for device '{device}'.")
        ep = cast("EPNameOrAlias", short_ep_name(target.ep)) if target is not None else None
        if target is not None:
            device = target.device
    provider_options: dict[str, str] | None = p.get("ep_options")
    if provider_options and ep is None:
        raise click.UsageError(
            "--ep-options requires --ep or a concrete --device with --runtime ort-genai."
        )

    # Keep any bundle-lifetime resources alive across the benchmark.
    with contextlib.ExitStack() as stack:
        # Resolve the bundle. A local directory is used as-is (it must be a real
        # genai bundle); an ``.onnx`` file is rejected; anything else is treated
        # as a HuggingFace model id and a genai bundle is auto-built on demand --
        # the same way the winml runtime auto-builds an ONNX from a model id.
        bundle_dir = Path(model)
        autobuilt_from: str | None = None
        built_fresh = False
        if bundle_dir.is_dir():
            if not (bundle_dir / "genai_config.json").exists():
                raise click.UsageError(
                    f"No genai_config.json found in '{model}'. Point --model at a bundle "
                    "folder produced by a winml-cli export."
                )
        elif bundle_dir.suffix.lower() == ".onnx":
            raise click.UsageError(
                f"--runtime ort-genai requires a genai bundle *directory*, got '{model}'."
            )
        else:
            bundle_dir, built_fresh = _autobuild_genai_bundle(
                ctx, model=model, ep=ep, device=device, console=console, stack=stack
            )
            autobuilt_from = model

        _warn_ignored_genai_flags(
            ctx, console, autobuilt=autobuilt_from is not None, built_fresh=built_fresh
        )

        # A full generation is far costlier than one session.run(): default to
        # fewer iterations/warmup unless the user set them explicitly.
        iterations = p["iterations"] if cli_utils.is_cli_provided(ctx, "iterations") else 10
        warmup = p["warmup"] if cli_utils.is_cli_provided(ctx, "warmup") else 2

        if p.get("output"):
            output = p["output"]
        elif autobuilt_from is not None:
            # The auto-built bundle lives in a cache dir whose name is not a
            # meaningful slug, so derive the report path from the model id instead.
            output = generate_output_path(autobuilt_from)
        else:
            output = genai_output_path(bundle_dir)
        cli_utils.guard_output(output, p["overwrite"])

        prompt = _resolve_prompt(ctx)

        config = GenaiPerfConfig(
            bundle_dir=bundle_dir,
            model_id=model,
            ep=ep,
            device=device,
            provider_options=provider_options,
            prompt=prompt,
            apply_template=p["apply_template"],
            max_new_tokens=p["max_new_tokens"],
            iterations=iterations,
            warmup=warmup,
            compile=not p["no_compile"],
            compile_timeout=p["compile_timeout"],
            monitor=bool(p.get("monitor")),
            memory=bool(p.get("memory")),
            output_path=output,
        )
        run_genai_perf(config, console=console, json_mode=json_mode)


# perf() param names that select a benchmark target a GGUF file cannot honor
# (an ONNX EP, ONNX-only inputs, or model-graph surgery), mapped to the flag.
# They are rejected rather than ignored so a run never silently measures
# something other than what was asked for. --backend is checked on its own:
# --backend cgc routes a GGUF file to CGC text generation before this table.
_GGUF_REJECTED_FLAGS: dict[str, str] = {
    "ep": "--ep",
    "ep_options": "--ep-options",
    "device_luid": "--device-luid",
    "input_data": "--input-data",
    "module_class": "--module",
    "submodel": "--submodel",
}

# WinML build and ONNX-only options a prebuilt GGUF file ignores, warned like a
# prebuilt genai bundle does. CGC text generation ignores the same options.
_GGUF_IGNORED_FLAGS: dict[str, str] = {
    **_GENAI_IGNORED_FLAGS,
    "no_compile": "--compile/--no-compile",
    "compile_timeout": "--compile-timeout",
    "monitor": "--monitor/--no-monitor",
    "top_k": "--top-k",
    "compare_devices": "--compare-devices",
    "config_file": "--config",
}

# Exact-workload options only the Task generation routes implement, mapped to
# the flag: GGUF on llama.cpp and --backend cgc. --evidence, the llama.cpp
# native log, is checked on its own.
_GGUF_ONLY_FLAGS: dict[str, str] = {
    "prompt_ids_file": "--prompt-ids-file",
    "context_length": "--context-length",
    "ignore_eos": "--ignore-eos/--no-ignore-eos",
}
_EVIDENCE_SCOPE = "--evidence applies only to a .gguf file on llama.cpp"

# Options CGC text generation cannot honor (an ONNX EP or ONNX-only input,
# model-graph surgery, the llama.cpp native log, or the single-inference ETW
# measurement), mapped to the flag. They are rejected, never ignored.
_CGC_GENERATION_REJECTED_FLAGS: dict[str, str] = {
    "ep": "--ep",
    "ep_options": "--ep-options",
    "input_data": "--input-data",
    "module_class": "--module",
    "submodel": "--submodel",
    "evidence": "--evidence",
    "etw_tracing": "--etw-tracing",
    "allow_cpu_fallback": "--allow-cpu-fallback",
}

# Options only CGC text generation implements, mapped to the flag.
_CGC_ONLY_FLAGS: dict[str, str] = {"program_cache": "--program-cache"}


def _reject_gguf_only_options(ctx: click.Context, *, runtime_hint: str = "") -> None:
    """Reject GGUF-only options for other inputs rather than silently ignoring them.

    ``runtime_hint`` (see :func:`_explicit_runtime_cgc_hint`) follows the text
    generation options it explains; ``--evidence`` never applies to a checkpoint
    folder, so its sentence points to no other route.
    """
    model = ctx.params["model"]
    provided = [
        flag for param, flag in _GGUF_ONLY_FLAGS.items() if cli_utils.is_cli_provided(ctx, param)
    ]
    problems: list[str] = []
    if provided:
        problems.append(
            "Options that only apply to GGUF models (.gguf) or to --backend cgc text generation "
            f"cannot be used with '{model}': {', '.join(provided)}.{runtime_hint}"
        )
    if cli_utils.is_cli_provided(ctx, "evidence"):
        problems.append(f"{_EVIDENCE_SCOPE}; it cannot be used with '{model}'.")
    if problems:
        raise click.UsageError(" ".join(problems))


def _reject_cgc_only_options(ctx: click.Context, *, runtime_hint: str = "") -> None:
    """Reject CGC text generation options for other routes rather than silently ignoring them.

    ``runtime_hint`` (see :func:`_explicit_runtime_cgc_hint`) is appended to the rejection.
    """
    provided = [
        flag for param, flag in _CGC_ONLY_FLAGS.items() if cli_utils.is_cli_provided(ctx, param)
    ]
    if provided:
        raise click.UsageError(
            f"{', '.join(provided)} only applies to --backend cgc text generation (a .gguf file "
            f"or a local checkpoint folder).{runtime_hint}"
        )


def _resolve_prompt_ids(ctx: click.Context) -> tuple[int, ...] | None:
    """Read ``--prompt-ids-file`` after checking it against the text-prompt options."""
    from ._task_generation_perf import read_prompt_ids_file

    p = ctx.params
    path: Path | None = p.get("prompt_ids_file")
    if path is None:
        return None
    if cli_utils.is_cli_provided(ctx, "prompt") or p.get("prompt_file") is not None:
        raise click.UsageError(
            "--prompt-ids-file cannot be combined with --prompt or --prompt-file."
        )
    if cli_utils.is_cli_provided(ctx, "apply_template") and p["apply_template"]:
        raise click.UsageError(
            "--apply-template cannot be used with --prompt-ids-file: exact token IDs are "
            "submitted without a chat template."
        )
    try:
        return read_prompt_ids_file(path)
    except ValueError as exc:
        raise click.UsageError(f"--prompt-ids-file {path}: {exc}") from exc


def _same_file(first: str | Path, second: str | Path) -> bool:
    """Whether two paths name one file: by identity when either exists, else by path."""
    first, second = Path(first), Path(second)
    if first.exists() or second.exists():
        return first.exists() and second.exists() and first.samefile(second)
    return first.resolve() == second.resolve()


def _reject_input_overwrite(
    outputs: Sequence[tuple[str, Path]], inputs: Sequence[tuple[str, Path | None]]
) -> None:
    """Refuse an output that names an input file; ``--overwrite`` never allows this."""
    for label, output in outputs:
        for flag, source in inputs:
            if source is not None and _same_file(output, source):
                raise click.UsageError(
                    f"{label} would overwrite the {flag} input '{source}'. Choose a different path."
                )


def _reject_output_inside_folder(path: Path, folder: Path, *, flag: str) -> None:
    """Refuse a path inside the ``--model`` checkpoint folder; ``--overwrite`` never allows this.

    Every file in the folder is a model input, so nothing a run writes may land
    there. A write follows links, and a Hugging Face cache snapshot holds
    symlinks into ``blobs/``, so the path is refused when it lies in the folder
    as written, once its parent folders resolve (a symlinked model file still
    counts), or once it resolves completely, and when it is an existing file
    that is the same file as one in the folder (a hard link, or the blob behind
    a symlink).
    """
    # abspath is lexical: Path.resolve() would follow the links this check looks at.
    absolute = Path(os.path.abspath(path))  # noqa: PTH100
    root = folder.resolve()
    views = (
        (absolute, Path(os.path.abspath(folder))),  # noqa: PTH100
        (absolute.parent.resolve() / absolute.name, root),
        (absolute.resolve(), root),
    )
    if any(place == base or base in place.parents for place, base in views):
        raise click.UsageError(
            f"{flag} '{path}' is inside the --model checkpoint folder '{folder}'. "
            "Choose a path outside the folder."
        )
    model_file = _same_file_in_folder(absolute, folder) if absolute.is_file() else None
    if model_file is not None:
        raise click.UsageError(
            f"{flag} '{path}' is the same file as '{model_file}' in the --model checkpoint "
            "folder. Choose a different path."
        )


def _same_file_in_folder(path: Path, folder: Path) -> Path | None:
    """The file at any depth of ``folder`` that the existing file ``path`` also names, if any."""
    identity = path.stat()
    for parent, _subfolders, names in os.walk(folder):
        for name in names:
            entry = Path(parent, name)
            try:
                if os.path.samestat(identity, entry.stat()):
                    return entry
            except OSError:  # a dangling symlink names no file
                continue
    return None


def _gguf_model_inputs(model_path: Path) -> tuple[tuple[str, Path], ...]:
    """The ``.gguf`` file and every expected split shard, labelled for ``--model``.

    A missing shard is not a usage error here: the run reports it, and an
    evidence run records it as failed.
    """
    from ._task_generation_perf import gguf_shard_paths

    return (
        ("--model", model_path),
        *(("--model", shard) for shard in gguf_shard_paths(model_path, require_exists=False)),
    )


class _GenerationRequest(NamedTuple):
    """Protocol options the Task text generation routes resolve the same way."""

    iterations: int
    warmup: int
    output: Path
    prompt: str
    apply_template: bool
    prompt_ids: tuple[int, ...] | None


def _resolve_generation_request(
    ctx: click.Context,
    *,
    model_path: Path,
    model_inputs: Sequence[tuple[str, Path]],
    check_outputs: Callable[[int, Path, Sequence[tuple[str, Path | None]]], None] | None = None,
) -> _GenerationRequest:
    """Resolve the protocol options GGUF on llama.cpp and CGC text generation share.

    A full generation is far costlier than one ``session.run()``, so iterations
    and warmup default to 10 and 2 unless set explicitly (as for ort-genai).
    ``--output`` never names a model input or the ``--prompt-ids-file``, even
    with ``--overwrite``, and an existing report needs ``--overwrite``.

    Args:
        ctx: The ``perf`` command context.
        model_path: The model the default report path is named after.
        model_inputs: Model files no output may overwrite, labelled by flag.
        check_outputs: The route's own checks, called as
            ``check_outputs(warmup, output, inputs)`` after the input
            protection and before the report path is guarded.

    Raises:
        click.UsageError: The token IDs or the prompt options are invalid, or
            ``--output`` names an input.
        click.ClickException: The report exists without ``--overwrite``, or
            the prompt file cannot be read.
    """
    p = ctx.params
    iterations = p["iterations"] if cli_utils.is_cli_provided(ctx, "iterations") else 10
    warmup = p["warmup"] if cli_utils.is_cli_provided(ctx, "warmup") else 2
    output: Path = p.get("output") or generate_output_path(str(model_path))
    prompt_ids = _resolve_prompt_ids(ctx)
    # Protect every input before evidence or report writers open files.
    inputs = (*model_inputs, ("--prompt-ids-file", p.get("prompt_ids_file")))
    _reject_input_overwrite((("--output", output),), inputs)
    if check_outputs is not None:
        check_outputs(warmup, output, inputs)
    cli_utils.guard_output(output, p["overwrite"])
    return _GenerationRequest(
        iterations=iterations,
        warmup=warmup,
        output=output,
        # Exact token IDs bypass the text prompt and its chat template.
        prompt=_resolve_prompt(ctx) if prompt_ids is None else p["prompt"],
        apply_template=p["apply_template"] and prompt_ids is None,
        prompt_ids=prompt_ids,
    )


def _check_gguf_evidence(
    ctx: click.Context,
    *,
    warmup: int,
    output: str | Path,
    inputs: Sequence[tuple[str, Path | None]],
) -> None:
    """Check ``--evidence`` against the in-process options, the inputs and the report path."""
    p = ctx.params
    evidence: Path | None = p.get("evidence")
    if evidence is None:
        return
    # Only evidence runs load the evidence module.
    from ._gguf_evidence import temporary_path

    if cli_utils.is_cli_provided(ctx, "memory") and p["memory"]:
        raise click.UsageError(
            "--memory cannot be used with --evidence: an evidence run performs no "
            "in-process resource sampling."
        )
    if warmup < 1:
        raise click.UsageError(
            "--evidence needs at least one warmup request: the native log capture runs "
            "through the first warmup request."
        )
    written = (
        ("--evidence", evidence),
        ("--evidence temporary file", temporary_path(evidence)),
    )
    _reject_input_overwrite(written, inputs)
    if any(_same_file(output, path) for _, path in written):
        raise click.UsageError("--evidence and --output must name different files.")
    cli_utils.guard_output(evidence, p["overwrite"], label="Evidence")


def _run_gguf_runtime(
    ctx: click.Context,
    *,
    model: str,
    runtime: RuntimeName,
    console: Console,
    json_mode: bool,
) -> None:
    """Validate a ``.gguf`` input and dispatch to the experimental llama.cpp benchmark.

    GGUF files use Windows ML Tasks over the Runtime llama.cpp backend, which
    ships only in optional preview packages. The GGUF imports are
    function-local so ``winml perf --help`` and the other runtimes never load
    them.
    """
    from ._perf_gguf import GGUFPerfConfig, run_gguf_perf

    if runtime != "winml-runtime":
        raise click.UsageError(
            "GGUF models run on the Windows ML Runtime llama.cpp backend; --runtime "
            f"{runtime} cannot load '{model}'. Use --runtime winml-runtime or auto."
        )
    # Only --backend ort reaches here: --backend cgc routed to CGC text generation.
    if cli_utils.is_cli_provided(ctx, "backend"):
        raise click.UsageError(
            "--backend cannot be used with a GGUF model except --backend cgc. Omit --backend "
            "to run the file on llama.cpp, or pass --backend cgc to run it on the Windows ML "
            "CGC backend (GPU)."
        )
    _reject_cgc_only_options(ctx)
    rejected = [
        flag
        for param, flag in _GGUF_REJECTED_FLAGS.items()
        if cli_utils.is_cli_provided(ctx, param)
    ]
    if rejected:
        raise click.UsageError(
            f"{', '.join(rejected)} cannot be used with a GGUF model: llama.cpp runs the "
            "whole model as one decoder stage and selects its own CPU or GPU backend."
        )
    p = ctx.params
    requested_device = str(p["device"]).lower()
    if requested_device not in ("auto", "cpu", "gpu"):
        raise click.UsageError(
            f"--device {requested_device} is not supported for GGUF models. Use --device cpu, "
            "or --device gpu with a llama.cpp GPU backend installed."
        )
    model_path = Path(model)
    if not model_path.is_file():
        raise click.UsageError(f"GGUF file not found: {model}")

    ignored = [
        flag for param, flag in _GGUF_IGNORED_FLAGS.items() if cli_utils.is_cli_provided(ctx, param)
    ]
    if ignored:
        console.print(
            "[yellow]Warning:[/yellow] the following options are ignored for GGUF models: "
            f"{', '.join(sorted(ignored))}"
        )

    request = _resolve_generation_request(
        ctx,
        model_path=model_path,
        model_inputs=_gguf_model_inputs(model_path),
        check_outputs=lambda warmup, output, inputs: _check_gguf_evidence(
            ctx, warmup=warmup, output=output, inputs=inputs
        ),
    )
    evidence: Path | None = p.get("evidence")

    config = GGUFPerfConfig(
        model_path=model_path,
        # The CPU backend always ships with the llama.cpp payload; GPU is opt-in.
        device="cpu" if requested_device == "auto" else requested_device,
        requested_device=requested_device,
        prompt=request.prompt,
        apply_template=request.apply_template,
        max_new_tokens=p["max_new_tokens"],
        iterations=request.iterations,
        warmup=request.warmup,
        memory=bool(p.get("memory")) and evidence is None,
        output_path=request.output,
        prompt_ids=request.prompt_ids,
        context_length=p.get("context_length"),
        ignore_eos=bool(p.get("ignore_eos")),
        evidence_path=evidence,
    )
    run_gguf_perf(config, console=console, json_mode=json_mode)


def _wants_cgc_generation(runtime: str, model: str, backend: str | None) -> bool:
    """Whether ``--backend cgc`` selects CGC text generation for ``model``.

    ``runtime`` is the raw ``--runtime`` value, before ``auto`` resolves. A
    ``.gguf`` file needs ``auto`` or ``winml-runtime``; any other input needs
    ``auto``, so ``--runtime winml-runtime`` keeps exporting a checkpoint folder
    to ONNX, and ONNX and MLIR files keep their routes.
    """
    if backend != "cgc":  # --backend defaults to None, so "cgc" came from the command line
        return False
    suffix = Path(model).suffix.lower()
    if suffix == ".gguf":
        return runtime in ("auto", "winml-runtime")
    return runtime == "auto" and suffix not in (".onnx", ".mlir")  # .mlir + cgc: MLIR benchmark


def _explicit_runtime_cgc_hint(runtime: str, model: str, backend: str | None) -> str:
    """Name ``--runtime`` as what kept a checkpoint folder off CGC text generation.

    ``runtime`` is the raw ``--runtime`` value. :func:`_wants_cgc_generation`
    sends a checkpoint folder to CGC text generation only with ``--runtime
    auto``, so with an explicit runtime a rejection of ``--backend`` or of a text
    generation option would otherwise contradict a command line that already
    has ``--backend cgc``.

    Returns:
        The sentence, with a leading space, to append to such a rejection; ``""``
        when omitting ``--runtime`` would not run ``model`` as CGC text generation.
    """
    path = Path(model)
    if (
        backend != "cgc"
        or runtime == "auto"
        or not path.is_dir()
        or path.suffix.lower() in (".gguf", ".onnx", ".mlir")
    ):
        return ""
    return (
        f" With --runtime {runtime}, a checkpoint folder does not run as CGC text generation; "
        "omit --runtime to use --backend cgc text generation."
    )


def _resolve_cgc_generation_input(model: str) -> tuple[Path, Literal["gguf", "safetensors"]]:
    """Classify a CGC text generation input: a ``.gguf`` file or a local checkpoint folder.

    The folder check is deliberately minimal: ``config.json`` plus safetensors
    weights. Whether the model runs is for Windows ML to decide.

    Raises:
        click.UsageError: ``model`` is neither input, names a missing file, or
            is a Hugging Face model ID.
    """
    path = Path(model)
    if path.is_dir():
        has_weights = (path / "model.safetensors.index.json").is_file() or any(
            weights.is_file() for weights in path.glob("*.safetensors")
        )
        if not (path / "config.json").is_file() or not has_weights:
            message = (
                f"'{model}' is not a Hugging Face checkpoint folder: --backend cgc needs "
                "config.json and *.safetensors weights (or model.safetensors.index.json), plus "
                "tokenizer.json and tokenizer_config.json."
            )
            if any(path.glob("*.gguf")):
                message += " To run a .gguf file, pass the file itself with -m."
            raise click.UsageError(message)
        return path, "safetensors"
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        if not path.is_file():
            raise click.UsageError(f"GGUF file not found: {model}")
        return path, "gguf"
    if suffix == ".safetensors":
        raise click.UsageError(
            "--backend cgc takes a checkpoint folder, not a single .safetensors file. Pass the "
            f'folder that contains it: -m "{path.parent}"'
        )
    if path.is_file():
        raise click.UsageError(
            "--backend cgc takes a .gguf file or a local Hugging Face checkpoint folder; "
            f"'{model}' is neither."
        )
    model_input = classify_model_input(model)
    if model_input.kind == ModelInputKind.HF_ID:
        raise click.UsageError(
            "--backend cgc accepts only a local checkpoint folder path; Hugging Face model IDs "
            "are not supported yet. Download the checkpoint and pass its folder with -m."
        )
    raise click.UsageError(model_input.error or f"Model path does not exist: {model}")


def _reject_cgc_generation_options(ctx: click.Context, model: str) -> None:
    """Reject options CGC text generation cannot honor instead of silently ignoring them."""
    p = ctx.params
    rejected = [
        flag
        for param, flag in _CGC_GENERATION_REJECTED_FLAGS.items()
        if cli_utils.is_cli_provided(ctx, param)
    ]
    # The default PDH counters measure generation memory; DXGI needs an ETW run.
    if p["memory_backend"] == "dxgi":
        rejected.append("--memory-backend dxgi")
    if p["warmup_seconds"] > 0:
        rejected.append("--warmup-seconds")
    if rejected:
        message = f"{', '.join(rejected)} cannot be used with --backend cgc text generation."
        if "--evidence" in rejected:
            # Only a .gguf file has a llama.cpp run that records the native log.
            if Path(model).suffix.lower() == ".gguf":
                message += (
                    " --evidence records the llama.cpp native log; omit --backend cgc to use it."
                )
            else:
                message += f" {_EVIDENCE_SCOPE}."
        raise click.UsageError(message)


def _run_cgc_generation_runtime(
    ctx: click.Context, *, model: str, console: Console, json_mode: bool
) -> None:
    """Validate a ``--backend cgc`` text generation request and dispatch it to Windows ML.

    A ``.gguf`` file or a local Hugging Face checkpoint folder runs on a GPU
    through the model-backed Windows ML Task API, which ships only in preview
    Windows ML packages. The CGC imports are function-local so ``winml perf
    --help`` and the other runtimes never load them. A failed run exits
    non-zero and never falls back to llama.cpp or the ONNX export path.
    """
    _reject_cgc_generation_options(ctx, model)
    model_path, model_format = _resolve_cgc_generation_input(model)
    p = ctx.params
    requested_device = str(p["device"]).lower()
    if requested_device not in ("auto", "gpu"):
        cpu_hint = (
            " To run this .gguf file on the CPU, omit --backend cgc (llama.cpp)."
            if model_format == "gguf"
            else ""
        )
        raise click.UsageError(
            f"--device {requested_device} is not supported with --backend cgc: CGC text "
            f"generation runs only on a GPU. Use --device gpu or auto.{cpu_hint}"
        )

    ignored = [
        flag for param, flag in _GGUF_IGNORED_FLAGS.items() if cli_utils.is_cli_provided(ctx, param)
    ]
    if ignored:
        console.print(
            "[yellow]Warning:[/yellow] the following options are ignored with --backend cgc text "
            f"generation: {', '.join(sorted(ignored))}"
        )

    program_cache: Path | None = p.get("program_cache")

    def check_folder_outputs(
        _warmup: int, output: Path, _inputs: Sequence[tuple[str, Path | None]]
    ) -> None:
        # Every file of a checkpoint folder is an input.
        _reject_output_inside_folder(output, model_path, flag="--output")
        if program_cache is not None:
            _reject_output_inside_folder(program_cache, model_path, flag="--program-cache")

    is_gguf = model_format == "gguf"
    request = _resolve_generation_request(
        ctx,
        model_path=model_path,
        model_inputs=_gguf_model_inputs(model_path) if is_gguf else (),
        check_outputs=None if is_gguf else check_folder_outputs,
    )

    from ._perf_cgc import CGCPerfConfig, run_cgc_perf

    config = CGCPerfConfig(
        model_path=model_path,
        model_format=model_format,
        output_path=request.output,
        device="gpu",
        requested_device=requested_device,
        device_luid=p.get("device_luid"),
        prompt=request.prompt,
        apply_template=request.apply_template,
        max_new_tokens=p["max_new_tokens"],
        iterations=request.iterations,
        warmup=request.warmup,
        memory=bool(p.get("memory")),
        prompt_ids=request.prompt_ids,
        context_length=p.get("context_length"),
        ignore_eos=bool(p.get("ignore_eos")),
        # The report records this directory verbatim, so make it absolute.
        program_cache_dir=None if program_cache is None else program_cache.resolve(),
    )
    run_cgc_perf(config, console=console, json_mode=json_mode)


# Options --endpoint honors; every other option given on the command line is
# rejected, since the server, not winml-cli, loads and runs the model.
_ENDPOINT_PARAMS = frozenset(
    {
        "endpoint",
        "endpoint_model",
        "extra_body",
        "run_labels",
        "run_index",
        "hash_files",
        "dataset_path",
        "dataset_name",
        "dataset_revision",
        "split",
        "samples",
        "shuffle",
        "column",
        "prompt",
        "prompt_file",
        "max_new_tokens",
        "iterations",
        "warmup",
        "output",
        "overwrite",
        "output_format",
        "verbose",
        "quiet",
    }
)
# Options that select dataset prompts; all but --dataset need --dataset.
_DATASET_PARAMS = (
    "dataset_name",
    "dataset_revision",
    "split",
    "samples",
    "shuffle",
    "column",
)
_ENDPOINT_ONLY_PARAMS = (
    "endpoint_model",
    "extra_body",
    "run_labels",
    "run_index",
    "hash_files",
    "dataset_path",
    *_DATASET_PARAMS,
)


def _option_flag(ctx: click.Context, name: str) -> str:
    """The command-line spelling of the option behind parameter ``name``.

    An on/off flag shows both forms, for example ``--apply-template/--no-apply-template``.
    """
    for param in ctx.command.params:
        if param.name == name and param.opts:
            primary = max(param.opts, key=len)
            secondary = getattr(param, "secondary_opts", None)
            return f"{primary}/{max(secondary, key=len)}" if secondary else primary
    return name


def _reject_endpoint_only_options(ctx: click.Context) -> None:
    """Reject options that only apply with ``--endpoint`` rather than ignoring them."""
    provided = [
        _option_flag(ctx, name)
        for name in _ENDPOINT_ONLY_PARAMS
        if cli_utils.is_cli_provided(ctx, name)
    ]
    if provided:
        raise click.UsageError(f"{', '.join(provided)} only applies with --endpoint.")


# Request fields the benchmark sets itself; each other option names the flag for it.
_RESERVED_EXTRA_BODY = {
    "model": "--endpoint-model",
    "messages": "--prompt or --prompt-file",
    "max_tokens": "--max-new-tokens",
    # llama-server reads the token limit from n_predict first, then these aliases.
    "n_predict": "--max-new-tokens",
    "max_completion_tokens": "--max-new-tokens",
    # Several completions per request would merge into one event series.
    "n": None,
    "n_cmpl": None,
    "stream": None,
    "stream_options": None,
}


def _parse_extra_body(value: str | None) -> dict[str, Any]:
    """Parse ``--extra-body`` as a JSON object.

    Fields the benchmark depends on are rejected: turning off streaming leaves
    nothing to time, and the report would not show an overridden model, prompt
    or token limit.
    """
    if value is None:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise click.UsageError(f"--extra-body is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.UsageError("--extra-body must be a JSON object, for example '{\"top_k\": 1}'.")
    for key, flag in _RESERVED_EXTRA_BODY.items():
        if key in parsed:
            hint = f" Use {flag} instead." if flag else ""
            raise click.UsageError(
                f"--extra-body cannot set '{key}': the benchmark sets it itself.{hint}"
            )
    return parsed


def _local_dataset_folder(path: str | None) -> Path | None:
    """The resolved ``--dataset`` folder when it is a local folder, else ``None``."""
    if path is None:
        return None
    folder = Path(path).expanduser()
    return folder.resolve() if folder.is_dir() else None


def _local_dataset_file(path: str | None) -> Path | None:
    """The ``--dataset`` path when it is a local file, else ``None``."""
    if path is None:
        return None
    file = Path(path).expanduser()
    return file if file.is_file() else None


def _load_endpoint_dataset(
    ctx: click.Context, *, console: Console, json_mode: bool
) -> PromptSet | None:
    """Load the ``--dataset`` prompts, or return ``None`` without ``--dataset``."""
    p = ctx.params
    if p.get("dataset_path") is None:
        provided = [
            _option_flag(ctx, name)
            for name in _DATASET_PARAMS
            if cli_utils.is_cli_provided(ctx, name)
        ]
        if provided:
            raise click.UsageError(f"{', '.join(provided)} only applies with --dataset.")
        return None
    for name in ("prompt", "prompt_file"):
        if cli_utils.is_cli_provided(ctx, name):
            raise click.UsageError(
                f"{_option_flag(ctx, name)} cannot be combined with --dataset, which supplies "
                "the prompts."
            )
    # Imported only with --dataset: the datasets package loads torch and onnxruntime.
    try:
        from ..datasets import load_prompts
    except ImportError as exc:
        raise click.UsageError(
            f"--dataset needs the Hugging Face datasets package, which this environment "
            f"lacks ({exc}). Use the x64 winml-cli environment; the native ARM64 build "
            "does not include it."
        ) from exc
    from ..eval import DatasetConfig
    from ..utils.eval_utils import DatasetValidationError

    # perf's defaults (the only split, every row, no shuffle) replace eval's.
    fields: dict[str, Any] = {
        "split": None,
        "samples": None,
        "shuffle": False,
        **cli_utils.collect_cli_overrides(ctx, DatasetConfig),
        "columns_mapping": cli_utils.parse_column_mapping(p.get("column") or ()),
    }
    config = DatasetConfig(**fields)
    try:
        if json_mode:
            return load_prompts(config)
        with console.status("Loading the dataset"):
            return load_prompts(config)
    except DatasetValidationError as exc:
        raise click.UsageError(f"--dataset: {exc}") from exc


def _run_endpoint_runtime(ctx: click.Context, *, console: Console, json_mode: bool) -> None:
    """Validate an ``--endpoint`` request and benchmark the running server.

    The server owns the model, so model, build, device and runtime options are
    rejected. The endpoint imports are function-local so other routes never
    load them.
    """
    from ._openai_chat_client import normalize_base_url
    from ._perf_endpoint import EndpointPerfConfig, default_report_slug, run_endpoint_perf
    from ._run_provenance import hash_files, parse_key_values

    p = ctx.params
    rejected = [
        _option_flag(ctx, name)
        for name in p
        if name not in _ENDPOINT_PARAMS and cli_utils.is_cli_provided(ctx, name)
    ]
    if rejected:
        raise click.UsageError(
            f"{', '.join(rejected)} cannot be used with --endpoint: the server loads and runs "
            "the model."
        )
    try:
        base_url = normalize_base_url(p["endpoint"])
    except ValueError as exc:
        raise click.UsageError(f"--endpoint {exc}") from exc
    extra_body = _parse_extra_body(p.get("extra_body"))
    run_labels = parse_key_values(p.get("run_labels") or (), flag="--run-label")
    files = {
        label: Path(path)
        for label, path in parse_key_values(p.get("hash_files") or (), flag="--hash-file").items()
    }
    dataset_folder = _local_dataset_folder(p.get("dataset_path"))
    dataset_file = _local_dataset_file(p.get("dataset_path"))
    output: Path | None = p.get("output")
    if output is not None:
        _reject_input_overwrite(
            (("--output", output),),
            [
                ("--prompt-file", p.get("prompt_file")),
                ("--dataset", dataset_file),
                *(("--hash-file", path) for path in files.values()),
            ],
        )
        if dataset_folder is not None and (
            dataset_folder == output.resolve().parent or dataset_folder in output.resolve().parents
        ):
            raise click.UsageError(
                f"--output '{output}' is inside the --dataset folder, where it would be read "
                "as data. Choose a path outside the folder."
            )
        cli_utils.guard_output(output, p["overwrite"])
    dataset = _load_endpoint_dataset(ctx, console=console, json_mode=json_mode)
    # As for the other generation routes, a full generation is costly; with a
    # dataset an iteration is a full pass over its prompts.
    default_iterations = 10 if dataset is None else 1
    iterations = (
        p["iterations"] if cli_utils.is_cli_provided(ctx, "iterations") else default_iterations
    )
    warmup = p["warmup"] if cli_utils.is_cli_provided(ctx, "warmup") else 2
    if dataset is not None:
        prompt, prompt_source = "", "--dataset"
    else:
        prompt = _resolve_prompt(ctx)
        prompt_source = "--prompt-file" if p.get("prompt_file") is not None else "--prompt"
    config = EndpointPerfConfig(
        base_url=base_url,
        model=p.get("endpoint_model"),
        prompt=prompt,
        prompt_source=prompt_source,
        max_new_tokens=p["max_new_tokens"],
        iterations=iterations,
        warmup=warmup,
        extra_body=extra_body,
        run_labels=run_labels,
        run_index=p.get("run_index"),
        file_hashes=hash_files(files) if files else {},
        output_path=output,
        dataset=dataset,
    )
    run_endpoint_perf(
        config,
        console=console,
        json_mode=json_mode,
        resolve_output_path=lambda model_id: generate_output_path(default_report_slug(model_id)),
    )


def _resolve_composite_components_for_perf(model: str, task: str | None) -> dict[str, str] | None:
    """Detect a composite model's sub-components (name -> component task), else None.

    Mirrors the registry-driven detection in ``winml export`` / ``winml build``
    so ``--submodel`` resolves the same components (and the same seq2seq bridge
    when ``--task`` is omitted). Only the "not a resolvable HF config" case
    (``OSError``) is suppressed (fall through to "not composite"); intentional
    loud guards (empty registry, model-task incompatibility) and any unexpected
    failure are surfaced rather than masked.
    """
    from ..loader.resolution import resolve_composite_components

    try:
        return resolve_composite_components(model, task=task)
    except click.ClickException:
        raise
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    except RuntimeError:
        raise
    except OSError as e:
        logger.debug("Composite detection unavailable (config not resolvable): %s", e)
        return None
    except Exception as e:
        raise click.ClickException(f"Composite model detection failed unexpectedly: {e}") from e


def _validate_duration(
    ctx: click.Context, param: click.Parameter, value: float | None
) -> float | None:
    """Reject non-finite ``--duration`` values.

    ``click.FloatRange(min=0, min_open=True)`` lets ``nan`` and ``+inf`` slip
    through because ``nan <= 0`` and ``+inf <= 0`` are both false (``-inf`` is
    already rejected by the range, since ``-inf <= 0``). Neither survivor ever
    terminates the timed loop (``elapsed >= nan`` is always false; ``+inf`` runs
    unbounded), so require a finite number of seconds.
    """
    if value is not None and not math.isfinite(value):
        raise click.BadParameter("must be a finite number of seconds.", ctx=ctx, param=param)
    return value


@click.command("perf")
@cli_utils.model_option(
    required=False,
    optional_message=(
        "A .gguf file runs on llama.cpp through Windows ML Tasks; with --backend cgc, a .gguf "
        "file or a local Hugging Face checkpoint folder runs CGC text generation on a GPU "
        "(experimental; requires preview Windows ML packages)"
    ),
)
@click.option(
    "--runtime",
    type=click.Choice(list(RUNTIME_NAMES)),
    default="auto",
    show_default=True,
    help="'auto' selects ort-genai for folders containing genai_config.json, "
    "winml-runtime for .mlir files, Windows ML Tasks for .gguf files "
    "(llama.cpp unless --backend cgc; experimental; requires preview "
    "Windows ML packages), otherwise winml-ort. "
    "With --backend cgc, 'auto' runs a .gguf file or a local checkpoint folder as CGC "
    "text generation on a GPU. "
    "'winml-ort' benchmarks single-shot ONNX inference; "
    "'ort-genai' benchmarks an onnxruntime-genai bundle folder "
    "(LLM generation: TTFT + decode tokens/sec); 'winml-runtime' performs "
    "online conversion for ONNX/PyTorch inputs (a checkpoint folder is exported to "
    "ONNX first) or loads CGC MLIR directly.",
)
@click.option(
    "--backend",
    type=click.Choice(list(RUNTIME_BACKENDS)),
    default=None,
    help="Execution backend. With --runtime winml-runtime: the backend for ONNX inputs "
    "(default: cgc); MLIR inputs always use cgc. With --runtime auto (the default), cgc "
    "runs a .gguf file or a local Hugging Face checkpoint folder as text generation on the "
    "Windows ML CGC backend on a GPU (experimental; requires preview Windows ML packages); "
    "with --runtime winml-runtime a checkpoint folder is still exported to ONNX. Without "
    "--backend, a .gguf file runs on llama.cpp.",
)
@click.option(
    "--prompt",
    type=str,
    default="Explain the theory of relativity in simple terms.",
    show_default=True,
    help="[ort-genai, GGUF, --backend cgc] Prompt text to generate from. By default it is "
    "wrapped in the model's chat template; pass --no-apply-template to benchmark it verbatim.",
)
@click.option(
    "--prompt-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="[ort-genai, GGUF, --backend cgc] Read the prompt from a UTF-8 text file. Mutually "
    "exclusive with an explicit --prompt; avoids command-line length limits for long "
    "contexts.",
)
@click.option(
    "--apply-template/--no-apply-template",
    default=True,
    show_default=True,
    help="[ort-genai, GGUF, --backend cgc] Wrap --prompt in the model's chat template before "
    "timing. Use --no-apply-template to benchmark a prompt that is already formatted.",
)
@click.option(
    "--max-new-tokens",
    type=click.IntRange(min=1),
    default=128,
    show_default=True,
    help="[ort-genai, GGUF, --backend cgc] Number of new tokens to generate per iteration.",
)
@click.option(
    "--prompt-ids-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="[GGUF, --backend cgc] Read exact prompt token IDs from a JSON array file and submit "
    "them on every request without a chat template. Cannot be combined with --prompt, "
    "--prompt-file, or --apply-template.",
)
@click.option(
    "--context-length",
    type=click.IntRange(min=1),
    default=None,
    help="[GGUF, --backend cgc] Sequence capacity to load the model with (llama.cpp: use a "
    "multiple of 256). The run fails unless the Runtime reports exactly this capacity. "
    "Default: prompt tokens plus --max-new-tokens.",
)
@click.option(
    "--ignore-eos/--no-ignore-eos",
    default=False,
    show_default=True,
    help="[GGUF, --backend cgc] Create the Task with an empty EOS set so every request "
    "generates --max-new-tokens tokens unless it reaches the sequence capacity.",
)
@click.option(
    "--evidence",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="[GGUF] Write raw gguf-task-events-2 request evidence to this new JSON file. "
    "Needs --warmup 1 or more and turns off --memory. Not supported with --backend cgc.",
)
@click.option(
    "--program-cache",
    "program_cache",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    metavar="DIR",
    help="[--backend cgc] Directory for compiled GPU programs (Windows ML "
    "compiled_program_directory) that later runs reuse. Default: no cache, so every run "
    "measures the cold compile. winml-cli never deletes this directory.",
)
@click.option(
    "--endpoint",
    type=str,
    default=None,
    metavar="URL",
    help="Benchmark text generation on a running OpenAI-compatible server instead of loading "
    "a model, for example llama.cpp's llama-server. Pass its OpenAI base URL, such as "
    "http://127.0.0.1:8080/v1; requests stream from <URL>/chat/completions. Uses --prompt or "
    "--prompt-file, --max-new-tokens, --iterations and --warmup (experimental). The "
    "OPENAI_API_KEY environment variable, when set, is sent as a bearer token.",
)
@click.option(
    "--endpoint-model",
    type=str,
    default=None,
    help="[--endpoint] The 'model' field to send. Default: the only model the server lists "
    "at <URL>/models.",
)
@click.option(
    "--extra-body",
    type=str,
    default=None,
    metavar="JSON",
    help="[--endpoint] JSON object merged into every request body, for server-specific "
    "parameters (for example '{\"cache_prompt\": false}' for llama-server). Recorded in "
    "the report.",
)
@click.option(
    "--run-label",
    "run_labels",
    multiple=True,
    metavar="KEY=VALUE",
    help="[--endpoint] Label recorded in the report's provenance, for example "
    "server=llama.cpp or config=draft-3. Repeatable.",
)
@click.option(
    "--run-index",
    type=click.IntRange(min=0),
    default=None,
    help="[--endpoint] Position of this run in a repeated series, recorded in the report.",
)
@click.option(
    "--hash-file",
    "hash_files",
    multiple=True,
    metavar="LABEL=PATH",
    help="[--endpoint] Record the SHA-256, size and file name of a file the server uses, "
    "for example model=./model.gguf. Repeatable. Local folders are not recorded.",
)
@cli_utils.dataset_source_options(
    path_help="[--endpoint] Send the prompts of a dataset instead of --prompt: a Hugging Face "
    "dataset id, a folder saved with Dataset.save_to_disk, or a local folder or file of "
    ".jsonl, .json, .parquet or .csv rows. Each --iterations pass sends every selected row "
    "once (default 1 pass). Map columns with --column.",
    scope="[--dataset] ",
)
@cli_utils.dataset_selection_options(
    samples_default=None,
    split_default=None,
    shuffle_default=False,
    samples_help="[--dataset] Number of dataset rows to send. Default: all rows.",
    split_help="[--dataset] Dataset split. Default: the dataset's only split.",
    shuffle_help="[--dataset] Shuffle the rows with a fixed seed, recorded in the report, "
    "before taking --samples. Selects the same rows as winml eval.",
    min_samples=1,
)
@cli_utils.column_option(
    "[--dataset] Column mapping as key=value: input_column (default 'prompt'; a string, "
    "a list of turns of which the first is sent, or a list of role/content messages), "
    "id_column (default 'id'; the row index when absent), cohort_column (comma-separated "
    "columns that group prompts in the report). Repeatable.",
    metavar="KEY=VALUE",
)
@click.option(
    "--compile-timeout",
    type=int,
    default=300,
    show_default=True,
    help="[ort-genai] Max seconds to compile each EPContext stage before falling back "
    "to the original ONNX (requires --compile).",
)
@click.option(
    "--task",
    type=str,
    default=None,
    help="Explicit task (e.g., 'image-classification'). Auto-detected if not specified.",
)
@click.option(
    "--submodel",
    type=str,
    default=None,
    help=(
        "Benchmark a specific sub-model of a composite model "
        "(e.g., 'text_model', 'vision_model'). Omit to benchmark all sub-models."
    ),
)
@click.option(
    "--iterations",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help=(
        "Number of benchmark iterations. "
        "When --op-tracing is set without an explicit --iterations, "
        "defaults to 10 to reduce per-operator timing variability."
    ),
)
@click.option(
    "--warmup",
    type=click.IntRange(min=0),
    default=10,
    show_default=True,
    help="Number of warmup iterations (excluded from statistics; must be >= 0)",
)
@click.option(
    "--duration",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    callback=_validate_duration,
    help="Run the benchmark for at least this many seconds (after warmup) "
    "instead of a fixed --iterations count; it is a minimum budget, so the "
    "final inference may overrun it slightly. Ideal with --monitor, whose PDH "
    "counters need time to emit real utilization data. Not valid with "
    "--op-tracing.",
)
@cli_utils.device_option(
    required=False,
    default="auto",
    include_auto=True,
    include_config=True,
    optional_message="'config' (ort-genai only) respects the bundle's genai_config.json routing. "
    "'auto' means cpu for a .gguf file on llama.cpp and gpu with --backend cgc.",
)
@cli_utils.precision_option()
@cli_utils.device_luid_option(
    optional_message=(
        "Cannot be combined with --ep-options device_id=VALUE. "
        "Not supported with --runtime ort-genai. "
        "With --backend cgc, pins the GPU used for text generation."
    )
)
@click.option(
    "--ep",
    "ep",
    type=EpAtSourceParamType(),
    default=None,
    help="Force specific execution provider "
    "(qnn, dml, migraphx, nv_tensorrt_rtx, vitisai, openvino, cpu). "
    "Optional ``@<source-tag>`` pins the source "
    "(e.g. ``openvino@pypi``). Overrides device-to-provider mapping.",
)
@cli_utils.ep_options_option(
    optional_message="Applied to both HuggingFace model IDs and ONNX file inputs.",
)
@cli_utils.output_option(
    "Output JSON file path. Defaults to "
    "'~/.cache/winml/perf/<model_slug>[/<module_class>]/<timestamp>.json'."
)
@cli_utils.overwrite_option()
@click.option(
    "--batch-size",
    type=int,
    default=1,
    show_default=True,
    help="Batch size for input generation",
)
@click.option(
    "--input-data",
    "input_data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a .npz file of real input tensors to benchmark with instead "
    "of randomly generated inputs. Keys must match the model's input names and "
    "dtypes exactly. Not supported with --module or --runtime ort-genai.",
)
@cli_utils.shape_config_option(param_name="shape_config_path")
@cli_utils.input_specs_option()
@cli_utils.export_config_option(
    help_text="ONNX export configuration JSON for HuggingFace model builds.",
)
@cli_utils.dynamic_axes_option(
    help_text=(
        "JSON dynamic axes mapping for HuggingFace ONNX export "
        '(e.g., {"input_ids": {"0": "batch", "1": "sequence"}}).'
    )
)
@cli_utils.quant_option(optional_message="Applied during model build.")
@cli_utils.optimize_option(optional_message="Applied during model build.")
@cli_utils.analyze_option(optional_message="Applied during model build.")
@cli_utils.max_optim_iterations_option()
@cli_utils.cache_options()
@cli_utils.skip_build_option()
@cli_utils.compile_option(
    default=True,
    help_text="Compile the model during build. Default: off (skip compilation); "
    "use --compile to enable.",
)
@cli_utils.allow_unsupported_nodes_option()
@click.option(
    "--module",
    "module_class",
    default=None,
    type=str,
    help="PyTorch module class name (NOT a dotted module path) for per-module "
    "benchmarking. Every instance of the class in the model is built and "
    "benchmarked separately. Example: '--module BertAttention' (correct), "
    "not '--module encoder.layer.0.attention' (a path, will not match).",
)
@click.option(
    "--monitor/--no-monitor",
    default=False,
    show_default=True,
    help="Show live hardware utilization chart for the benchmarked device (NPU, GPU, or CPU)",
)
@click.option(
    "--memory/--no-memory",
    default=True,
    show_default=True,
    help="Measure process and device memory at each benchmark phase",
)
@click.option(
    "--op-tracing",
    "op_tracing",
    type=click.Choice(["basic", "detail"], case_sensitive=False),
    default=None,
    help="Enable operator-level profiling. Auto-selects the monitor for the "
    "chosen EP; the level must be one it supports (e.g. 'detail' rejected "
    "when the resolved EP has no detail surface). Works for HuggingFace "
    "model IDs, built model directories, and direct .onnx file inputs.",
)
@click.option(
    "--top-k",
    "top_k",
    type=int,
    default=None,
    help="Number of top operator instances to show in the op-tracing table "
    "(default: 5, per mockup spec OP_TRACING_TOP_K_DEFAULT). "
    "Requires --op-tracing.",
)
@click.option(
    "--compare-devices",
    type=str,
    default=None,
    help="Compare benchmark across devices (e.g., 'cpu,npu'). Not yet implemented.",
)
@cli_utils.format_option()
@cli_utils.build_config_option()
@cli_utils.verbosity_options()
@cli_utils.no_color_option()
@click.pass_context
@click.option(
    "--memory-backend",
    type=click.Choice(["pdh", "dxgi"]),
    default="pdh",
    help="GPU memory counter backend; dxgi queries in-process application usage.",
)
@click.option(
    "--warmup-seconds",
    type=click.FloatRange(min=0),
    default=0.0,
    callback=_validate_duration,
    help="Minimum warmup duration in seconds, in addition to --warmup count.",
)
@click.option(
    "--etw-tracing",
    type=click.Path(path_type=Path),
    default=None,
    help="Collect Runtime ETW events to a new directory and report GPU execution timing "
    "(ETW access required).",
)
@click.option(
    "--allow-cpu-fallback",
    is_flag=True,
    default=False,
    hidden=True,
    help="Allow CPU fallback for WinMLCG EP ETW capture; GPU timing excludes CPU work.",
)
def perf(
    ctx: click.Context,
    memory_backend: str,
    warmup_seconds: float,
    etw_tracing: Path | None,
    allow_cpu_fallback: bool,
    model: str | None,
    runtime: RuntimeName,
    backend: RuntimeBackend | None,
    prompt: str,
    prompt_file: Path | None,
    apply_template: bool,
    max_new_tokens: int,
    prompt_ids_file: Path | None,
    context_length: int | None,
    ignore_eos: bool,
    evidence: Path | None,
    program_cache: Path | None,
    endpoint: str | None,
    endpoint_model: str | None,
    extra_body: str | None,
    run_labels: tuple[str, ...],
    run_index: int | None,
    hash_files: tuple[str, ...],
    dataset_path: str | None,
    dataset_name: str | None,
    dataset_revision: str | None,
    split: str | None,
    samples: int | None,
    shuffle: bool,
    column: tuple[str, ...],
    compile_timeout: int,
    task: str | None,
    submodel: str | None,
    iterations: int,
    warmup: int,
    duration: float | None,
    device: str,
    device_luid: str | None,
    precision: str,
    ep: tuple[str, str | None] | None,
    ep_options: tuple[str, ...],
    output: Path | None,
    overwrite: bool,
    batch_size: int,
    input_data: Path | None,
    shape_config_path: Path | None,
    input_specs: Path | None,
    export_config: Path | None,
    dynamic_axes: Path | None,
    quant: bool,
    optimize: bool,
    analyze: bool,
    max_optim_iterations: int | None,
    use_cache: bool,
    rebuild: bool,
    skip_build: bool,
    no_compile: bool,
    allow_unsupported_nodes: bool,
    module_class: str | None,
    monitor: bool,
    memory: bool,
    op_tracing: str | None,
    top_k: int | None,
    compare_devices: str | None,
    output_format: cli_utils.OutputFormat,
    verbose: int,
    quiet: bool,
    config_file: Path | None,
) -> None:
    r"""Benchmark model inference performance.

    Measures latency and throughput using random input data generated
    from the model's I/O configuration.

    Accepts both HuggingFace model IDs and local .onnx files. Both flow
    through the same PerfBenchmark pipeline (optimize → [quantize] → [compile]
    minus export for ONNX inputs), so latency numbers are directly comparable
    between the two inputs.

    \b
    Examples:
        # Basic benchmark (HuggingFace model)
        winml perf -m microsoft/resnet-50

        # Benchmark a pre-exported ONNX file directly
        winml perf -m model.onnx --device cpu

        # With custom iterations on NPU
        winml perf -m microsoft/resnet-50 --iterations 500 --device npu

        # Text model with explicit task
        winml perf -m bert-base-uncased --task text-classification

        # Pass runtime EP provider options (repeatable)
        winml perf -m model.onnx --device npu --ep-options htp_performance_mode=burst

        # Per-module benchmarking
        winml perf -m bert-base-uncased --module BertAttention

        # Benchmark with real inputs from a .npz file
        winml perf -m model.onnx --input-data inputs.npz

        # Operator-level profiling (QNN NPU)
        winml perf -m model.onnx --op-tracing basic

        # GGUF language model on llama.cpp (experimental; preview packages)
        winml perf -m qwen2.5-0.5b-instruct-q4_k_m.gguf --device cpu

        # GGUF or a safetensors checkpoint on the Windows ML CGC backend (GPU; preview packages)
        winml perf -m qwen2.5-0.5b-instruct-q4_k_m.gguf --backend cgc
        winml perf -m ./Qwen2.5-0.5B-Instruct --backend cgc

        # A running OpenAI-compatible server, such as llama-server (experimental)
        winml perf --endpoint http://127.0.0.1:8080/v1 --max-new-tokens 256

        # The same server over the prompts of a local JSONL folder, grouped by a column
        winml perf --endpoint http://127.0.0.1:8080/v1 --dataset ./prompts \
            --column cohort_column=category
    """
    if endpoint is not None:
        verbose, quiet = cli_utils.resolve_verbosity(ctx, verbose, quiet)
        configure_logging(verbosity=verbose, quiet=quiet)
        json_mode = output_format == "json"
        console = SafeConsole(stderr=True) if json_mode else SafeConsole()
        _run_endpoint_runtime(ctx, console=console, json_mode=json_mode)
        return
    _reject_endpoint_only_options(ctx)
    if not model:
        raise click.UsageError("A model is required via -m/--model.")

    ep_provider_options = cli_utils.parse_ep_options(ep_options)
    ctx.params["ep_options"] = ep_provider_options
    if device_luid is not None and "device_id" in (ep_provider_options or {}):
        raise click.UsageError(
            "--device-luid cannot be combined with --ep-options device_id=...; "
            "use only one adapter selector."
        )

    # Merge top-level -v/-q with subcommand-level flags before any model
    # resolution that can touch Hugging Face Hub and emit warning records.
    verbose, quiet = cli_utils.resolve_verbosity(ctx, verbose, quiet)
    configure_logging(verbosity=verbose, quiet=quiet)

    # Hub-hosted ONNX (e.g. ``onnx-community/sam3-tracker-ONNX/onnx/...``)
    # is downloaded once and treated as a local .onnx path thereafter.
    # Must run BEFORE the ``Path(hf_model).suffix == ".onnx"`` check below
    # so a Hub ref is not mistaken for a missing local file.
    # ``normalize_model_arg`` returns ``str | None`` per its signature;
    # the ``or model`` keeps the narrowed ``str`` type for downstream use.
    try:
        with (
            suppress_huggingface_warning_logs(verbosity=verbose, quiet=quiet),
            suppress_third_party_progress(verbosity=verbose, quiet=quiet),
        ):
            hf_model: str = cli_utils.normalize_model_arg(model) or model
    except Exception as e:
        raise click.ClickException(f"Failed to resolve Hub-hosted ONNX path {model!r}: {e}") from e
    model = hf_model
    json_mode = output_format == "json"
    console = SafeConsole(stderr=True) if json_mode else SafeConsole()
    # --backend cgc text generation routes before --config (load_build_config imports onnx
    # and onnxruntime) and before the ONNX-only dxgi, ETW and backend checks.
    if _wants_cgc_generation(runtime, model, backend):
        _run_cgc_generation_runtime(ctx, model=model, console=console, json_mode=json_mode)
        return
    # Read from the raw --runtime value: it ends each rejection of --backend cgc or of a
    # CGC text generation option for a checkpoint folder that an explicit runtime kept.
    cgc_runtime_hint = _explicit_runtime_cgc_hint(runtime, model, backend)
    runtime = _resolve_runtime(runtime, model)
    is_gguf = Path(model).suffix.lower() == ".gguf"
    # Apply build config defaults (CLI explicit options take precedence).
    # Read raw JSON so missing keys are distinguishable from dataclass defaults.
    if config_file is not None and not is_gguf:
        build_cfg, raw_cfg = cli_utils.load_build_config(config_file)
        lc = raw_cfg.get("loader") or {}
        cc = raw_cfg.get("compile") or {}
        configured_target = (
            build_cfg.compile.ep_device
            if build_cfg.compile is not None and "ep_device" in cc
            else None
        )
        if not cli_utils.is_cli_provided(ctx, "task") and "task" in lc:
            task = lc["task"]
        if not cli_utils.is_cli_provided(ctx, "device"):
            if configured_target is not None:
                device = configured_target.device
            elif "device" in cc:
                device = cc["device"]
        if not cli_utils.is_cli_provided(ctx, "ep"):
            # Normalize to the (ep, source) tuple shape that EpAtSourceParamType
            # produces at parse time, so the downstream unpack is uniform
            # regardless of whether --ep came from the CLI or the config file.
            if configured_target is not None:
                ep = (configured_target.ep, configured_target.source)
            elif "execution_provider" in cc:
                ep = (cc["execution_provider"], None)

    if memory_backend == "dxgi":
        if not etw_tracing or not memory or device.lower() != "gpu":
            raise click.UsageError(
                "DXGI memory measurement requires GPU, memory and --etw-tracing."
            )
        warmup_seconds = max(2.0, warmup_seconds)
        warmup = max(10, warmup)
        iterations = max(200, iterations)
    if warmup_seconds > 0 and (monitor or op_tracing or module_class or runtime == "ort-genai"):
        raise click.UsageError("--warmup-seconds supports unmonitored single-model inference.")

    cgep_trace = (
        etw_tracing is not None
        and runtime == "winml-ort"
        and ep is not None
        and ep[0].lower() in ("winmlcg", "winmlcgexecutionprovider")
    )
    if allow_cpu_fallback and not cgep_trace:
        raise click.UsageError("--allow-cpu-fallback requires WinMLCG EP --etw-tracing.")
    if etw_tracing is not None and (
        (not cgep_trace and (runtime != "winml-runtime" or backend not in (None, "cgc")))
        or device.lower() != "gpu"
        or Path(model).suffix.lower() not in (".onnx", ".mlir")
        or monitor
        or op_tracing
        or module_class
        or compare_devices
    ):
        raise click.UsageError(
            "--etw-tracing requires --device gpu and either winml-runtime with CGC "
            "(ONNX/MLIR) or winml-ort with --ep winmlcg (ONNX), without "
            "monitor/op-tracing/module/compare-devices modes."
        )
    try:
        effective_backend = resolve_runtime_api_backend(runtime, model, backend)
    except ValueError as error:
        raise click.UsageError(f"{error}{cgc_runtime_hint}") from error
    if cgep_trace and Path(model).suffix.lower() != ".onnx":
        raise click.UsageError("WinMLCG EP tracing requires ONNX.")

    # AC 11 (mockup spec): --top-k requires --op-tracing. Outside the
    # op-tracing section the flag is meaningless, so reject it explicitly
    # rather than silently ignoring a user's intent.
    if top_k is not None and op_tracing is None:
        raise click.UsageError("--top-k requires --op-tracing to be set.")
    if top_k is not None and top_k < 1:
        raise click.UsageError("--top-k must be >= 1.")

    # Retain multiple trace samples for timing stability without the full
    # benchmark's trace volume. Explicit iteration counts always take precedence.
    if op_tracing and ctx.get_parameter_source("iterations") == click.core.ParameterSource.DEFAULT:
        iterations = 10

    # GGUF ignores ONNX build configuration. Route it before loading config
    # dataclasses, which import unrelated EP/ORT session dependencies.
    if is_gguf:
        _run_gguf_runtime(ctx, model=model, runtime=runtime, console=console, json_mode=json_mode)
        return
    _reject_gguf_only_options(ctx, runtime_hint=cgc_runtime_hint)
    _reject_cgc_only_options(ctx, runtime_hint=cgc_runtime_hint)

    if runtime == "winml-runtime" and ep_provider_options and not is_gguf:
        logger.warning("--ep-options are ignored with --runtime winml-runtime.")
        ep_provider_options = None

    # =========================================================================
    # GENAI RUNTIME: benchmark an onnxruntime-genai bundle folder
    # =========================================================================
    if runtime == "ort-genai":
        if device_luid is not None:
            raise click.UsageError("--device-luid is not supported with --runtime ort-genai.")
        if input_data is not None:
            raise click.UsageError(
                "--input-data is not supported with --runtime ort-genai; "
                "genai benchmarking is driven by --prompt."
            )
        _run_genai_runtime(ctx, model=model, console=console, json_mode=json_mode)
        return

    # --duration replaces the fixed iteration count with a wall-clock budget.
    # Op-tracing runs its own fixed, small iteration count, so the two are
    # mutually exclusive. This is a WinML-path constraint only: for ort-genai
    # both flags are ignored (see _GENAI_IGNORED_FLAGS), so the check lives
    # after the genai early return to keep those options consistently non-fatal.
    if duration is not None and op_tracing:
        raise click.UsageError(
            "--duration is not valid with --op-tracing "
            "(op-tracing runs a fixed, small iteration count)."
        )

    # ``--device config`` is a ort-genai-only sentinel (respect the bundle's
    # genai_config.json routing).  It is meaningless for the single-shot WinML
    # path, so reject it explicitly rather than letting resolve_device raise a
    # generic "unknown device" error.
    if device.lower() == "config":
        raise click.UsageError(
            "--device config is only valid with --runtime ort-genai "
            "(it means 'respect the bundle's genai_config.json routing')."
        )

    # Classify the -m value once so module mode and the single-model path share
    # one source of truth. Rejects an invalid id up front; a path-shaped .onnx
    # that doesn't exist is caught below with a friendly "not found" message
    # (the pure classifier stays existence-agnostic).
    mlir_path = Path(hf_model)
    is_mlir = mlir_path.suffix.lower() == ".mlir"
    if is_mlir:
        if runtime != "winml-runtime":
            raise click.UsageError("MLIR inputs require --runtime winml-runtime.")
        if not mlir_path.is_file():
            raise click.UsageError(f"MLIR file not found: {hf_model}")
        if ep is not None:
            logger.warning("--ep is ignored for MLIR inputs.")
            ep = None
        is_onnx = False
    else:
        model_input = classify_model_input(hf_model)
        if model_input.kind is ModelInputKind.INVALID:
            raise click.UsageError(model_input.error or f"Invalid model input: {hf_model}")
        is_onnx = model_input.kind is ModelInputKind.ONNX_FILE
    if is_onnx and model_input.local_path and not Path(model_input.local_path).exists():
        raise click.UsageError(f"ONNX file not found: {hf_model}")

    # --ep is parsed by EpAtSourceParamType at click parse time into an
    # ``(ep, source)`` tuple; the config-file merge above normalizes to the
    # same shape. Unpack once here so both the module branch and the
    # single-model path share the resolved EP name + source.
    ep_part, ep_source_part = ep if ep else (None, None)
    ep_name = cast("EPNameOrAlias | None", ep_part)

    # =========================================================================
    # --submodel: narrow a composite model to one sub-component, benchmarked as
    # a standalone single-session model. The composite is detected the same way
    # `winml export` / `winml build` / `winml inspect` do (registry-driven, via
    # the seq2seq bridge), so it works even when --task is omitted. The selected
    # component is then loaded through the normal single-model path using its own
    # component task — exactly how the composite builds that sub-model — which
    # sidesteps the config-ambiguous pipeline task (e.g. t5 translation vs
    # summarization) and avoids building the other sub-models just to discard.
    # =========================================================================
    if submodel is not None:
        if is_onnx:
            raise click.BadParameter(
                "--submodel is not supported for ONNX files; a .onnx file is "
                "already a single model.",
                param_hint="--submodel",
            )
        if module_class:
            raise click.BadParameter(
                "--submodel cannot be combined with --module.",
                param_hint="--submodel",
            )
        components = _resolve_composite_components_for_perf(hf_model, task)
        if components is None:
            raise click.BadParameter(
                f"'{submodel}' was specified, but '{hf_model}' is not a "
                f"composite model (no sub-models detected).",
                param_hint="--submodel",
            )
        if submodel not in components:
            raise click.BadParameter(
                f"Unknown sub-model '{submodel}'. Available: {', '.join(components)}",
                param_hint="--submodel",
            )
        # Load only this component, using its own task, via the single-model path.
        task = components[submodel]
        console.print(
            f"[dim]Composite sub-model:[/dim] {submodel} (task={task}) [dim]from[/dim] {hf_model}"
        )

    # =========================================================================
    # MODULE MODE: per-module build + benchmark
    # =========================================================================
    if module_class:
        # Reject --module on a pre-exported ONNX path. Submodule discovery
        # walks a live nn.Module graph (torchinfo), which an ONNX file does
        # not carry. Without this guard, the user sees a misleading
        # "not a valid JSON file" error from AutoConfig.from_pretrained
        # trying to load the .onnx as an HF config dir (issue #553).
        if is_onnx:
            raise click.UsageError(
                f"--module is not supported for ONNX files. "
                f"Submodule benchmarking requires a HuggingFace model ID "
                f"(e.g., 'microsoft/resnet-50'), not '{hf_model}'."
            )
        if input_data is not None:
            raise click.UsageError(
                "--input-data is not supported in --module mode. Each submodule "
                "has its own internal inputs, which a single .npz cannot address."
            )
        if shape_config_path:
            console.print(
                "[yellow]Warning:[/yellow] --shape-config is not supported "
                "in --module mode and will be ignored."
            )
        ignored_export_flags = [
            flag
            for flag, value in (
                ("--input-specs", input_specs),
                ("--export-config", export_config),
                ("--dynamic-axes", dynamic_axes),
            )
            if value is not None
        ]
        if ignored_export_flags:
            console.print(
                "[yellow]Warning:[/yellow] "
                f"{', '.join(ignored_export_flags)} are not supported in --module mode "
                "and will be ignored."
            )
        # _perf_modules resolves the device + derives a concrete EP internally
        # (it will fold into PerfBenchmark — see #939).
        _perf_modules(
            hf_model=hf_model,
            module_class=module_class,
            task=task,
            iterations=iterations,
            warmup=warmup,
            duration=duration,
            batch_size=batch_size,
            no_quantize=not quant,
            no_optimize=not optimize,
            no_analyze=not analyze,
            max_optim_iterations=max_optim_iterations,
            no_compile=no_compile,
            output=output,
            verbose=bool(verbose),
            console=console,
            monitor=monitor,
            device=device.lower(),
            # ``--ep`` is unpacked above into (ep_name, ep_source); forward the
            # normalized EP name and its source tag so per-module builds and
            # sessions target the requested provider (see #939).
            ep=ep_name,
            ep_source=ep_source_part,
            device_luid=device_luid,
            ep_options=ep_provider_options,
            precision=precision.lower(),
            allow_unsupported_nodes=allow_unsupported_nodes,
            rebuild=rebuild,
            use_cache=use_cache,
        )
        return

    # =========================================================================
    # SINGLE MODEL MODE: existing benchmark flow
    # =========================================================================

    # Load shape overrides from JSON if provided.
    #
    # Real input tensors define their own shapes, so --shape-config doesn't
    # apply when --input-data is set. Skip parsing/printing the overrides in
    # that case, otherwise we'd announce "Shape overrides: {…}" and then
    # immediately warn they're ignored.
    shape_config = None
    if input_data is not None:
        if shape_config_path:
            console.print(
                "[yellow]Warning:[/yellow] --shape-config is ignored when "
                "--input-data is set; shapes come from the provided tensors."
            )
    elif shape_config_path:
        try:
            with shape_config_path.open() as f:
                shape_config = json.load(f)
            if not isinstance(shape_config, dict):
                raise click.ClickException(
                    f"--shape-config must contain a JSON object, got {type(shape_config).__name__}"
                )
        except json.JSONDecodeError as e:
            raise click.ClickException(
                f"Invalid JSON in --shape-config: {shape_config_path}: {e}"
            ) from e
        console.print(f"[dim]Shape overrides: {shape_config}[/dim]")

    # --batch-size likewise doesn't apply to real input tensors; warn instead
    # of silently ignoring so the user isn't surprised by the reported batch.
    if input_data is not None and cli_utils.is_cli_provided(ctx, "batch_size"):
        console.print(
            "[yellow]Warning:[/yellow] --batch-size is ignored when "
            "--input-data is set; the batch comes from the provided tensors."
        )

    export_overrides = None
    export_flag_values = (input_specs, export_config, dynamic_axes)
    if any(value is not None for value in export_flag_values):
        if is_onnx:
            ignored = [
                flag
                for flag, value in (
                    ("--input-specs", input_specs),
                    ("--export-config", export_config),
                    ("--dynamic-axes", dynamic_axes),
                )
                if value is not None
            ]
            console.print(
                "[yellow]Warning:[/yellow] "
                f"{', '.join(ignored)} are ignored for pre-exported ONNX inputs."
            )
        else:
            export_overrides = cli_utils.load_export_overrides(
                export_config=export_config,
                input_specs=input_specs,
                dynamic_axes=dynamic_axes,
            )
            if input_specs:
                console.print(f"[dim]Input specs:[/dim] {input_specs}")
            if export_config:
                console.print(f"[dim]Export config:[/dim] {export_config}")
            if dynamic_axes:
                console.print(f"[dim]Dynamic axes:[/dim] {dynamic_axes}")

    # Resolve output path
    if output is None:
        output = generate_output_path(hf_model, submodel=submodel)
    model_path = Path(hf_model)

    # Refuse to clobber an existing report unless the user opted in.
    cli_utils.guard_output(output, overwrite)

    compile_ep_options = None
    from ..session import short_ep_name

    qnn_tracing_target = False
    if op_tracing == "detail" and is_onnx:
        if ep_name is not None and ep_name.lower() != "auto":
            qnn_tracing_target = short_ep_name(ep_name) == "qnn"
        elif device.lower() == "npu":
            from ..session import EPDeviceTarget, resolve_device

            resolved_target = resolve_device(
                EPDeviceTarget(ep="auto", device="npu", source=ep_source_part)
            )
            qnn_tracing_target = short_ep_name(resolved_target.ep) == "qnn"
        else:
            from ..session.monitor.qnn_monitor import QNNMonitor

            qnn_tracing_target = device.lower() == "auto" and QNNMonitor.is_available()

    if qnn_tracing_target:
        from ..onnx import is_compiled_onnx

        if not is_compiled_onnx(model_path):
            no_compile_source = ctx.get_parameter_source("no_compile")
            skip_build_source = ctx.get_parameter_source("skip_build")
            if no_compile and no_compile_source is not click.core.ParameterSource.DEFAULT:
                raise click.UsageError(
                    "--op-tracing detail requires a compiled EPContext model; "
                    "--no-compile prevents automatic compilation."
                )
            if skip_build and skip_build_source is not click.core.ParameterSource.DEFAULT:
                raise click.UsageError(
                    "--op-tracing detail requires a compiled EPContext model; "
                    "--skip-build prevents automatic compilation."
                )

            no_compile = False
            skip_build = False
            compile_ep_options = {
                **(ep_provider_options or {}),
                "profiling_level": "optrace",
                "profiling_file_path": str(
                    output.with_name(f"{output.stem}_compile_optrace.csv").resolve()
                ),
            }
            console.print(
                "[dim]Raw ONNX detected; compiling an EPContext model for detail op-tracing.[/dim]"
            )

    # Create config. The raw device/EP request is passed through unchanged;
    # PerfBenchmark resolves the concrete device + EP internally (failing fast
    # before the build), so the CLI does not pre-resolve here. ``ep_name`` /
    # ``ep_source_part`` were unpacked once from the --ep tuple above.
    config = BenchmarkConfig(
        model_id=hf_model,
        memory_backend=memory_backend,
        warmup_seconds=warmup_seconds,
        runtime=runtime,
        backend=effective_backend,
        task=task,
        submodel=submodel,
        device=device.lower(),
        precision=precision.lower(),
        iterations=iterations,
        warmup=warmup,
        duration=duration,
        batch_size=batch_size,
        output_path=output,
        no_quantize=not quant,
        no_optimize=not optimize,
        no_analyze=not analyze,
        max_optim_iterations=max_optim_iterations,
        rebuild=rebuild,
        use_cache=use_cache,
        skip_build=skip_build,
        no_compile=no_compile,
        allow_unsupported_nodes=allow_unsupported_nodes,
        monitor=monitor,
        memory=memory,
        # case-preserved; expand_ep_name lowercases short-name lookups
        ep=ep_name,
        ep_source=ep_source_part,
        device_luid=device_luid,
        ep_options=ep_provider_options,
        compile_ep_options=compile_ep_options,
        shape_config=shape_config,
        op_tracing=op_tracing,
        export_overrides=export_overrides,
        input_data=input_data,
    )

    # Both ONNX and HF inputs run through the same PerfBenchmark instance
    # (see #596); the op_tracing block reads the perf context off the
    # benchmark (``benchmark._perf_ctx``).
    benchmark = None
    # Composite models return a dict of per-sub-model results; single models
    # return one BenchmarkResult. Both branches assign into ``result``.
    result: BenchmarkResult | dict[str, BenchmarkResult]
    try:
        if is_onnx:
            # Pre-built ONNX input. Route through the same PerfBenchmark
            # pipeline as HF models so latency numbers are comparable;
            # PerfBenchmark._load_model dispatches ONNX to
            # WinMLAutoModel.from_onnx (honoring skip_build and shape_config).
            if not model_path.exists():
                raise FileNotFoundError(f"ONNX file not found: {model_path}")

            # Build-pipeline flags are forwarded to from_onnx but no-op when the
            # build is skipped (the default). Warn so the silent no-op is visible
            # — shared detection with eval via utils/cli.py.
            from ..onnx import is_compiled_onnx

            build_control_was_set = (
                not quant or not optimize or not analyze or max_optim_iterations is not None
            )
            compiled_onnx = (not skip_build or build_control_was_set) and is_compiled_onnx(
                model_path
            )
            build_runs = not skip_build and not compiled_onnx
            build_flags_warning = cli_utils.ignored_build_flags_warning(
                build_runs=build_runs,
                quant=quant,
                optimize=optimize,
                analyze=analyze,
                max_optim_iterations=max_optim_iterations,
                reason="pre-built ONNX inputs",
                rebuild_hint=None if compiled_onnx else "--no-skip-build",
            )
            if build_flags_warning:
                console.print(f"[yellow]Warning:[/yellow] {build_flags_warning}")
            cache_flags_warning = cli_utils.ignored_cache_flags_warning(
                build_runs=build_runs,
                use_cache=use_cache,
                rebuild=rebuild,
                use_cache_was_set=cli_utils.is_cli_provided(ctx, "use_cache"),
                rebuild_was_set=cli_utils.is_cli_provided(ctx, "rebuild"),
                reason="pre-built ONNX inputs",
            )
            if cache_flags_warning:
                console.print(f"[yellow]Warning:[/yellow] {cache_flags_warning}")
            console.print(f"[dim]Benchmarking ONNX:[/dim] {model_path}")
        else:
            if precision != "auto":
                console.print(f"[dim]Precision: {precision} (applied during model build)[/dim]")
            console.print(f"[dim]Loading model:[/dim] {hf_model}")

        benchmark = PerfBenchmark(config)
        with (
            suppress_huggingface_warning_logs(verbosity=verbose, quiet=quiet),
            suppress_third_party_progress(verbosity=verbose, quiet=quiet),
        ):
            if etw_tracing is None:
                result = benchmark.run()
            else:
                from ..session.gpu_capture import GpuCapture

                try:
                    if runtime == "winml-runtime" and sys.platform == "win32":
                        from ..session import import_runtime

                        # Loading RuntimeCore registers the ETW provider that GpuCapture enables.
                        import_runtime()
                    with GpuCapture(etw_tracing.resolve()) as capture:
                        capture.execution_path = "winmlcgep" if cgep_trace else "runtime-api"
                        capture.allow_cpu_fallback = allow_cpu_fallback
                        try:
                            result = benchmark.run()
                        finally:
                            benchmark.close()
                    if isinstance(result, dict):
                        raise click.UsageError("--etw-tracing does not support composite models.")
                    result.gpu_execution = capture.finish()
                    if memory_backend == "dxgi":
                        gpu_ms = sum(result.gpu_execution["samples_ms"])
                        if gpu_ms < 2000:
                            raise click.ClickException(
                                "Below 2 GPU seconds; increase --iterations."
                                " Trace retained; steady-memory result is invalid."
                            )
                        result.process_memory = result.process_memory or {}
                        steady = result.process_memory.get("phase_statistics", {}).get(
                            "steady_inference", {}
                        )
                        required = ("rss", "private_commit", "vram_local", "vram_shared")
                        if any(key not in steady for key in required) or result.process_memory.get(
                            "phase_query_errors", {}
                        ).get("steady_inference", 0):
                            raise click.ClickException("Incomplete steady memory samples.")
                        result.process_memory["steady_validation"] = {
                            **benchmark._steady_measurement,
                            "gpu_time_ms": gpu_ms,
                            "status": "valid",
                            "performance_acceptance": False,
                            "resource_lifetime_tracking": "unavailable",
                        }
                        result.process_memory["steady_bytes"] = {
                            name: steady[key]["median_mib"] * 1048576
                            for name, key in (
                                ("working_set", "rss"),
                                ("private_commit", "private_commit"),
                                ("local_usage", "vram_local"),
                                ("nonlocal_usage", "vram_shared"),
                            )
                        }
                except (OSError, RuntimeError) as exc:
                    raise click.ClickException(str(exc)) from exc

        # Composite models (e.g. CLIP/SigLIP dual-encoders) have no single ORT
        # session; each sub-model is benchmarked individually and reported as
        # its own row (like --module), not as one aggregate forward() timing.
        if isinstance(result, dict):
            if op_tracing:
                console.print(
                    "[yellow]Warning:[/yellow] --op-tracing is not supported for "
                    "composite models and will be skipped."
                )
            report_composite_results(
                result,
                console=console,
                json_mode=json_mode,
                output_path=output,
                model_id=hf_model,
                task=task,
            )
            console.print(f"[green]Results saved to:[/green] {output}")
            return

        # Display non-op-tracing text results immediately. Op-tracing reports
        # are deferred until after status validation so exit-4 paths cannot
        # emit success-shaped console or JSON output.
        if not json_mode and not op_tracing:
            display_console_report(result, console)

        # =================================================================
        # Op-tracing post-benchmark report
        # Op-tracing is integrated into session.perf(monitor=...) via
        # _resolve_ep_monitor; the monitor observes the actual benchmark
        # iterations rather than a separate synthetic profiling pass.
        #
        # NFR-2: when op_tracing was requested, missing/failed profiling data
        # is an ERROR (exit 4), NOT a soft warning. The only degraded-success
        # status is "basic_fallback" (yellow notice, exit 0).
        #
        # A3: the JSON report write is intentionally deferred to AFTER this
        # status check so that a failed op-trace (exit 4) does NOT leave a
        # misleading JSON artifact on disk for CI consumers.
        # =================================================================
        if op_tracing:
            from ..session.monitor.report import display_op_trace_report

            # Both ONNX and HF inputs run through the same PerfBenchmark
            # instance, which exposes its perf context as ``_perf_ctx``.
            perf_ctx = getattr(benchmark, "_perf_ctx", None)
            trace_result = perf_ctx.monitor.result if perf_ctx is not None else None

            if trace_result is None:
                console.print(
                    "[red]Error:[/red] Op-tracing requested but no profiling data was "
                    "produced. Check that the EP is correctly installed and the model "
                    "compiled successfully."
                )
                sys.exit(4)
            if trace_result.status not in ("ok", "basic_fallback"):
                if trace_result.status == "no_data":
                    detail = trace_result.error or "no CSV written"
                    console.print(
                        f"[red]Error:[/red] Op-tracing produced no profiling data "
                        f"({detail}). The EP may have silently fallen back to CPU."
                    )
                    sys.exit(4)
                if trace_result.status == "parse_failed":
                    console.print(
                        f"[red]Error:[/red] Op-tracing artifact parse failed: {trace_result.error}"
                    )
                    sys.exit(4)
                console.print(
                    "[red]Error:[/red] Op-tracing did not complete successfully "
                    f"(status={trace_result.status!r})."
                )
                sys.exit(4)
            if trace_result.status == "basic_fallback":
                from ..onnx import is_compiled_onnx

                try:
                    running_model_is_epcontext = is_compiled_onnx(Path(result.running_model_path))
                except (OSError, ValueError):
                    running_model_is_epcontext = False
                if not running_model_is_epcontext:
                    console.print(
                        "[red]Error:[/red] Detail op-tracing requires a compiled "
                        "EPContext model, but the benchmark ran the original ONNX model."
                    )
                    sys.exit(4)
                detail = _detail_fallback_guidance(trace_result.fallback_reason)
                console.print(
                    f"[yellow]Notice:[/yellow] Detail mode degraded to basic CSV ({detail})."
                )

            if json_mode:
                click.echo(json.dumps(result.to_dict(), indent=2))
            else:
                display_console_report(result, console)

            # Op-trace status is valid (ok or basic_fallback) — safe to write
            # the benchmark JSON now.  Writing after the guard means a failed
            # op-trace (exit 4 above) leaves no JSON artifact on disk.
            write_json_report(result, output)
            console.print(f"[green]Results saved to:[/green] {output}")

            if top_k is not None:
                display_op_trace_report(trace_result, console, top_n=top_k)
            else:
                display_op_trace_report(trace_result, console)
            profiling_csv = trace_result.artifacts.get("csv")
            _print_save_to_footer(
                console,
                profiling_csv=profiling_csv,
                profiling_json=trace_result.artifacts.get("profile"),
            )
        else:
            if json_mode:
                click.echo(json.dumps(result.to_dict(), indent=2))
            # No op-tracing: write JSON immediately after the console report.
            write_json_report(result, output)
            console.print(f"[green]Results saved to:[/green] {output}")

    except FileNotFoundError as e:
        # User-error: bad model path. UsageError so the exit code (2) matches
        # the convention used by Click for argument problems.
        raise click.UsageError(f"Model not found: {e}") from e

    except click.ClickException:
        # Click exceptions are already intentional control flow; re-raise so
        # the catch-all below doesn't relabel them as "Benchmark failed".
        raise
    except Exception as e:
        if verbose:
            logger.exception("Benchmark failed")
        raise click.ClickException(f"Benchmark failed: {e}") from e
    finally:
        if benchmark is not None:
            benchmark.close()


# =============================================================================
# Model-info helpers (restored from main; used by tests + optional callers)
# =============================================================================


def _format_input_shape(shape: list, actual: tuple | None) -> str:
    """Render a declared input shape, marking dynamic dims as ``dynamic``.

    A dynamic dimension (declared as ``None``) is shown as ``dynamic(<n>)``
    where ``<n>`` is the concrete size the generated input data actually used
    for that axis, so the real batch/sequence sizes stay visible alongside the
    fact that the model left them free.
    """
    dims: list[str] = []
    for i, dim in enumerate(shape):
        if dim is None:
            if actual is not None and i < len(actual):
                dims.append(f"dynamic({actual[i]})")
            else:
                dims.append("dynamic")
        else:
            dims.append(str(dim))
    return f"[{', '.join(dims)}]"


def _print_model_info(
    io_config: dict,
    *,
    task: str | None = None,
    req_device: str = "auto",
    act_device: str = "auto",
    ep_name: EPName | None = None,
    actual_shapes: dict[str, tuple] | None = None,
) -> None:
    """Print model I/O metadata before the benchmark starts."""
    console = SafeConsole(stderr=True)
    console.print()
    device_line = _device_string(req_device, act_device, ep_name)
    console.print(f"[dim]Device:[/dim]      {device_line}")
    if task:
        console.print(f"[dim]Task:[/dim]        {task}")

    precision = io_config.get("precision")
    if precision:
        console.print(f"[dim]Model precision:[/dim]   {precision}")

    names = io_config.get("input_names", [])
    shapes = io_config.get("input_shapes", [])
    types = io_config.get("input_types", [])
    if names:
        label = "[dim]Inputs:[/dim]      "
        pad = "             "
        for i, name in enumerate(names):
            shape = shapes[i] if i < len(shapes) else []
            dtype = str(types[i]) if i < len(types) else ""
            actual = actual_shapes.get(name) if actual_shapes else None
            shape_str = _format_input_shape(shape, actual)
            line = f"{name:<20s} {escape(shape_str):<22s} {dtype}"
            console.print(f"{label if i == 0 else pad}{line}")

    out_names = io_config.get("output_names", [])
    out_shapes = io_config.get("output_shapes", [])
    if out_names:
        label = "[dim]Outputs:[/dim]     "
        pad = "             "
        for i, name in enumerate(out_names):
            shape = out_shapes[i] if i < len(out_shapes) else []
            shape_str = escape(_format_input_shape(shape, None))
            console.print(f"{label if i == 0 else pad}{name:<20s} {shape_str}")

    console.print()
