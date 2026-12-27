# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""E2E evaluation runner — unified, recipe-driven perf + accuracy.

``--release`` reads ``testsets/models_release_validation.json`` and builds one
job per selected model/task using the target EP's selected config precision.
Recipe filenames follow their quant config; a matching recipe is built unchanged.
The config label is not a measurement of the artifact's numerical precision.
Without a matching recipe the build uses ``winml config``;
this fallback does not establish equivalence to the historical configuration.
``default`` omits the precision flag without expanding NPU variants. Without
``--release``, the existing P0-P3 selection and recipe expansion below apply.

Explicit ``--ep`` / ``--device`` pairs are checked against locally discovered
runtime devices before loading models. Unavailable targets print ``[SKIP]``
and exit successfully without installing EPs. Listing, build-only, and baseline
update modes do not require the target hardware.

Batch-builds models and runs winml perf, then (when perf passes) winml eval,
writing one unified eval_result.json per (model, task, precision). Recipes drive
the build on every device (they carry the accuracy eval/dataset config), but
quantized precision variants are NPU-only. On ``--device npu`` the runner builds
every authored recipe variant under ``examples/recipes/`` (``winml build -c``),
and a recipe-less NPU model falls back to ``winml config`` expanded into ``w8a8``
+ ``w8a16`` jobs (an explicit per-model precision overrides this). CPU/GPU build
only the non-quantized recipe variants (e.g. ``fp16``), or a single ``winml
config`` fallback when a model has no applicable recipe. EPs that are evaluated
unquantized (see ``_should_skip_winml_quant``) follow the same non-quantized-only
rule even on NPU.

The runner records facts only (perf output + the winml-eval metrics/dataset).
The per-model report HTML — perf latency and the "Model Accuracy Report" delta
vs the PyTorch baseline — is rendered separately by the ModelKitArtifacts-site
scripts from these eval_result.json files. Use ``--update-baseline`` to refresh
the offline baseline cache the site grades against.

Usage:
    # Explicit release set at the target EP's chosen precision
    python scripts/e2e_eval/run_eval.py --release --ep openvino --device gpu --eval-type both

    # Perf only (default), recipe-driven across precision variants
    python scripts/e2e_eval/run_eval.py --priority P0

    # Perf, then accuracy when perf passes
    python scripts/e2e_eval/run_eval.py --eval-type both --priority P0

    # Accuracy only (winml perf skipped)
    python scripts/e2e_eval/run_eval.py --eval-type accuracy --hf-model microsoft/resnet-50

    # Single model
    python scripts/e2e_eval/run_eval.py --hf-model microsoft/resnet-50 --device cpu

    # Refresh the offline PyTorch baseline cache (no build/perf/eval)
    python scripts/e2e_eval/run_eval.py --update-baseline --eval-type accuracy --priority P0
"""

from __future__ import annotations

import _thread
import argparse
import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import platform
import queue
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path


# Ensure utils is importable when invoked directly
sys.path.insert(0, str(Path(__file__).parent))

from run_llm_eval import _ProcessTreeGuard
from utils.classifier import FailureType, matches_hf_fetch_retry
from utils.dataset_config import get_dataset_config, register_from_registry
from utils.recipes import RecipeVariant, copy_recipe_target, discover_recipe_variants
from utils.registry import (
    ModelEntry,
    filter_registry,
    load_registry,
    load_release_registry,
    make_adhoc_entry,
    op_tracing_target_key,
)
from utils.reporter import (
    accuracy_status,
    build_eval_result,
    classify_result,
    classify_results,
    load_result_json,
    write_result_json,
)
from winml_cli import cli_command


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINML_CLI = cli_command()
BASELINE_SCRIPT = Path(__file__).parent / "run_pytorch_baseline.py"
BASELINE_CACHE_PATH = Path(__file__).parent / "cache" / "baseline_cache.json"
_RELEASE_MANIFEST = Path(__file__).parent / "testsets" / "models_release_validation.json"
EVAL_DATASETS_CACHE = Path.home() / ".cache" / "winml" / "eval_datasets"
TIMEOUT_SKIP_LIST_PATH = Path(__file__).parent / "cache" / "timeout_skip_list.json"
_DEFAULT_SAMPLES = 1000
_DEFAULT_PRECISION_NPU = "w8a16"
_DEFAULT_HF_DOWNLOAD_STALL_TIMEOUT = 120
_HF_DOWNLOAD_STALL_TIMEOUT = float(_DEFAULT_HF_DOWNLOAD_STALL_TIMEOUT)
_SUBPROCESS_POLL_INTERVAL = 0.25
_HF_DOWNLOAD_MONITOR_TIMEOUT = 5.0
_HF_DOWNLOAD_PUBLICATION_GRACE = 0.1
_SUBPROCESS_HEARTBEAT_INTERVAL = 30.0
_SUBPROCESS_LOG_ROOT = Path(__file__).resolve().parents[2] / "temp" / "e2e-eval-logs"
_PRIORITY_RANK = {f"P{index}": index for index in range(4)}
_RETRY_FAILED_TYPES = (
    *(failure_type.value for failure_type in FailureType),
    "FAIL",
)

# NPU fallback precisions used when a model has no authored recipe: the harness
# expands into one winml-config job per NPU quantization scheme (w8a8 + w8a16).
# An explicit per-model precision (``ModelEntry.precision``) overrides this. This
# expansion is NPU-only; off-NPU devices never build quantized variants.
_NPU_FALLBACK_PRECISIONS: tuple[str, ...] = ("w8a8", "w8a16")

# EPs whose eval track keeps the model unquantized (the "fp" variant)
# rather than running winml's QDQ pass on top.  The EP list itself is the
# product-level policy constant ``EPS_WITH_INTERNAL_QUANT`` -- e.g. VitisAI /
# AMD Ryzen AI quantizes internally (XINT8) and aborts inside xir when handed a
# winml-produced QDQ graph.  ``winml config`` / ``winml build`` already fall
# back to the unquantized track for these EPs on their own; the harness still
# passes ``--no-quant`` explicitly (see :func:`_run_build` and
# :func:`run_model`) and additionally skips authored quantized recipe variants
# (see :func:`_build_jobs`), which carry their own ``quant`` section that
# ``--no-quant`` cannot override.


@functools.cache
def _deduce_ep_for_device(device: str) -> str | None:
    """Canonical EP a concrete device resolves to on this host, or ``None``.

    Mirrors what ``winml config`` / ``winml build`` do internally when ``--ep``
    is omitted, so harness-side policy decisions see the same EP the product
    will. ``"auto"`` is deliberately excluded: the product resolves it through
    its own device detection, and the harness never forces a precision for it,
    so the product's auto-precision policy already applies.
    """
    if not device or device.lower() == "auto":
        return None
    # Lazy import: keeps ``scripts/e2e_eval`` cheap to load (winml.modelkit
    # transitively imports onnxruntime).
    from winml.modelkit.session import default_ep_for_device

    return default_ep_for_device(device.lower())


def _effective_ep(ep: str | None, device: str | None) -> str | None:
    """Canonical EP this run will actually target: explicit ``--ep``, else deduced."""
    from winml.modelkit.utils.constants import normalize_ep_name

    if ep:
        return normalize_ep_name(ep)
    return _deduce_ep_for_device(device or "auto")


def _resolve_eval_target(ep: str | None, device: str | None) -> tuple[str, str]:
    """Resolve possibly automatic CLI axes through the runtime target policy."""
    from winml.modelkit.session import EPDeviceTarget, resolve_device

    target = resolve_device(EPDeviceTarget(ep=ep or "auto", device=device or "auto"))
    return target.ep, target.device


def _is_eval_target_available(ep: str | None, device: str | None) -> bool:
    """Check an explicit EP/device pair against the host's runtime inventory."""
    if not ep or ep.lower() == "auto" or not device or device.lower() == "auto":
        return True

    from winml.modelkit.session import (
        DeviceNotFound,
        EPDeviceTarget,
        WinMLEPNotDiscovered,
        WinMLEPRegistrationFailed,
        WinMLEPRegistry,
        expand_ep_name,
    )

    target = EPDeviceTarget(ep=ep, device=device)
    try:
        registry = WinMLEPRegistry.instance()
        if expand_ep_name(target.ep) not in registry.available_eps():
            raise WinMLEPNotDiscovered(f"No locally installed EP found for {target.ep}.")
        registry.auto_device(target)
    except (DeviceNotFound, WinMLEPNotDiscovered, WinMLEPRegistrationFailed) as exc:
        safe_print(f"[SKIP] {target.ep}/{target.device} is not available on this machine: {exc}")
        return False
    return True


def _validate_recipe_copy_target(ep: str | None, device: str | None) -> None:
    """Require a concrete destination so copied recipes are discoverable."""
    if not ep or ep.lower() == "auto" or not device or device.lower() == "auto":
        raise ValueError("--copy-recipes-from requires explicit --ep and --device")


def _should_skip_winml_quant(ep: str | None, device: str | None = None) -> bool:
    """True if the eval harness should run this EP on the unquantized model.

    ``ep`` is ``None`` whenever only ``--device`` was pinned, so the effective EP
    has to be deduced from the device before deciding. Without that,
    ``run_eval.py --device npu`` on an AMD-only host would keep expanding
    quantized jobs and forcing ``--precision w8a16`` on VitisAI -- exactly the
    QDQ graph this policy exists to avoid.
    """
    # Lazy import: keeps ``scripts/e2e_eval`` cheap to load (winml.modelkit
    # transitively imports onnxruntime) and matches the existing in-function
    # import pattern used elsewhere in this script.
    from winml.modelkit.utils.constants import EPS_WITH_INTERNAL_QUANT

    return _effective_ep(ep, device) in EPS_WITH_INTERNAL_QUANT


def _resolve_precision(device: str, explicit: str | None, ep: str | None = None) -> str | None:
    """Return the precision to pass to winml config/perf, or None to omit the flag.

    w8a16 is only applied by default on NPU.  For CPU/GPU the flag is omitted
    so winml config uses its own auto-detection.  Forcing w8a16 on GPU produces
    a QDQ-quantized model that fails at ORT session creation with QNN GPU EP
    (NHWC layout transformer inserts Conv nodes that QNN GPU's GetCapability
    does not claim).

    For EPs matched by :func:`_should_skip_winml_quant` (e.g. VitisAI) the flag
    is forced
    off regardless of ``explicit``: the harness pairs these EPs with
    ``--no-quant`` at config/build time, so a non-empty ``--precision`` would
    produce a config that says "quantize to X" while the build says "skip
    quantization" -- a contradiction.  An explicit value is dropped with a
    one-line warning so the override is visible in the log.

    Otherwise an explicit per-model precision always takes precedence.
    """
    if _should_skip_winml_quant(ep, device):
        if explicit:
            safe_print(
                f"  [precision] Ignoring explicit precision={explicit!r} for EP "
                f"{_effective_ep(ep, device)!r}: this EP is run on the unquantized "
                "variant (--no-quant)."
            )
        return None
    if explicit:
        return explicit
    return _DEFAULT_PRECISION_NPU if device == "npu" else None


# Quantization type -> bit width, used to rebuild the ``w{x}a{y}`` label from a
# generated build config's quant section.
_QUANT_TYPE_BITS = {"uint8": 8, "int8": 8, "uint16": 16, "int16": 16}


def _precision_from_build_config(config_path: Path) -> str | None:
    """Read back the precision ``winml config`` resolved into a build config.

    The harness omits ``--precision`` whenever it has no explicit value (CPU/GPU,
    ``--device auto``, or a recipe-less model with no pinned precision), and
    ``winml config`` then resolves ``auto`` against the target device -- on NPU
    that is w8a16, so the build is quantized even though the job declared no
    precision. The config's ``quant`` section is the only faithful record of that
    decision, and reporting it keeps a quantized build from being written out as
    "no precision" -- which downstream reports read as "unquantized".

    Only what the config states is returned: a config with no quant stage yields
    None (nothing was requested, so nothing is claimed), as does a quant section
    whose shape is unrecognised.
    """
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    quant = cfg.get("quant")
    if not isinstance(quant, dict):
        return None
    mode = quant.get("mode")
    if mode == "fp16":
        return "fp16"
    if mode == "rtn":
        bits = quant.get("rtn_bits")
        return f"int{bits}" if bits else None
    weight_bits = _QUANT_TYPE_BITS.get(quant.get("weight_type"))
    activation_bits = _QUANT_TYPE_BITS.get(quant.get("activation_type"))
    if weight_bits and activation_bits:
        return f"w{weight_bits}a{activation_bits}"
    return None


def _normalize_skip_attr(value: str | None) -> str | None:
    """Normalize optional skip-list attributes (ep/precision) for matching."""
    if value is None:
        return None
    normalized = value.strip().lower()
    return normalized or None


def _normalize_skip_ep(value: str | None) -> str | None:
    """Normalize EP names/aliases (e.g. ``qnn`` vs ``QNNExecutionProvider``)."""
    normalized = _normalize_skip_attr(value)
    if not normalized:
        return None
    try:
        # Lazy import keeps this script fast to import for non-run paths.
        from winml.modelkit.utils.constants import normalize_ep_name

        return normalize_ep_name(normalized).lower()
    except Exception:
        # Best-effort fallback when constants import is unavailable.
        return normalized


def _load_timeout_skip_rules() -> list[dict[str, str | None]]:
    """Load timeout skip rules; supports optional ``ep``/``precision`` filters."""
    if not TIMEOUT_SKIP_LIST_PATH.exists():
        return []
    with TIMEOUT_SKIP_LIST_PATH.open(encoding="utf-8") as f:
        entries = json.load(f)

    rules: list[dict[str, str | None]] = []
    for entry in entries:
        hf_id = entry.get("hf_id")
        if not hf_id:
            continue
        rules.append(
            {
                "hf_id": hf_id,
                "task": entry.get("task", "") or "",
                "reason": entry.get("reason", "timeout"),
                "ep": _normalize_skip_ep(entry.get("ep")),
                "precision": _normalize_skip_attr(entry.get("precision")),
            }
        )
    return rules


def _find_timeout_skip_rule(
    rules: list[dict[str, str | None]],
    hf_id: str,
    task: str,
    ep: str | None,
    precision: str | None,
) -> dict[str, str | None] | None:
    """Return the first matching timeout skip rule for a model/task run."""
    normalized_ep = _normalize_skip_ep(ep)
    normalized_precision = _normalize_skip_attr(precision)
    for rule in rules:
        if rule.get("hf_id") != hf_id:
            continue
        if (rule.get("task") or "") != task:
            continue
        expected_ep = rule.get("ep")
        if expected_ep and expected_ep != normalized_ep:
            continue
        expected_precision = rule.get("precision")
        if expected_precision and expected_precision != normalized_precision:
            continue
        return rule
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Patterns that indicate the disk is full (cross-platform).
_NO_SPACE_PATTERNS = (
    "no space left on device",  # Linux/macOS OSError
    "oserror: [errno 28]",  # Python errno string
    "there is not enough space on the disk",  # Windows
    "winerror 112",  # Windows disk-full error code
    "disk full",
)

_HF_CACHE = Path.home() / ".cache" / "huggingface"
_WINML_CACHE = Path.home() / ".cache" / "winml"
# VitisAI EP compilation cache. It lives outside the user profile -- AMD's
# default is ``C:\temp\<user>\vaip\.cache`` -- so clearing the HF/WinML caches
# alone leaves compiled NPU artifacts behind. AMD documents that these
# directories must not be reused across VitisAI EP or NPU driver versions, and a
# stale entry also lets a run load a previously compiled model instead of
# exercising the compile path under test.
_VAIP_CACHE = (
    Path("C:/temp") / os.environ["USERNAME"] / "vaip" / ".cache"
    if platform.system() == "Windows" and os.environ.get("USERNAME")
    else None
)
_TEMP_DIR = Path(os.environ.get("TEMP", os.environ.get("TMP", tempfile.gettempdir())))
_TEMP_PREFIXES = ("winmlcli_", "winmlcli_compat_")
_CACHE_CLEAN_TARGETS: tuple[str, ...] = ("winml", "huggingface", "others")
_CACHE_CLEAN_TARGET_SET = frozenset(_CACHE_CLEAN_TARGETS)


def _resolve_clean_cache_targets(raw_targets: list[str] | bool | None) -> set[str]:
    """Normalize ``--clean-cache`` values into target names.

    ``None`` and legacy ``False`` disable cleanup. ``[]`` and legacy ``True``
    preserve the original clean-all behavior.
    """
    if raw_targets is None or raw_targets is False:
        return set()
    if raw_targets is True or not raw_targets:
        return set(_CACHE_CLEAN_TARGET_SET)
    return {target.lower() for target in raw_targets}


def _is_no_space_error(proc: dict) -> bool:
    """Return True if subprocess output indicates a disk-full condition."""
    combined = (proc.get("stdout", "") + proc.get("stderr", "")).lower()
    return any(pat in combined for pat in _NO_SPACE_PATTERNS)


def _clear_disk_caches(targets: set[str] | None = None) -> None:
    """Delete selected caches and leaked temp files.

    ``targets`` accepts: ``winml``, ``huggingface``, ``others``.
    ``None`` (or an empty set) keeps legacy behavior and clears all targets.
    """
    selected = set(_CACHE_CLEAN_TARGET_SET) if not targets else set(targets)

    cache_dirs: list[Path | None] = []
    if "huggingface" in selected:
        cache_dirs.append(_HF_CACHE)
    if "winml" in selected:
        cache_dirs.append(_WINML_CACHE)
    if "others" in selected:
        cache_dirs.append(_VAIP_CACHE)

    for cache_dir in cache_dirs:
        if cache_dir is not None and cache_dir.exists():
            safe_print(f"  [cleanup] Removing cache: {cache_dir}")
            try:
                shutil.rmtree(cache_dir)
                safe_print(f"  [cleanup] Removed: {cache_dir}")
            except OSError as exc:
                safe_print(f"  [cleanup] Warning: could not remove {cache_dir}: {exc}")

    if "others" not in selected:
        return

    # Clean leaked temp directories/files (winmlcli_*, winmlcli_compat_*, tmp*.onnx*)
    if _TEMP_DIR.is_dir():
        cleaned = 0
        for entry in _TEMP_DIR.iterdir():
            name = entry.name
            should_clean = False
            if any(name.startswith(p) for p in _TEMP_PREFIXES):
                should_clean = (
                    entry.is_dir()
                    or entry.suffix in (".onnx", ".out", ".err")
                    or name.endswith(".onnx.data")
                )
            elif name.startswith("tmp") and name.endswith((".onnx", ".onnx.data")):
                # Python tempfile creates tmp* prefixed files; only clean ONNX artifacts
                should_clean = True
            if should_clean:
                safe_print(f"  [cleanup] Leaked temp: {entry}")
                try:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                    cleaned += 1
                except OSError:
                    pass  # Best-effort cleanup; ignore if file is locked or already removed
        if cleaned:
            safe_print(f"  [cleanup] Removed {cleaned} leaked temp entries from {_TEMP_DIR}")


# Stray scratch files that onnxruntime/QNN/EP libraries write into the *process
# working directory* (the repo root when the harness is launched from there),
# outside any path the harness controls via ``-o``/``--output``:
#   * ``<uuid>.onnx`` / ``<uuid>.data`` / ``<uuid>.onnx.data`` — external-data
#     serializations from shape inference / quant preprocessing.
#   * ``<uuid>.onnx_<EP>.bin`` / ``<uuid>_ctx.onnx`` — QNN/VitisAI EP context
#     dumps (can be very large, which is what fills a QNN box's disk).
#   * ``sym_shape_infer_temp.onnx`` — onnxruntime symbolic shape inference temp.
#   * ``timing_log.csv`` — engine-compile timing dump written by some EP
#     runtimes (TensorRT-RTX / MIGraphX / VitisAI) on session creation.
# Matched conservatively (UUID-prefixed names, the sym-shape prefix, or an exact
# fixed filename) so real, non-temporary files in the cwd are never touched.
_UUID_PREFIX_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_STRAY_CWD_PREFIXES = ("sym_shape_infer_temp",)
_STRAY_CWD_EXACT = frozenset({"timing_log.csv"})


def _clean_stray_cwd_artifacts(directory: Path) -> int:
    """Remove ORT/QNN/EP scratch files libraries leak into ``directory``.

    These land in the subprocess working directory (inherited from the harness,
    i.e. the repo root) and are not covered by the per-job or cache cleanups, so
    across many jobs they fill the disk even with ``--clean-cache``. Only clearly
    temporary names are removed (see ``_UUID_PREFIX_RE`` / ``_STRAY_CWD_PREFIXES``
    / ``_STRAY_CWD_EXACT``). Returns the number of files removed.
    """
    if not directory.is_dir():
        return 0
    removed = 0
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if (
            _UUID_PREFIX_RE.match(name)
            or name.startswith(_STRAY_CWD_PREFIXES)
            or name in _STRAY_CWD_EXACT
        ):
            try:
                entry.unlink()
                removed += 1
            except OSError:
                pass  # Best-effort; ignore locked/already-removed files
    if removed:
        safe_print(f"  [cleanup] Removed {removed} stray scratch file(s) from {directory}")
    return removed


def safe_print(text: str) -> None:
    """Cross-platform safe print (handles Windows Unicode issues)."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)


def _progress_prefix(index: int, total: int, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    return f"[{timestamp}] [{index}/{total}]"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _compute_onnx_size(onnx_paths: dict[str, str]) -> int | None:
    """Return combined size in bytes of all ONNX files + their external data companions.

    Parses the ONNX proto to discover all referenced external data files (not just
    the conventional `.data` suffix). Falls back to the `.data` companion heuristic
    if proto parsing is unavailable.

    Returns None if onnx_paths is empty or no files exist on disk.
    """
    if not onnx_paths:
        return None
    total = 0
    found_any = False
    for path_str in onnx_paths.values():
        p = Path(path_str)
        if not p.exists():
            continue
        total += p.stat().st_size
        found_any = True
        # Try to enumerate all external data files from the proto
        try:
            from winml.modelkit.onnx.external_data import get_external_data_files

            ext_files = get_external_data_files(p)
            for ext_name in ext_files:
                ext_path = p.parent / ext_name
                if ext_path.exists():
                    total += ext_path.stat().st_size
        except Exception:
            # Fallback: check conventional .data companion
            data_p = p.with_suffix(p.suffix + ".data")
            if data_p.exists():
                total += data_p.stat().st_size
    return total if found_any else None


# Lines that carry no diagnostic value in eval_result.json.
# Matching is case-insensitive, anchored at line start.
_NOISE_PATTERNS = (
    "benchmarking onnx",
    "device:",
    "task:",
    "latency (ms)",
    "throughput:",
    "results saved to",
    "inputs:",
    "outputs:",
    "samples/sec",
)
_NOISE_RE = re.compile("|".join(re.escape(p) for p in _NOISE_PATTERNS), re.IGNORECASE)

# Box-drawing characters used by Rich tables.
_BOX_CHARS = frozenset("─│┌┐└┘├┤┬┴┼")


def _sanitize_output(text: str) -> str:
    """Strip routine CLI chrome from subprocess output, keeping error content.

    Removes Rich benchmark tables, device/IO banners, and path lines that
    bloat eval_result.json without aiding failure diagnosis. All classifier
    patterns (see classifier.py) are error-related and survive this filter.
    """
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Drop box-drawing table rows
        if stripped[0] in _BOX_CHARS:
            continue
        if _NOISE_RE.match(stripped):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _kill_posix_descendants(proc: subprocess.Popen) -> None:
    """Stop descendants, including workers that started their own sessions."""
    import psutil

    # Discover workers before the group leader exits and they are reparented.
    # Leave the leader and reaping to the guard and the subprocess owner.
    with contextlib.suppress(psutil.Error):
        parent = psutil.Process(proc.pid)
        if proc.returncode is not None:
            return
        for child in reversed(parent.children(recursive=True)):
            with contextlib.suppress(psutil.Error):
                child.kill()


def _kill_process_tree(pid: int) -> None:
    """Kill a process and all its children.

    On Windows, taskkill /T may miss grandchildren spawned without job objects.
    We use psutil if available for reliable tree kill, falling back to taskkill.
    """
    try:
        import psutil
    except ImportError:
        psutil = None

    if psutil is not None:
        try:
            parent = psutil.Process(pid)
        except psutil.NoSuchProcess, psutil.AccessDenied:
            return
        try:
            children = parent.children(recursive=True)
        except psutil.Error:
            # The process tree may change between Process() and children().
            # Fall through to the platform tree-kill as a best effort.
            pass
        else:
            for child in children:
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    child.kill()
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                parent.kill()
            # Wait briefly for processes to terminate
            with contextlib.suppress(psutil.Error):
                psutil.wait_procs([*children, parent], timeout=5)
            return

    # Fallback: taskkill on Windows, killpg on Unix
    if platform.system() == "Windows":
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(  # noqa: S603
                ["taskkill", "/F", "/T", "/PID", str(pid)],  # noqa: S607
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
    else:
        import signal

        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass  # Process already exited; nothing to kill


def _expand_cache_path(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.fspath(path))).expanduser()


def _hf_cache_roots(env: dict[str, str]) -> tuple[Path, Path, Path]:
    """Resolve cache roots using Hugging Face's environment precedence."""
    if "HF_HOME" in env:
        hf_home = _expand_cache_path(env["HF_HOME"])
    else:
        xdg_cache = _expand_cache_path(env.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        hf_home = xdg_cache / "huggingface"

    hub_cache_value = env.get("HF_HUB_CACHE")
    if hub_cache_value is None:
        hub_cache_value = env.get("HUGGINGFACE_HUB_CACHE")
    hub_cache = _expand_cache_path(hub_cache_value or hf_home / "hub")
    datasets_cache = _expand_cache_path(env.get("HF_DATASETS_CACHE") or hf_home / "datasets")
    xet_cache = _expand_cache_path(env.get("HF_XET_CACHE") or hf_home / "xet")
    return hub_cache, datasets_cache, xet_cache


def _snapshot_hf_downloads(env: dict[str, str]) -> dict[Path, tuple[int, int]]:
    """Return observable Hugging Face partial downloads as size/mtime pairs."""
    hub_cache, datasets_cache, xet_cache = _hf_cache_roots(env)
    searches = (
        (hub_cache, ("*/blobs/*.incomplete", "*.incomplete")),
        (datasets_cache, ("downloads/*.incomplete",)),
        (xet_cache, ("**/*.incomplete",)),
    )
    snapshot: dict[Path, tuple[int, int]] = {}
    for root, patterns in searches:
        if not root.is_dir():
            continue
        for pattern in patterns:
            try:
                candidates = root.glob(pattern)
                for path in candidates:
                    try:
                        stat = path.stat()
                    except OSError:
                        continue
                    snapshot[path] = (stat.st_size, stat.st_mtime_ns)
            except OSError:
                continue
    return snapshot


def _normalized_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def _process_tree_open_paths(pid: int) -> set[str]:
    """Return normalized paths opened by a process and its descendants."""
    try:
        import psutil
    except ImportError:
        return set()

    try:
        root = psutil.Process(pid)
    except psutil.Error:
        return set()

    processes = [root]
    with contextlib.suppress(psutil.Error):
        processes.extend(root.children(recursive=True))

    paths: set[str] = set()
    for process in processes:
        try:
            open_files = process.open_files()
        except psutil.Error:
            continue
        paths.update(_normalized_path(open_file.path) for open_file in open_files)
    return paths


class _HfDownloadTracker:
    """Detect downloads owned by the monitored subprocess tree."""

    def __init__(self, env: dict[str, str], now: float) -> None:
        self._env = env
        self._previous: dict[Path, tuple[int, int]] = {}
        self._active_paths: set[Path] = set()
        self._pid: int | None = None
        self.last_progress = now
        self.snapshot_started_at = now

    def bind(self, pid: int) -> None:
        self._pid = pid

    def poll(self, now: float) -> bool:
        open_paths = _process_tree_open_paths(self._pid) if self._pid is not None else set()
        # A file may grow after its stat while other entries are enumerated.
        # Only a snapshot started past the deadline can confirm inactivity.
        self.snapshot_started_at = time.perf_counter()
        current = _snapshot_hf_downloads(self._env)
        progressed = {
            path
            for path, state in current.items()
            if self._previous.get(path) != state and _normalized_path(path) in open_paths
        }
        if progressed:
            self._active_paths.update(progressed)
            self.last_progress = max(now, time.perf_counter())
        self._active_paths.intersection_update(
            path for path in current if _normalized_path(path) in open_paths
        )
        self._previous = current
        return bool(self._active_paths)


_HF_DOWNLOAD_MONITOR_CODE = "\n".join(
    (
        "import sys",
        "from pathlib import Path",
        "sys.path.insert(0, sys.argv[1])",
        "from run_eval import _monitor_hf_downloads",
        "pid = sys.stdin.buffer.readline()",
        "if pid: _monitor_hf_downloads(int(pid), Path(sys.argv[2]), float(sys.argv[3]))",
    )
)


def _monitor_hf_downloads(
    pid: int, progress_path: Path, stall_timeout: float = _DEFAULT_HF_DOWNLOAD_STALL_TIMEOUT
) -> None:
    """Publish download observations outside the timeout-enforcing interpreter."""
    import psutil

    tracker = _HfDownloadTracker(dict(os.environ), time.perf_counter())
    tracker.bind(pid)
    pending_path = progress_path.with_suffix(".tmp")
    scanning = progress_path.with_suffix(".scanning")
    ack_path = progress_path.with_suffix(".ack")
    completed: list[tuple[float, float]] = []
    active_since: float | None = None
    stalled_at: float | None = None
    while psutil.pid_exists(pid):
        scanning.touch()
        previous_progress = tracker.last_progress
        active = tracker.poll(time.perf_counter())
        observed_at = time.perf_counter()
        if active and active_since is None:
            # Keep evidence of a timely start while the snapshot awaits publication.
            # A blocked first scan leaves the marker empty.
            with contextlib.suppress(OSError):
                scanning.write_text(str(observed_at), encoding="ascii")
        # A slow scan cannot prove inactivity when the file grew or was
        # finalized. Once an unchanged active file confirms a stall, retain it.
        if (
            active_since is not None
            and active
            and stalled_at is None
            and tracker.last_progress == previous_progress
            and tracker.snapshot_started_at >= previous_progress + stall_timeout
        ):
            # The first scan can finish well after its last file stat. The
            # stall must belong to the interval the runner will replay.
            stalled_at = max(active_since, previous_progress + stall_timeout)
        if completed:
            with contextlib.suppress(OSError, ValueError):
                consumed = float(ack_path.read_text(encoding="ascii"))
                completed = [pair for pair in completed if pair[1] > consumed]
        if not active and active_since is not None:
            completed.append((active_since, observed_at))
            active_since = None
        elif active and active_since is None:
            active_since = observed_at
        snapshot = {
            "observed_at": observed_at,
            "active_since": active_since,
            "completed": completed,
            "stalled_at": stalled_at,
            "active": active,
            "last_progress": tracker.last_progress,
        }
        with contextlib.suppress(OSError):
            pending_path.write_text(json.dumps(snapshot), encoding="utf-8")
            pending_path.replace(progress_path)
            scanning.unlink()
        time.sleep(_SUBPROCESS_POLL_INTERVAL)


@dataclass
class _DownloadReplay:
    deadline: float
    consumed_until: float
    resets: int = 0
    stalled: bool = False


def _read_download_progress(
    progress_path: Path,
    completion: _ChildExit,
    *,
    now: float,
    finished: bool,
    execution_deadline: float,
    timeout: float,
    consumed_until: float,
    last_observation: float,
    active_progress: float | None,
) -> tuple[dict | None, float, bool, _DownloadReplay]:
    """Reconcile monitor publication and child exit before a terminal decision."""

    def read() -> dict | None:
        with contextlib.suppress(OSError, json.JSONDecodeError):
            return json.loads(progress_path.read_text(encoding="utf-8"))
        return None

    def replay(snapshot: dict | None, now: float) -> _DownloadReplay:
        # Preview the reset deadline before waiting for a later publication.
        # Only the final replay is acknowledged and reported by the caller.
        state = _DownloadReplay(execution_deadline, consumed_until)
        if snapshot is None:
            return state
        stalled_at = snapshot.get("stalled_at")
        for began, ended in snapshot.get("completed", []):
            if ended <= state.consumed_until:
                continue
            if began > min(now, state.deadline):
                break
            if stalled_at is not None and began <= stalled_at <= min(ended, now):
                state.stalled = True
                break
            state.deadline = ended + timeout
            state.consumed_until = ended
            state.resets += 1
        return state

    snapshot = read()
    if snapshot is not None:
        last_observation = snapshot["observed_at"]
        if not finished and last_observation > now:
            now, finished = completion.wait(timeout=0)
    state = replay(snapshot, now)
    if snapshot is not None:
        was_active = snapshot["active"] and snapshot.get("active_since", last_observation) <= min(
            now, state.deadline
        )
        active_progress = snapshot["last_progress"] if was_active else None
    stall_due = active_progress is not None and now >= active_progress + _HF_DOWNLOAD_STALL_TIMEOUT
    if finished or now >= state.deadline or stall_due:
        wait_until = last_observation + _HF_DOWNLOAD_MONITOR_TIMEOUT
        grace_until = time.perf_counter() + _HF_DOWNLOAD_PUBLICATION_GRACE
        scanning = progress_path.with_suffix(".scanning")
        while scanning.exists():
            current = time.perf_counter()
            remaining = wait_until - current
            if remaining <= 0:
                break
            if active_progress is None and current >= grace_until:
                # A failed unlink may leave a marker from an already published scan.
                with contextlib.suppress(OSError, ValueError):
                    observed = float(scanning.read_text(encoding="ascii"))
                    if last_observation < observed <= min(now, state.deadline):
                        active_progress = observed
                if active_progress is None:
                    break
            time.sleep(min(0.01, remaining))
        # A stalled interval or the child itself can finish during publication.
        snapshot = read() or snapshot
        if not finished:
            now, finished = completion.wait(timeout=0)
        state = replay(snapshot, now)
    return snapshot, now, finished, state


def _acknowledge_downloads(progress_path: Path, consumed_until: float) -> None:
    """Let the monitor prune completed intervals after the runner accounts for them."""
    with contextlib.suppress(OSError):
        pending = progress_path.with_suffix(".ack.tmp")
        pending.write_text(str(consumed_until), encoding="ascii")
        pending.replace(progress_path.with_suffix(".ack"))


def _start_hf_download_monitor(env: dict[str, str], progress_path: Path) -> subprocess.Popen:
    kwargs: dict = {
        "env": env,
        "stdin": subprocess.PIPE,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if platform.system() == "Windows":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    with (progress_path.parent / "monitor.log").open("wb") as monitor_log:
        kwargs["stderr"] = monitor_log
        return subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-c",
                _HF_DOWNLOAD_MONITOR_CODE,
                str(Path(__file__).parent),
                str(progress_path),
                str(_HF_DOWNLOAD_STALL_TIMEOUT),
            ],
            **kwargs,
        )


class _ChildExit:
    """Observe completion independently of the runner's synchronous logging."""

    def __init__(self, process: subprocess.Popen) -> None:
        self._process = process
        self._can_waitid = hasattr(os, "waitid") and hasattr(os, "WNOWAIT")
        self._done = threading.Event()
        self._finished_at: float | None = None
        self._error: OSError | None = None
        # Thread.start waits for the new thread to initialize. The timeout loop
        # must be able to start immediately even if the waiter is slow to run.
        _thread.start_new_thread(self._observe, ())

    def _observe(self) -> None:
        try:
            if self._can_waitid:
                # Keep the group leader's PID reserved until the runner reaps it.
                os.waitid(os.P_PID, self._process.pid, os.WEXITED | os.WNOWAIT)
            else:
                self._process.wait()
            self._finished_at = time.perf_counter()
        except OSError as exc:
            self._error = exc
        finally:
            self._done.set()

    def wait(self, timeout: float) -> tuple[float, bool]:
        """Return the observation time and whether the child has exited."""
        if not self._done.wait(timeout):
            # The waiter may not have run yet. Check without blocking or
            # releasing the POSIX group leader's PID before timeout cleanup.
            if self._can_waitid:
                flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
                finished = os.waitid(os.P_PID, self._process.pid, flags) is not None
            else:
                finished = self._process.poll() is not None
            now = time.perf_counter()
            # Prefer an exit the waiter recorded while the runner was delayed.
            if not self._done.is_set():
                return now, finished
        if self._error is not None:
            raise self._error
        assert self._finished_at is not None
        return self._finished_at, True


@functools.cache
def _report_queue(sink: str) -> queue.Queue:
    """Use a separate bounded writer for each sink, shared across runs."""
    pending: queue.Queue = queue.Queue(maxsize=64)

    def write() -> None:
        while True:
            callback, args, incomplete = pending.get()
            try:
                callback(*args)
            except OSError, ValueError:
                incomplete.set()

    _thread.start_new_thread(write, ())
    return pending


def _write_console_report(message: str) -> None:
    """Do not hold Python's buffered stdout lock while waiting on a pipe."""
    stream = sys.stdout
    if stream is None:
        return
    try:
        fd = stream.fileno()
    except AttributeError, OSError:
        # Captured output, e.g. StringIO, may have no file descriptor.
        safe_print(message)
        return
    mode = os.fstat(fd).st_mode
    if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
        safe_print(message)
        return

    # Own the descriptor while the writer is blocked. The interpreter can
    # still flush and finalize its own stdout when the reader stops draining.
    payload = (message + "\n").encode(stream.encoding or "utf-8", errors="backslashreplace")
    writer = os.dup(fd)
    try:
        while payload:
            written = os.write(writer, payload)
            if not written:
                break
            payload = payload[written:]
    finally:
        os.close(writer)


def _append_event(path: Path, line: str) -> None:
    # The worker owns the handle, including the flush on close. A delayed
    # write can therefore finish safely after the runner has returned.
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)


@contextlib.contextmanager
def _subprocess_reports(sink: str, incomplete: threading.Event | None = None):
    """Drop diagnostics if a backed-up output would block timeout enforcement."""
    pending = _report_queue(sink)
    if incomplete is None:
        incomplete = threading.Event()

    def enqueue(callback, *args) -> None:
        try:
            pending.put_nowait((callback, args, incomplete))
        except queue.Full:
            incomplete.set()

    try:
        yield enqueue
    finally:
        # Let a healthy writer drain without waiting indefinitely on a blocked one.
        flushed = threading.Event()
        enqueue(flushed.set)
        if not flushed.wait(0.1):
            incomplete.set()


def _run_subprocess(args: list[str], timeout: int) -> dict:
    """Run a subprocess with execution and HF-download-stall timeouts.

    ``timeout`` starts immediately before launching the child, after the monitor
    process is spawned. A Hub download first observed within the execution
    budget suspends the deadline. The execution budget is reset to its
    full value after the download completes. Downloads get an independent
    inactivity budget: if an ``*.incomplete`` cache file stops changing for
    ``_HF_DOWNLOAD_STALL_TIMEOUT`` seconds, the process is terminated as an HF
    fetch failure.

    Output goes directly to retained log files so thread startup, full pipes and
    inherited pipe handles cannot block the timeout loop or output cleanup.
    Download scans run in a separate process; missing or stale observations
    disable download suspension after ``_HF_DOWNLOAD_MONITOR_TIMEOUT`` seconds.
    ``event_log_complete`` reports whether all events were written before return.
    """
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONFAULTHANDLER": "1",
        "HF_HUB_DOWNLOAD_TIMEOUT": str(int(_HF_DOWNLOAD_STALL_TIMEOUT)),
        "HF_HUB_ETAG_TIMEOUT": str(int(_HF_DOWNLOAD_STALL_TIMEOUT)),
    }
    start = time.perf_counter()
    timed_out = False
    hf_download_stalled = False
    download_was_active = False
    download_state_known = False
    download_monitor_stalled = False
    last_heartbeat = start
    last_output_progress = start
    last_output_sizes = (0, 0)
    stage = Path(args[0]).name
    if len(args) > len(WINML_CLI) and args[: len(WINML_CLI)] == WINML_CLI:
        stage = args[len(WINML_CLI)]
    elif len(args) > 3 and args[1:3] == ["-m", "winml.modelkit.cli"]:
        stage = args[3]
    elif len(args) > 1 and str(args[1]).endswith(".py"):
        stage = Path(args[1]).name
    _SUBPROCESS_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{datetime.now():%Y%m%d-%H%M%S}-{stage}-", dir=_SUBPROCESS_LOG_ROOT
        )
    )
    pid: int | None = None
    event_log_incomplete = threading.Event()

    with (
        (log_dir / "stdout.log").open("w+b") as stdout_file,
        (log_dir / "stderr.log").open("w+b") as stderr_file,
        _subprocess_reports("console") as console,
        _subprocess_reports("events", event_log_incomplete) as events,
    ):

        def report(event: str, message: str, **details) -> None:
            record = {
                "timestamp": _utc_now(),
                "event": event,
                "stage": stage,
                "runner_pid": os.getpid(),
                "pid": pid,
                "elapsed": round(time.perf_counter() - start, 3),
                **details,
            }
            events(_append_event, log_dir / "events.jsonl", json.dumps(record) + "\n")
            console(
                _write_console_report,
                f"  [{datetime.now():%Y-%m-%d %H:%M:%S}] [{event}] "
                f"stage={stage} pid={pid} {message}",
            )

        report(
            "starting",
            f"timeout={timeout:g}s logs={log_dir}",
            command=[str(arg) for arg in args],
            cwd=str(Path.cwd()),
            timeout_seconds=timeout,
            hf_stall_seconds=_HF_DOWNLOAD_STALL_TIMEOUT,
        )
        progress_path = log_dir / "download_progress.json"
        popen_kwargs: dict = {
            "stdout": stdout_file,
            "stderr": stderr_file,
            "env": env,
        }
        if platform.system() == "Windows":
            # Assign the job before the child can start workers.
            popen_kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | 0x00000004
            )  # CREATE_SUSPENDED
        else:
            popen_kwargs["start_new_session"] = True
        # Launch the observer first so its startup cannot delay reaping a short-lived child.
        monitor: subprocess.Popen | None = None
        proc: subprocess.Popen | None = None
        tree: _ProcessTreeGuard | None = None
        completed_normally = False
        try:
            report("monitor_starting", "starting isolated download scan")
            try:
                monitor = _start_hf_download_monitor(env, progress_path)
                report("monitor_started", f"monitor_pid={monitor.pid}", monitor_pid=monitor.pid)
            except OSError as exc:
                download_monitor_stalled = True
                download_state_known = True
                report("monitor_disabled", "using execution timeout", error=str(exc))

            child_start = time.perf_counter()
            last_download_observation = last_download_progress = child_start
            consumed_until = child_start
            execution_deadline = child_start + timeout
            execution_paused_at = child_start
            try:
                proc = subprocess.Popen(args, **popen_kwargs)  # noqa: S603
                tree = _ProcessTreeGuard(proc, kill_on_close=False)
                completion = _ChildExit(proc)
            except OSError as exc:
                report("spawn_failed", str(exc), error=str(exc))
                raise
            pid = proc.pid
            if monitor is not None:
                assert monitor.stdin is not None
                try:
                    monitor.stdin.write(f"{pid}\n".encode("ascii"))
                    monitor.stdin.close()
                except OSError as exc:
                    download_monitor_stalled = True
                    download_state_known = True
                    report("monitor_disabled", "PID handoff failed", error=str(exc))
            report("spawned", f"timeout={timeout:g}s")

            while True:
                wait_for = _SUBPROCESS_POLL_INTERVAL
                if not download_was_active:
                    remaining = max(0.0, execution_deadline - time.perf_counter())
                    wait_for = min(wait_for, remaining)
                now, finished = completion.wait(timeout=wait_for)
                # A late wake-up may still have an on-time download observation.
                if (
                    not finished
                    or download_was_active
                    or now > execution_deadline
                    or now - child_start >= _HF_DOWNLOAD_STALL_TIMEOUT
                ):
                    # Keep the last observation across a transient read failure. The
                    # monitor freshness check below still bounds a stalled observer.
                    download_active = download_was_active and not download_monitor_stalled
                    resumed_at = None
                    if not download_monitor_stalled:
                        snapshot, now, finished, replay = _read_download_progress(
                            progress_path,
                            completion,
                            now=now,
                            finished=finished,
                            execution_deadline=execution_deadline,
                            timeout=timeout,
                            consumed_until=consumed_until,
                            last_observation=last_download_observation,
                            active_progress=last_download_progress if download_was_active else None,
                        )
                        if snapshot is not None:
                            last_download_observation = snapshot["observed_at"]
                            last_download_progress = snapshot["last_progress"]
                            stalled_at = snapshot.get("stalled_at")
                            execution_deadline = replay.deadline
                            consumed_until = replay.consumed_until
                            hf_download_stalled = replay.stalled
                            for _ in range(replay.resets):
                                download_was_active = False
                                report(
                                    "execution_resumed", f"execution budget reset to {timeout:g}s"
                                )
                            if snapshot.get("completed"):
                                _acknowledge_downloads(progress_path, consumed_until)
                            download_active = snapshot["active"]
                            if download_active:
                                active_since = snapshot.get(
                                    "active_since", last_download_observation
                                )
                                download_active = download_was_active or active_since <= min(
                                    now, execution_deadline
                                )
                                if download_active and not download_was_active:
                                    execution_paused_at = active_since
                                if (
                                    download_active
                                    and stalled_at is not None
                                    and active_since <= stalled_at <= now
                                ):
                                    hf_download_stalled = True
                            download_state_known = True
                        if now - last_download_observation >= _HF_DOWNLOAD_MONITOR_TIMEOUT or (
                            not finished and monitor is not None and monitor.poll() is not None
                        ):
                            download_monitor_stalled = True
                            resumed_at = min(
                                now, last_download_observation + _HF_DOWNLOAD_MONITOR_TIMEOUT
                            )
                            # A delayed first read may discover both the qualifying
                            # download and its expired watchdog at once.
                            download_was_active = download_was_active or download_active
                            download_active = False
                            download_state_known = True
                            if monitor is not None:
                                with contextlib.suppress(OSError):
                                    monitor.kill()
                            report(
                                "monitor_disabled",
                                "stale or exited; using execution timeout",
                                monitor_pid=monitor.pid if monitor is not None else None,
                                observation_age_seconds=round(now - last_download_observation, 3),
                            )

                    if download_active:
                        if not download_was_active:
                            report("download_active", "execution timeout suspended")
                        download_was_active = True
                    else:
                        if download_was_active:
                            execution_deadline = (
                                now if resumed_at is None else resumed_at
                            ) + timeout
                            download_was_active = False
                            report("execution_resumed", f"execution budget reset to {timeout:g}s")
                        timed_out = not hf_download_stalled and (
                            now > execution_deadline or (not finished and now == execution_deadline)
                        )

                    if now - last_heartbeat >= _SUBPROCESS_HEARTBEAT_INTERVAL:
                        output_sizes = (
                            os.fstat(stdout_file.fileno()).st_size,
                            os.fstat(stderr_file.fileno()).st_size,
                        )
                        if output_sizes != last_output_sizes:
                            last_output_progress = now
                            last_output_sizes = output_sizes
                        monitor_state = (
                            "disabled"
                            if download_monitor_stalled
                            else "starting"
                            if not download_state_known
                            else "downloading"
                            if download_active
                            else "idle"
                        )
                        execution_time = execution_paused_at if download_active else now
                        execution_remaining = max(0.0, execution_deadline - execution_time)
                        output_idle = now - last_output_progress
                        report(
                            "heartbeat",
                            f"elapsed={now - start:.1f}s exec_left={execution_remaining:.1f}s "
                            f"monitor={monitor_state} stdout={output_sizes[0]}B "
                            f"stderr={output_sizes[1]}B output_idle={output_idle:.1f}s",
                            execution_remaining=round(execution_remaining, 3),
                            monitor_state=monitor_state,
                            monitor_age_seconds=round(now - last_download_observation, 3),
                            hf_download_idle_seconds=round(now - last_download_progress, 3),
                            stdout_bytes=output_sizes[0],
                            stderr_bytes=output_sizes[1],
                            output_idle_seconds=round(output_idle, 3),
                        )
                        last_heartbeat = now

                if timed_out or hf_download_stalled:
                    reason = (
                        "Hugging Face download stalled"
                        if hf_download_stalled
                        else f"execution timeout ({timeout:g}s)"
                    )
                    report(
                        "timeout",
                        reason,
                        timeout=timed_out,
                        hf_download_stalled=hf_download_stalled,
                    )
                    exit_code = -1
                    break
                if finished:
                    exit_code = proc.poll()
                    completed_normally = True
                    break
        except KeyboardInterrupt:
            report("interrupted", "stopping subprocess tree; logs retained")
            console(_write_console_report, "\n  [Ctrl+C] Killing subprocess...")
            raise
        finally:
            use_fallback = tree is None
            if tree is not None:
                try:
                    if not completed_normally:
                        if proc is not None and platform.system() != "Windows":
                            _kill_posix_descendants(proc)
                        tree.terminate()
                except OSError as exc:
                    use_fallback = True
                    report("cleanup_fallback", "process group termination failed", error=str(exc))
                finally:
                    # Once the root exits, a process walk can no longer find its workers.
                    try:
                        tree.close(kill_on_close=use_fallback)
                    except OSError as exc:
                        report("cleanup_fallback", "could not arm job cleanup", error=str(exc))
            report("cleanup_starting", "reaping subprocess and download monitor")
            if proc is not None:
                if proc.poll() is None:
                    # Job termination can be asynchronous. Avoid an expensive
                    # second process tree walk while the root is exiting.
                    if use_fallback:
                        _kill_process_tree(proc.pid)
                    with contextlib.suppress(OSError):
                        proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
            if monitor is not None:
                if monitor.stdin is not None and not monitor.stdin.closed:
                    with contextlib.suppress(OSError):
                        monitor.stdin.close()
                with contextlib.suppress(OSError):
                    monitor.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    monitor.wait(timeout=1)
            report("cleanup_complete", f"process_returncode={proc.poll() if proc else None}")

        stdout_size = os.fstat(stdout_file.fileno()).st_size
        stderr_size = os.fstat(stderr_file.fileno()).st_size
        report("collecting_output", f"stdout={stdout_size}B stderr={stderr_size}B")
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read(stdout_size).decode("utf-8", errors="replace")
        stderr = stderr_file.read(stderr_size).decode("utf-8", errors="replace")
        report(
            "exited",
            f"exit_code={exit_code} elapsed={time.perf_counter() - start:.1f}s logs={log_dir}",
            exit_code=exit_code,
            timeout=timed_out,
            hf_download_stalled=hf_download_stalled,
        )
    if hf_download_stalled:
        stderr += (
            "\nError while downloading from https://huggingface.co: "
            f"no cache progress for {_HF_DOWNLOAD_STALL_TIMEOUT:g} seconds "
            "(Hugging Face download stalled).\n"
        )
    elapsed = round(time.perf_counter() - start, 1)

    result = {
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": exit_code,
        "elapsed": elapsed,
        "timeout": timed_out,
        "hf_download_stalled": hf_download_stalled,
        "command": " ".join(str(a) for a in args),
        "log_dir": str(log_dir),
        "event_log_complete": not event_log_incomplete.is_set(),
    }

    # Retry once after clearing caches if the failure was due to disk full.
    if exit_code != 0 and not timed_out and _is_no_space_error(result):
        safe_print("  [disk-full] Detected 'no space left' — clearing caches and retrying...")
        _clear_disk_caches()
        safe_print(f"  [disk-full] Retrying: {result['command']}")
        result = _run_subprocess(args, timeout)

    return result


# ---------------------------------------------------------------------------
# Build phase
# ---------------------------------------------------------------------------


def _run_build(
    entry: ModelEntry,
    device: str,
    precision: str | None,
    timeout: int,
    model_dir: Path,
    ep: str | None = None,
    build_only: bool = False,
    honor_precision: bool = False,
) -> dict:
    """Run winml config + winml build for one model. Returns build result dict.

    Flow: winml config → list of config JSONs → winml build each → ONNX paths.

    Single models produce one config; composite models (e.g., T5 translation)
    produce one per sub-component (suffixed names). Both go through the same
    build loop — single model is just the list-of-1 case.

    When ``build_only`` is set, each build writes its artifacts to ``model_dir``
    via ``-o`` (preserving the intermediate export/optimized/quantized ONNX) and
    skips compile (``--no-compile``) — no execution provider is required.
    Otherwise the build populates the global cache (``--use-cache``).

    ``precision`` is passed to both ``winml config`` and ``winml build``: since
    we always pass ``--device``, ``winml build -c`` re-resolves quant from
    device+precision and overwrites what the config baked in, so omitting it
    would let the build revert to its auto default (npu → w8a16). The result
    dict reports that effective precision back under ``precision`` (read from
    the generated config when the caller passed none), so the recorded
    eval_result never claims "no precision" for a quantized build.

    ``honor_precision`` keeps an explicit release precision even on EPs whose
    legacy evaluation track normally passes ``--no-quant``.
    """
    composite_onnx = getattr(entry, "composite_onnx", None)
    if isinstance(composite_onnx, dict) and composite_onnx:
        return {
            "success": True,
            "onnx_paths": dict(composite_onnx),
            "stage": "prebuilt",
            # Nothing is built here: the registry supplies pre-exported ONNX, so
            # the caller's resolved precision is all that describes them.
            "precision": precision,
            "proc": {
                "exit_code": 0,
                "stdout": "Using pre-built composite ONNX paths from registry.",
                "stderr": "",
                "elapsed": 0.0,
                "timeout": False,
                "command": "registry composite_onnx",
            },
        }

    config_path = model_dir / "build_config.json"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Remove any stale suffixed sub-configs BEFORE `winml config` runs.
    # For composite models `winml config` writes files matching {stem}_*.json
    # (e.g., build_config_encoder.json); cleaning those AFTER the command would
    # delete the freshly-written configs and silently degrade composite builds
    # to single-model. Running cleanup first removes prior-run artifacts without
    # touching the current run's output.
    for _stale in config_path.parent.glob(f"{config_path.stem}_*.json"):
        safe_print(f"    [config] Removing stale sub-config from prior run: {_stale.name}")
        _stale.unlink(missing_ok=True)

    # Step 1: winml config
    config_args = [
        *WINML_CLI,
        "config",
        "-m",
        entry.hf_id,
        "--device",
        device,
        "-o",
        str(config_path),
        "--overwrite",
    ]
    if precision:
        config_args += ["--precision", precision]
    if entry.task:
        config_args += ["--task", entry.task]
    if ep:
        config_args += ["--ep", ep]
    # Internal-quant EPs are evaluated on the unquantized variant.
    # Pass --no-quant to winml config so the generated build_config.json is
    # written with quant=None up-front; otherwise on NPU the config command
    # would still apply its default precision (w8a16) and we'd be relying on
    # --no-quant at build time alone to override it.
    skip_quant = _should_skip_winml_quant(ep, device) and not (honor_precision and precision)
    if skip_quant:
        config_args += ["--no-quant"]

    config_proc = _run_subprocess(config_args, timeout)
    if config_proc["exit_code"] != 0:
        return {
            "success": False,
            "onnx_paths": {},
            "stage": "config",
            "proc": config_proc,
        }

    # Collect config files: composite models produce suffixed files
    # (e.g., build_config_encoder.json); single models produce config_path itself.
    sub_configs = sorted(config_path.parent.glob(f"{config_path.stem}_*.json"))
    if not sub_configs:
        sub_configs = [config_path]

    # Precision actually applied: the flag when the caller pinned one, else what
    # `winml config` resolved from `auto`. Reported back so the result records
    # the built precision rather than "none" (see _precision_from_build_config).
    effective_precision = precision or _precision_from_build_config(sub_configs[0])

    # Step 2: build each sub-config
    # Map component label → ONNX path. Single model uses "" as label.
    onnx_paths: dict[str, str] = {}
    last_proc = config_proc

    # TODO: remove for loop once wimnl build supports building composite model to multiple onnx files
    for sub_cfg in sub_configs:
        label = sub_cfg.stem.removeprefix(f"{config_path.stem}_") if len(sub_configs) > 1 else ""
        if label:
            safe_print(f"    building component: {label}")

        build_args = [
            *WINML_CLI,
            "build",
            "-c",
            str(sub_cfg),
            "-m",
            entry.hf_id,
        ]
        if build_only:
            # Write artifacts to disk and skip compile (no EP required).
            # Composite components get a subdir to avoid name collisions.
            build_out = model_dir / label if label else model_dir
            build_out.mkdir(parents=True, exist_ok=True)
            build_args += ["-o", str(build_out), "--no-compile"]
        else:
            build_args += ["--use-cache"]
        build_args += ["--device", device]
        # See docstring: forward precision so the build doesn't revert to auto.
        if precision:
            build_args += ["--precision", precision]
        if ep:
            build_args += ["--ep", ep]
        # Mirror the --no-quant passed to winml config above so the build
        # stage also skips QDQ regardless of what the config carries (defence
        # in depth; see _should_skip_winml_quant for the rationale).
        if skip_quant:
            build_args += ["--no-quant"]

        build_proc = _run_subprocess(build_args, timeout)
        last_proc = build_proc
        if build_proc["exit_code"] != 0:
            stage = f"build_{label}" if label else "build"
            return {
                "success": False,
                "onnx_paths": onnx_paths,
                "stage": stage,
                "proc": build_proc,
                "precision": effective_precision,
            }

        if build_only:
            # In build-only mode the artifacts go to ``-o <build_out>`` (no
            # cache, no compile). There is no "Final artifact:" marker to
            # parse and no downstream consumer of the path -- exit-code 0 is
            # the success signal. Record build_out so the per-component
            # bookkeeping (len(onnx_paths) == len(sub_configs)) stays valid.
            onnx_paths[label] = str(build_out)
            continue

        task_hint = _extract_task_from_config(sub_cfg) or entry.task
        path = _extract_onnx_path(build_proc, entry.hf_id, task_hint)
        if path:
            onnx_paths[label] = path

    return {
        "success": len(onnx_paths) == len(sub_configs),
        "onnx_paths": onnx_paths,
        "stage": "complete",
        "proc": last_proc,
        "precision": effective_precision,
    }


def _is_vitisai_ep(ep: str | None) -> bool:
    """True when ``ep`` resolves to the VitisAI execution provider."""
    from winml.modelkit.utils.constants import normalize_ep_name

    return normalize_ep_name(ep) == "VitisAIExecutionProvider"


def _config_has_eval_section(config_path: Path) -> bool:
    """True when a recipe config carries an ``eval`` object."""
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return False
    return isinstance(cfg.get("eval"), dict)


def _recipe_meta_config(variant: RecipeVariant) -> Path | None:
    """Return the variant's config that carries the ``eval`` section.

    For composite recipes the eval/dataset config is the one (of the component
    files) with an ``eval`` object; ``winml eval -c`` reads the dataset from it.
    Single-model recipes return their sole config when it has an eval section.
    """
    for component in variant.components:
        if _config_has_eval_section(component.path):
            return component.path
    return None


def _needs_trust_remote_code(config_path: Path | None) -> bool:
    """True when the recipe's eval dataset declares a ``build_script``.

    Such datasets run bundled loading code, so ``winml eval`` needs
    ``--trust-remote-code``.
    """
    if config_path is None:
        return False
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return False
    dataset = (cfg.get("eval") or {}).get("dataset") or {}
    return bool(dataset.get("build_script"))


def _run_recipe_build(
    entry: ModelEntry,
    variant: RecipeVariant,
    timeout: int,
    model_dir: Path,
    ep: str | None = None,
    rebuild: bool = False,
) -> dict:
    """Build an authored recipe variant with ``winml build -c --use-cache``.

    The recipe config is the source of truth for export/optimize/quantize
    (every recipe sets ``compile: null``, so the build is EP-agnostic and the
    execution provider is applied later by perf/eval).  Each component is built
    into the global WinML cache (``--use-cache``) — the same destination as the
    ``winml config`` fallback path — so every job's build artifacts live under
    ``~/.cache/winml`` regardless of recipe-vs-fallback, and the shared cache
    cleanup (:func:`_clear_disk_caches`) bounds disk for both.  Returns the same
    shape as :func:`_run_build` plus the ``meta_config`` (the eval/dataset config
    for ``winml eval -c``).

    For VitisAI ``--no-compile`` is passed for parity with the example harness;
    it is a no-op while recipes keep ``compile: null`` but guards against a
    future recipe that pins a compile EP.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_config = _recipe_meta_config(variant)
    no_compile = _is_vitisai_ep(ep)

    onnx_paths: dict[str, str] = {}
    last_proc: dict | None = None
    for component in variant.components:
        role = component.role
        if role:
            safe_print(f"    building component: {role}")

        build_args = [
            *WINML_CLI,
            "build",
            "-c",
            str(component.path),
            "-m",
            entry.hf_id,
            "--use-cache",
        ]
        if no_compile:
            build_args += ["--no-compile"]
        if rebuild:
            build_args += ["--rebuild"]

        proc = _run_subprocess(build_args, timeout)
        last_proc = proc
        if proc["exit_code"] != 0:
            stage = f"build_{role}" if role else "build"
            return {
                "success": False,
                "onnx_paths": onnx_paths,
                "stage": stage,
                "proc": proc,
                "meta_config": meta_config,
                "precision": variant.precision,
            }

        # Locate the cached artifact from the build output (same mechanism as
        # the winml-config fallback). The component's own config carries the
        # task, needed to disambiguate a model's multiple cached tasks.
        task_hint = _extract_task_from_config(component.path) or entry.task
        onnx = _extract_onnx_path(proc, entry.hf_id, task_hint)
        if onnx is None:
            proc = dict(proc)
            proc["exit_code"] = proc.get("exit_code") or 1
            proc["stderr"] = (
                proc.get("stderr", "") + "\nBuilt ONNX artifact not found in WinML cache"
            )
            stage = f"build_{role}" if role else "build"
            return {
                "success": False,
                "onnx_paths": onnx_paths,
                "stage": stage,
                "proc": proc,
                "meta_config": meta_config,
                "precision": variant.precision,
            }
        onnx_paths[role or ""] = str(onnx)

    return {
        "success": len(onnx_paths) == len(variant.components),
        "onnx_paths": onnx_paths,
        "stage": "complete",
        "proc": last_proc,
        "meta_config": meta_config,
        "precision": variant.precision,
    }


def _extract_onnx_path(build_proc: dict, hf_id: str, task: str | None) -> str | None:
    """Extract the final or reused ONNX path from build subprocess output."""
    # Rich may wrap a long artifact path across physical output lines. Rejoin
    # those fragments before falling back to cache discovery.
    markers = ("Final artifact:", "Existing artifact found:")
    output = re.sub(
        r"\x1b\[[0-?]*[ -/]*[@-~]",
        "",
        "\n".join((build_proc["stderr"], build_proc["stdout"])),
    )
    lines = output.splitlines()
    for marker in markers:
        for index, line in enumerate(lines):
            if marker not in line:
                continue
            fragments = [line.split(marker, 1)[1], *lines[index + 1 : index + 11]]
            candidate = ""
            for fragment in fragments:
                candidate += fragment.strip()
                if not candidate.lower().endswith(".onnx"):
                    continue
                try:
                    if Path(candidate).is_file():
                        return candidate
                except (OSError, ValueError) as exc:
                    logging.debug("Skipping invalid ONNX candidate path %r: %s", candidate, exc)
                break

    return _find_cached_model(hf_id, build_proc, task)


def _extract_task_from_config(config_path: Path) -> str | None:
    """Read the task from a build config JSON file."""
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        loader = data.get("loader", {})
        return loader.get("task")
    except OSError, json.JSONDecodeError:
        return None


def _find_cached_model(hf_id: str, build_proc: dict, task: str | None = None) -> str | None:
    """Try to find the built ONNX model in the WinML cache.

    Requires task to safely identify the correct artifact when a model has
    multiple cached tasks (e.g. feat_* and txtcls_*). A task can also have
    multiple precision/config variants, so only an unambiguous single match is
    safe. Returns None when task is absent or multiple candidates exist.
    """
    if not task:
        return None

    slug = hf_id.replace("/", "_").replace("\\", "_")
    cache_dir = Path.home() / ".cache" / "winml" / "artifacts" / slug
    if not cache_dir.exists():
        return None

    from winml.modelkit.loader.task import get_task_abbrev

    prefix = get_task_abbrev(task) + "_"

    model_files = [p for p in cache_dir.glob("*_model.onnx") if p.name.startswith(prefix)]
    return str(model_files[0]) if len(model_files) == 1 else None


# ---------------------------------------------------------------------------
# Build-only phase (export + optimize + quantize, no compile / no EP hardware)
# ---------------------------------------------------------------------------

# EP matrix generated by --build-only when neither --ep nor --device is pinned.
# This is the eval test matrix (deliberately broader than the canonical
# get_ep_device_map): qnn on npu+gpu, OpenVINO on cpu+npu+gpu, MLAS (native CPU
# EP), DirectML on gpu, and VitisAI on npu. Each combo is built into its own
# <model_dir>/<label>/ subdir.
_BUILD_ONLY_EP_MATRIX: tuple[tuple[str, str, str], ...] = (
    ("qnn_npu", "qnn", "npu"),
    ("qnn_gpu", "qnn", "gpu"),
    ("ov_cpu", "openvino", "cpu"),
    ("ov_npu", "openvino", "npu"),
    ("ov_gpu", "openvino", "gpu"),
    ("mlas_cpu", "cpu", "cpu"),
    ("dml_gpu", "dml", "gpu"),
    ("vitisai_npu", "vitisai", "npu"),
)


# ---------------------------------------------------------------------------
# Build-only: export dedup
# ---------------------------------------------------------------------------


def _hash_files(paths: list[Path]) -> str:
    """SHA-256 over a set of files (name + streamed content), order-independent.

    Raises:
        OSError: if any file cannot be read. The caller must decide how to
            handle this (e.g. skip dedup) instead of hashing two unreadable
            files to the same value and deleting an artifact that was never
            verified to be identical.
    """
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: x.name):
        h.update(p.name.encode("utf-8"))
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def _dedup_export(
    build_dir: Path, shared_dir: Path, canonical_hash: str | None, label: str
) -> str | None:
    """Deduplicate this combo's export.onnx(+sidecar) against a per-model canonical.

    The export stage is EP/device-independent, so every combo produces an
    identical ``export.onnx``. The first one is moved into ``shared_dir``
    (``_shared/``); later identical ones are deleted to keep one copy on disk.

    Returns the (possibly newly-set) canonical hash.
    """
    export_files = sorted(build_dir.glob("export.onnx*"))
    if not export_files:
        return canonical_hash  # composite/no top-level export — leave untouched
    try:
        h = _hash_files(export_files)
    except OSError as exc:
        # Never dedup on an unverified hash: an export we cannot read is kept in
        # place rather than risk deleting it as a false duplicate.
        safe_print(f"  [dedup] WARNING {label}: cannot hash export ({exc}) — keeping in place")
        return canonical_hash
    if canonical_hash is None:
        shared_dir.mkdir(parents=True, exist_ok=True)
        for f in export_files:
            shutil.move(str(f), str(shared_dir / f.name))
        safe_print(
            f"  [dedup] export -> {shared_dir.name}/ (canonical, {len(export_files)} file(s))"
        )
        return h
    if h == canonical_hash:
        for f in export_files:
            f.unlink(missing_ok=True)
        safe_print(f"  [dedup] {label}: export identical -> removed (using {shared_dir.name}/)")
        return canonical_hash
    safe_print(f"  [dedup] WARNING {label}: export differs from canonical — keeping in place")
    return canonical_hash


# ---------------------------------------------------------------------------
# Build-only: Azure Artifacts feed upload (Universal Packages, az CLI, no PAT)
# ---------------------------------------------------------------------------

# Azure DevOps AAD application ID. Used as the token audience (``--resource``)
# when querying the feed REST API with ``az rest``. Constant across all orgs and
# not a secret (it is the public first-party app id for Azure DevOps).
_AZURE_DEVOPS_RESOURCE = "499b84ac-1321-427f-aa17-267ca6975798"
_FEED_API_VERSION = "7.1-preview.1"


def _run_az(args: list[str], timeout: int = 600) -> dict:
    """Run an `az ...` command, returning the same dict shape as _run_subprocess."""
    az = shutil.which("az")
    if az is None:
        return {
            "stdout": "",
            "stderr": "az CLI not found on PATH",
            "exit_code": 127,
            "elapsed": 0.0,
            "timeout": False,
            "command": "az " + " ".join(args),
        }
    # Pass the az path (incl. az.cmd on Windows) directly in list form.
    # subprocess handles .cmd resolution and arg quoting correctly; wrapping in
    # `cmd /c` breaks when the az path has spaces (C:\Program Files\...) and an
    # arg also contains spaces (e.g. --description), because cmd.exe then mangles
    # the quotes and tries to run 'C:\Program'.
    return _run_subprocess([az, *args], timeout)


def _ensure_feed_ready(timeout: int = 180) -> str | None:
    """Verify az + azure-devops extension + login. Returns an error string or None."""
    if shutil.which("az") is None:
        return "az CLI not found. Install Azure CLI (https://aka.ms/azcli)."
    ext = _run_az(["extension", "show", "--name", "azure-devops"], timeout)
    if ext["exit_code"] != 0:
        safe_print("  [upload] Installing 'azure-devops' az extension...")
        add = _run_az(["extension", "add", "--name", "azure-devops"], timeout)
        if add["exit_code"] != 0:
            return f"Failed to install 'azure-devops' az extension: {add['stderr'][:300]}"
    acct = _run_az(["account", "show"], timeout)
    if acct["exit_code"] != 0:
        return "Not logged in to Azure. Run 'az login' (PAT not required), then retry."
    return None


def _slugify_version(text: str) -> str:
    """Lowercase + collapse non-[0-9a-z] runs to single dashes (semver prerelease-safe)."""
    s = re.sub(r"[^0-9a-z]+", "-", text.lower())
    return re.sub(r"-{2,}", "-", s).strip("-")


def _feed_version_for(entry: ModelEntry, run_stamp: str, combo_label: str) -> str:
    """Per-combo Universal Package version (one per EP/device pair).

    The version is ``0.0.0-<run-stamp>-<ep>-<device>-<model-slug>``. Universal
    Packages require a valid lowercase SemVer 2.0 version, so the
    ``major.minor.patch`` core is fixed at ``0.0.0`` and the batch stamp, the
    EP/device combo, and the model identity live in the pre-release segment. The
    run stamp (a date like ``20260609``) groups a batch under a common prefix;
    ``combo_label`` (e.g. ``qnn_npu``) scopes the version to a single EP/device
    pair so each model uploads one (smaller) package per combo instead of one
    large package for the whole matrix -- which both lowers the per-upload
    timeout risk and lets an interrupted combo be retried on its own. An
    interrupted batch resumes by re-using the same stamp (see ``--run-stamp`` /
    ``--continue``).
    """
    parts = [run_stamp, combo_label, entry.hf_id]
    if entry.task:
        parts.append(entry.task)
    return "0.0.0-" + _slugify_version("-".join(parts))


def _is_publish_conflict(proc: dict) -> bool:
    """True if a publish failed because the version already exists in the feed.

    Only specific version-exists / HTTP 409 markers are matched. A broad
    substring like ``"conflict"`` or a bare ``"409"`` is avoided on purpose: a
    false positive is treated as ``exists-skipped`` and deletes the local model
    dir, so an unrelated message mentioning those words would be a data-loss
    path.
    """
    blob = (proc.get("stdout", "") + proc.get("stderr", "")).lower()
    return any(
        marker in blob
        for marker in (
            "already exist",
            "packageversionexists",
            "status code: 409",
            "statuscode=409",
            "httpstatuscode: 409",
        )
    )


def _is_az_unavailable(proc: dict) -> bool:
    """True if an ``az`` invocation failed because the CLI/login is unavailable.

    Distinguishes a host-level Azure CLI problem (not installed, not logged in,
    token expired) from a per-package publish error (a one-off network blip, a
    slow/timed-out transfer, or a version conflict). A host-level problem recurs
    for every remaining combo, so the caller aborts the whole run; a per-combo
    error is recorded and the run continues.

    A bare timeout is deliberately *not* treated as "unavailable": with per-combo
    uploads a timeout is almost always a slow/large transfer, which the caller
    handles as a per-combo ``timeout`` (clean up + continue). Only an explicit
    auth marker (below) or ``az`` missing from PATH triggers an abort -- so a
    hung re-auth that still emits an auth marker is caught, while a plain slow
    upload is not.
    """
    if proc.get("exit_code") == 127:  # az not found on PATH (see _run_az)
        return True
    blob = (proc.get("stdout", "") + proc.get("stderr", "")).lower()
    return any(
        marker in blob
        for marker in (
            "az login",
            "not logged in",
            "no subscription found",
            "interactive authentication is needed",
            "authenticationfailed",
            "authentication failed",
            "aadsts",
            "token has expired",
            "expired token",
            "invalid_grant",
            "re-authenticate",
            "az account set",
        )
    )


def _upload_model_dir(
    args: argparse.Namespace, model_dir: Path, version: str, timeout: int
) -> dict:
    """Publish a model dir to the feed as a Universal Package version."""
    return _run_az(
        [
            "artifacts",
            "universal",
            "publish",
            "--organization",
            args.feed_org,
            "--project",
            args.feed_project,
            "--scope",
            "project",
            "--feed",
            args.feed,
            "--name",
            args.package_name,
            "--version",
            version,
            "--path",
            str(model_dir),
            "--description",
            f"build-only artifacts: {version}",
        ],
        timeout,
    )


def _classify_upload(up: dict, args: argparse.Namespace) -> str:
    """Classify an ``az universal publish`` result into an upload status.

    Pure (no side effects) so the caller owns printing, recording, counters, and
    cleanup. Returns one of:

    - ``uploaded``: published successfully.
    - ``exists-skipped``: version already on the feed and --upload-skip-existing.
    - ``auth-abort``: host-level az failure (not installed / not logged in /
      token expired) -> the caller cleans up and aborts the whole run.
    - ``timeout``: the publish was killed by the timeout (slow/large transfer)
      -> the caller cleans up and continues with the next combo. The upload may
      still have committed server-side before the client was killed, so the retry
      on ``--continue`` can hit a 409 -- pair it with ``--upload-skip-existing``
      to count that as done rather than a failure.
    - ``failed``: any other per-combo publish error -> clean up and continue.
    """
    if up.get("exit_code") == 0:
        return "uploaded"
    conflict = _is_publish_conflict(up)
    if conflict and args.upload_skip_existing:
        return "exists-skipped"
    if not conflict and _is_az_unavailable(up):
        return "auth-abort"
    if up.get("timeout"):
        return "timeout"
    return "failed"


def _load_results(path: Path) -> dict:
    """Load the build_only_results.json log, or {} on any error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}


def _write_results(path: Path, results: dict) -> None:
    """Persist the build-only results log (combo version -> outcome)."""
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree to bound disk usage; warn (never raise) on error."""
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
        safe_print(f"  [cleanup] Removed local: {path}")
    except OSError as exc:
        safe_print(f"  [cleanup] Warning: could not remove {path}: {exc}")


def _feed_org_name(feed_org: str) -> str:
    """Extract the Azure DevOps org name from a feed-org URL.

    ``https://dev.azure.com/microsoft`` -> ``microsoft``
    ``https://microsoft.visualstudio.com`` -> ``microsoft``
    """
    host_and_path = feed_org.rstrip("/").split("://", 1)[-1]
    host, _, path = host_and_path.partition("/")
    if path:
        return path.split("/")[0]
    if host.endswith(".visualstudio.com"):
        return host.split(".", 1)[0]
    return host


def _fetch_feed_versions(
    args: argparse.Namespace, run_stamp: str, timeout: int = 180
) -> set[str] | None:
    """Return package versions already published to the feed for ``run_stamp``.

    The local manifest is only written after a successful upload, so a fresh
    ``--output-dir`` starts empty even when the feed already holds versions from
    a previous run. Querying the feed makes ``--continue`` authoritative: a model
    is skipped if its version exists on the feed, regardless of local state.

    Two ``&``-free REST GETs are used because ``az`` resolves to ``az.cmd``, which
    runs through cmd.exe and would split a query string on ``&`` (dropping every
    parameter after the first):
        1. list packages, find the UPack package by name -> package GUID,
        2. list that package's versions.

    Returns the set of lowercased versions matching the ``0.0.0-<run_stamp>-``
    prefix; an empty set if the package exists but has no matching versions yet;
    or ``None`` if the feed could not be queried *or the package was not found in
    the (possibly paginated) listing*, in which case the caller falls back to the
    local results only. Returning ``None`` (not an empty set) on a not-found
    package avoids silently mistaking a truncated listing for "nothing uploaded",
    which would rebuild the whole batch on ``--continue``.
    """
    org = _feed_org_name(args.feed_org)
    base = (
        f"https://feeds.dev.azure.com/{org}/{args.feed_project}/_apis/packaging/feeds/{args.feed}"
    )

    def _get_json(url: str) -> dict | None:
        res = _run_az(
            ["rest", "--method", "get", "--resource", _AZURE_DEVOPS_RESOURCE, "--url", url],
            timeout,
        )
        if res["exit_code"] != 0:
            return None
        try:
            return json.loads(res["stdout"])
        except json.JSONDecodeError, TypeError:
            return None

    listing = _get_json(f"{base}/packages?api-version={_FEED_API_VERSION}")
    if listing is None:
        return None
    pkg_id: str | None = None
    for pkg in listing.get("value", []):
        name_matches = (pkg.get("name") or "").lower() == args.package_name.lower()
        is_upack = (pkg.get("protocolType") or "").lower() == "upack"
        if name_matches and is_upack:
            pkg_id = pkg.get("id")
            break
    if pkg_id is None:
        # Not in the listing: either a genuinely unpublished package (first run)
        # or a pagination miss. The /packages REST API defaults to ~25 items per
        # page and we cannot append ``$top`` here -- a second query param needs
        # ``&``, which az.cmd/cmd.exe splits (see the &-free note above). Return
        # ``None`` (not an empty set) so the caller takes its explicit
        # "could not query feed" fallback instead of treating a truncated listing
        # as "nothing uploaded" and rebuilding the whole batch on --continue.
        return None

    versions_doc = _get_json(f"{base}/packages/{pkg_id}/versions?api-version={_FEED_API_VERSION}")
    if versions_doc is None:
        return None
    prefix = f"0.0.0-{run_stamp}-"
    published: set[str] = set()
    for entry in versions_doc.get("value", []):
        version = (entry.get("version") or "").lower()
        if version.startswith(prefix):
            published.add(version)
    return published


def _run_build_only(entries: list[ModelEntry], args: argparse.Namespace) -> None:
    """Build each model to disk with --no-compile (no execution provider needed).

    ``winml build -o <dir> --no-compile`` writes the per-stage artifacts
    (export.onnx, optimized.onnx, quantized.onnx). Perf and accuracy are skipped.

    When neither --ep nor --device is pinned, every model is built once per EP in
    :data:`_BUILD_ONLY_EP_MATRIX`, each into a ``<model_dir>/<ep>_<device>/``
    subdir. When --ep or --device is pinned, a single build is written directly
    into ``<model_dir>``. Precision per combo follows the same policy as the eval
    path (NPU defaults to w8a16; CPU/GPU omit the flag; native-quant EPs skip).

    Every (model, combo) outcome -- build status and (when uploading) upload
    status -- is recorded to ``build_only_results.json`` so a partially-failing or
    interrupted run can be audited afterwards.

    With ``--upload``, each combo's dir is published to the Azure Artifacts feed as
    its own Universal Package version
    (``<package-name>@0.0.0-<run-stamp>-<ep>-<device>-<model-slug>``) as soon as it
    is built, then deleted locally -- so peak disk stays at ~one combo and a
    failed/timed-out upload of one combo cannot fill the disk. The identical
    ``export.onnx`` dedup applies only to the non-upload matrix path (uploaded
    combos are self-contained and deleted, so there is nothing to share).
    """
    output_dir = args.output_dir or Path(f"eval_results/{date.today().isoformat()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_environment_info(output_dir / "environment.json")

    # Results are recorded for EVERY run (upload or not) so failures/timeouts are
    # auditable. --continue resume, however, is upload-driven: without --upload
    # there is no feed to resume from, so all models are rebuilt.
    if args.continue_run and not args.upload:
        safe_print(
            "[warn] --continue has no effect in --build-only without --upload: "
            "no feed resume exists, so all models will be rebuilt."
        )

    use_matrix = args.ep is None and args.device == "auto"
    # Single combo uses an empty label (no subdir); matrix uses (label, ep, device).
    # In the pinned single-combo path the device may be "auto": precision is then
    # delegated to winml config's own auto-detection (the same omit-the-flag policy
    # _resolve_precision applies to CPU/GPU), instead of forcing w8a16 the way the
    # matrix does for its explicit *_npu combos.
    combos = list(_BUILD_ONLY_EP_MATRIX) if use_matrix else [("", args.ep, args.device)]

    results_path = output_dir / "build_only_results.json"
    results: dict = _load_results(results_path)
    run_stamp = _slugify_version(args.run_stamp or date.today().strftime("%Y%m%d"))
    clean_cache_targets = getattr(args, "clean_cache_targets", None)
    if clean_cache_targets is None:
        clean_cache_targets = _resolve_clean_cache_targets(getattr(args, "clean_cache", None))

    # Verify feed prerequisites once, up front. --upload exists to keep disk
    # bounded, so a broken az setup must abort (not silently fall back to
    # keeping everything local, which would fill the disk it was meant to save).
    if args.upload:
        err = _ensure_feed_ready()
        if err is not None:
            safe_print(f"[upload] Cannot upload: {err}")
            sys.exit(2)
        safe_print(
            f"[upload] Feed ready: {args.feed_org} / {args.feed_project} / "
            f"feed={args.feed} / package={args.package_name} | run-stamp={run_stamp}"
        )
        if args.continue_run:
            safe_print("[upload] Continue: skipping combos already uploaded for this run-stamp")
            # Seed results from the feed: a fresh --output-dir has no local
            # results, so the feed is the source of truth for what's published.
            # Best-effort — a query failure falls back to local-results-only.
            feed_versions = _fetch_feed_versions(args, run_stamp)
            if feed_versions is None:
                safe_print("[upload] Continue: could not query feed; relying on local results only")
            else:
                seeded = 0
                for feed_version in feed_versions:
                    prev = results.get(feed_version)
                    if not prev or prev.get("upload_status") not in ("uploaded", "exists-skipped"):
                        results[feed_version] = {"upload_status": "uploaded", "source": "feed"}
                        seeded += 1
                safe_print(
                    f"[upload] Continue: feed has {len(feed_versions)} version(s) for "
                    f"run-stamp {run_stamp}; {seeded} not in local results -> will skip"
                )

    safe_print(f"Build-only: {len(entries)} models -> {output_dir}")
    if use_matrix:
        safe_print(
            f"EP matrix ({len(combos)}): {', '.join(c[0] for c in combos)} | "
            f"Timeout: {args.timeout}s | Compile skipped (no EP required)"
        )
    else:
        safe_print(
            f"Device: {args.device} | EP: {args.ep or 'auto'} | "
            f"Timeout: {args.timeout}s | Compile skipped (no EP required)"
        )

    total_builds = len(entries) * len(combos)
    built_ok = 0
    build_fail = 0
    uploaded = 0
    upload_fail = 0
    upload_timeout = 0
    interrupted = False

    def _record(
        combo_version: str,
        entry: ModelEntry,
        ep: str | None,
        device: str,
        combo_label: str,
        build_status: str,
        build_stage: str,
        upload_status: str,
        error: str = "",
    ) -> None:
        """Record one (model, combo) outcome and flush the results log to disk."""
        rec: dict = {
            "hf_id": entry.hf_id,
            "task": entry.task,
            "ep": ep,
            "device": device,
            "combo": combo_label or "(pinned)",
            "package": args.package_name,
            "run_stamp": run_stamp,
            "build_status": build_status,
            "build_stage": build_stage,
            "upload_status": upload_status,
            "recorded_at": _utc_now(),
        }
        if error:
            rec["error"] = error
        results[combo_version] = rec
        _write_results(results_path, results)

    for i, entry in enumerate(entries, 1):
        label = f"{entry.hf_id} / {entry.task}" if entry.task else entry.hf_id
        model_dir = model_result_dir(output_dir, entry.hf_id, entry.task)
        shared_dir = model_dir / "_shared"
        canonical_hash: str | None = None

        safe_print(
            f"\n{_progress_prefix(i, len(entries))} {label}  ({entry.priority}, {entry.group})"
        )

        for combo_label, ep, device in combos:
            build_dir = model_dir / combo_label if combo_label else model_dir
            tag = f"  [{combo_label}]" if combo_label else ""
            effective_label = combo_label or f"{ep or 'auto'}_{device}"
            combo_version = _feed_version_for(entry, run_stamp, effective_label)

            # Per-combo resume (upload mode): skip combos already in the feed so a
            # rerun only (re)builds the missing/failed ones, not the whole matrix.
            if args.upload and args.continue_run:
                prev = results.get(combo_version)
                if prev and prev.get("upload_status") in ("uploaded", "exists-skipped"):
                    origin = " via feed" if prev.get("source") == "feed" else ""
                    safe_print(f"  [skip]{tag} {prev['upload_status']}{origin}: {combo_version}")
                    continue

            precision = _resolve_precision(device, entry.precision, ep=ep)
            try:
                build = _run_build(
                    entry, device, precision, args.timeout, build_dir, ep=ep, build_only=True
                )
            except KeyboardInterrupt:
                safe_print("\n\n[Ctrl+C] Interrupted.")
                interrupted = True
                break

            # ---- Build failed (non-zero exit) or was killed by the timeout ----
            if not build["success"]:
                proc = build.get("proc") or {}
                is_timeout = bool(proc.get("timeout"))
                build_status = "timeout" if is_timeout else "failed"
                stage = build.get("stage", "build")
                build_fail += 1
                safe_print(f"  [BUILD {build_status.upper()} @ {stage}]{tag}")
                combined = (proc.get("stdout", "") + proc.get("stderr", "")).strip()
                err_tail = "\n".join(combined.splitlines()[-12:]) if combined else ""
                if args.verbose and combined:
                    for line in combined.splitlines()[-12:]:
                        safe_print(f"    {line}")
                # Upload mode bounds disk: drop the failed combo's partial
                # artifacts. Non-upload mode keeps them for inspection.
                if args.upload and not args.keep_local:
                    _safe_rmtree(build_dir)
                _record(
                    combo_version,
                    entry,
                    ep,
                    device,
                    combo_label,
                    build_status=build_status,
                    build_stage=stage,
                    upload_status="skipped" if args.upload else "n/a",
                    error=err_tail,
                )
                continue

            # ---- Build succeeded ----
            built_ok += 1
            safe_print(f"  [OK]{tag} artifacts -> {build_dir}")

            if not args.upload:
                # Dedup the EP-independent export into _shared/ (matrix only).
                if use_matrix:
                    canonical_hash = _dedup_export(
                        build_dir, shared_dir, canonical_hash, combo_label
                    )
                _record(
                    combo_version,
                    entry,
                    ep,
                    device,
                    combo_label,
                    build_status="ok",
                    build_stage="complete",
                    upload_status="n/a",
                )
                continue

            # ---- Upload this combo, then drop it locally to bound disk usage ----
            safe_print(f"  [upload]{tag} {args.package_name}@{combo_version} ...")
            up = _upload_model_dir(args, build_dir, combo_version, args.timeout)
            upload_status = _classify_upload(up, args)
            err_tail = ""
            if upload_status in ("timeout", "failed", "auth-abort"):
                blob = (up.get("stderr", "") or up.get("stdout", "")).strip()
                err_tail = "\n".join(blob.splitlines()[-12:])

            if upload_status == "uploaded":
                uploaded += 1
                safe_print(f"  [upload OK]{tag} {combo_version}")
            elif upload_status == "exists-skipped":
                uploaded += 1
                safe_print(f"  [upload SKIP]{tag} version exists: {combo_version}")
            elif upload_status == "timeout":
                # A timed-out upload is almost always a slow/large transfer, not a
                # host-level az problem. Drop the local copy to bound disk and
                # continue; retry later with --continue + the same --run-stamp.
                upload_timeout += 1
                safe_print(f"  [upload TIMEOUT]{tag} {combo_version} (cleaned, continuing)")
            else:  # "failed" or "auth-abort"
                upload_fail += 1
                safe_print(f"  [upload FAIL]{tag} {args.package_name}@{combo_version}")
                if args.verbose or upload_status == "auth-abort":
                    for line in err_tail.splitlines():
                        safe_print(f"    {line}")

            # An auth failure is recorded as a plain "failed" outcome (the combo is
            # not in the feed); the distinction only drives the abort below.
            _record(
                combo_version,
                entry,
                ep,
                device,
                combo_label,
                build_status="ok",
                build_stage="complete",
                upload_status="failed" if upload_status == "auth-abort" else upload_status,
                error=err_tail,
            )

            # Bound disk: drop the local copy after every outcome -- the artifacts
            # are either safely in the feed or intentionally discarded.
            # --keep-local opts out for debugging.
            if not args.keep_local:
                _safe_rmtree(build_dir)

            # A host-level az failure (not logged in, token expired) recurs for
            # every remaining combo, so abort now -- already-uploaded combos are
            # skipped on resume via --continue + the same --run-stamp.
            if upload_status == "auth-abort":
                safe_print(
                    "\n[upload] ABORT: Azure CLI is unavailable "
                    "(not logged in / token expired). Re-run 'az login', then "
                    f"resume with --continue and the same --run-stamp {run_stamp}."
                )
                sys.exit(3)

        if interrupted:
            break

        # Drop a now-empty model dir (all combos uploaded + deleted in upload mode).
        if args.upload and not args.keep_local and model_dir.exists():
            try:
                if not any(model_dir.iterdir()):
                    model_dir.rmdir()
            except OSError:
                # Best-effort tidy-up only: a non-empty dir (e.g. a combo kept by
                # --keep-local or left behind by an earlier error) or a transient
                # lock is harmless to leave on disk, so ignore it and move on.
                pass

        # Clean caches once per model (after all EP combos finish), not per
        # combo: combos share the same HF download, so clearing between
        # combos forces redundant re-downloads of the same weights.
        if clean_cache_targets:
            if "others" in clean_cache_targets:
                _clean_stray_cwd_artifacts(Path.cwd())
            _clear_disk_caches(clean_cache_targets)

    tail = (
        f" | uploaded {uploaded}, upload-failed {upload_fail}, upload-timeout {upload_timeout}"
        if args.upload
        else ""
    )
    safe_print(
        f"\nBuild-only complete: built {built_ok}/{total_builds} "
        f"(build-failed {build_fail}){tail} -> {output_dir}\n"
        f"Results log: {results_path}"
    )


# ---------------------------------------------------------------------------
# Perf phase
# ---------------------------------------------------------------------------


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_single_perf_result(result: dict, context: str = "result") -> str | None:
    if result.get("schema_version") != 2:
        return f"{context}.schema_version must be 2"

    for field in ("benchmark_info", "model_info", "latency_ms", "throughput"):
        if not isinstance(result.get(field), dict):
            return f"{context}.{field} must be a JSON object"

    latency = result["latency_ms"]
    for field in ("mean", "min", "max", "p50", "p90", "p95", "p99", "std", "warmup_mean"):
        if not _is_finite_number(latency.get(field)):
            return f"{context}.latency_ms.{field} must be a finite number"

    throughput = result["throughput"]
    for field in ("samples_per_sec", "batches_per_sec"):
        if not _is_finite_number(throughput.get(field)):
            return f"{context}.throughput.{field} must be a finite number"

    raw_samples = result.get("raw_samples_ms")
    if not isinstance(raw_samples, list) or not raw_samples:
        return f"{context}.raw_samples_ms must be a non-empty array"
    if any(not _is_finite_number(sample) for sample in raw_samples):
        return f"{context}.raw_samples_ms must contain only finite numbers"
    return None


def _validate_perf_result(result: dict) -> str | None:
    """Validate the single-model or native composite ``winml perf`` schema."""
    if "components" not in result and "component_count" not in result:
        return _validate_single_perf_result(result)

    components = result.get("components")
    component_count = result.get("component_count")
    if not isinstance(component_count, int) or isinstance(component_count, bool):
        return "result.component_count must be an integer"
    if not isinstance(components, dict) or not components:
        return "result.components must be a non-empty JSON object"
    if component_count != len(components):
        return "result.component_count must match the number of components"

    for name, component in components.items():
        if not isinstance(name, str) or not name:
            return "result.components keys must be non-empty strings"
        if not isinstance(component, dict):
            return f"result.components.{name} must be a JSON object"
        error = _validate_single_perf_result(component, f"result.components.{name}")
        if error is not None:
            return error
    return None


def _reject_perf_result(proc: dict, message: str) -> None:
    proc["stderr"] = "\n".join(filter(None, [proc.get("stderr", ""), message]))
    proc["exit_code"] = 1
    proc["error_summary"] = "invalid structured perf output"


def _load_perf_result(proc: dict, output_path: Path) -> dict | None:
    """Load the structured JSON report written by ``winml perf --output``."""
    if proc["exit_code"] != 0:
        return None

    try:
        result = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        _reject_perf_result(proc, f"Failed to load structured winml perf output: {e}")
        return None

    if not isinstance(result, dict):
        _reject_perf_result(proc, "Invalid structured winml perf output: root must be an object")
        return None
    validation_error = _validate_perf_result(result)
    if validation_error is not None:
        _reject_perf_result(proc, f"Invalid structured winml perf output: {validation_error}")
        return None
    return result


def _resolve_op_tracing(
    cli_op_tracing: str | None, entry: ModelEntry, ep: str | None, device: str
) -> str | None:
    """Resolve the effective op-tracing level for one model run.

    - ``disabled`` (explicit): never trace, even if the model opts in.
    - ``basic``/``detail`` (explicit): use as-is.
    - unset (None): default to ``basic`` when the model's ``op_tracing_targets``
      includes the current ``<EP>_<device>`` target, otherwise no tracing.

    Auto-enable requires both a concrete ``--ep`` and ``--device`` to be set: the
    default ``--device auto`` is not resolved here and will not match a
    device-specific target such as ``QNNExecutionProvider_npu``.
    """
    if cli_op_tracing == "disabled":
        return None
    if cli_op_tracing in ("basic", "detail"):
        return cli_op_tracing
    key = op_tracing_target_key(ep, device)
    if key and key in entry.op_tracing_targets:
        return "basic"
    return None


def _copy_op_trace(proc: dict, output_path: Path, model_dir: Path, label: str = "") -> None:
    """Copy the perf JSON containing ``hw_monitor.ep_proof`` into ``model_dir``."""
    if proc.get("result") is None or not output_path.is_file():
        return
    dest_name = f"op_trace_{label}.json" if label else "op_trace.json"
    dest = model_dir / dest_name
    try:
        shutil.copyfile(output_path, dest)
        safe_print(f"    op-tracing: {dest}")
    except OSError as e:
        safe_print(f"    op-tracing: failed to copy {output_path} -> {dest}: {e}")


def _run_structured_perf(
    args: list[str],
    timeout: int,
    model_dir: Path | None,
    copy_op_trace: bool = False,
    op_trace_label: str = "",
) -> dict:
    """Run perf and load its JSON report without parsing console output."""
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="winml-perf-", dir=model_dir) as temp_dir:
        output_path = Path(temp_dir) / "result.json"
        proc = _run_subprocess(
            [*args, "--output", str(output_path), "--overwrite"],
            timeout,
        )
        proc["result"] = _load_perf_result(proc, output_path)
        if copy_op_trace and model_dir is not None:
            _copy_op_trace(proc, output_path, model_dir, op_trace_label)
        return proc


def _single_physical_dml_gpu_luid() -> str:
    """Resolve the sole physical GPU for an explicitly opted-in CI perf run."""
    from winml.modelkit.session import EPDeviceTarget, WinMLEPRegistry
    from winml.modelkit.sysinfo import enumerate_compute_adapters, get_ep_device_luid

    native_gpus = {
        adapter.luid: adapter
        for adapter in enumerate_compute_adapters()
        if adapter.device_type == "GPU"
    }
    if len(native_gpus) != 1:
        raise RuntimeError(f"DML CI pin requires exactly one DXCore GPU; found {list(native_gpus)}")
    luid, adapter = next(iter(native_gpus.items()))
    selected = WinMLEPRegistry.instance().auto_device(EPDeviceTarget(ep="dml", device="gpu"))
    advertised = {
        get_ep_device_luid(device.ort_handle)
        for device in selected.ep.devices
        if device.device_type == "GPU"
    }
    if luid not in advertised:
        raise RuntimeError(f"Physical GPU {luid} is not advertised by DML: {advertised}")
    safe_print(f"DML CI pin: {adapter.name} (LUID: {luid}); ORT LUIDs: {advertised}")
    return luid


def run_model(
    entry: ModelEntry,
    device: str,
    timeout: int,
    onnx_paths: dict[str, str] | None = None,
    ep: str | None = None,
    op_tracing: str | None = None,
    model_dir: Path | None = None,
    pin_single_dml_gpu: bool = False,
) -> dict:
    """Execute winml perf for one or more ONNX models. Returns merged result dict.

    When onnx_paths is provided, benchmarks each pre-built ONNX directly.
    Single model is the {"": path} case. Results are merged (structured perf
    reports under ``result``, worst exit code, concatenated stdout/stderr,
    summed elapsed). Multi-model structured results are keyed by sub-model label.

    When op_tracing is set, ``--op-tracing <level>`` is passed to winml perf. The
    structured perf output containing ``hw_monitor.ep_proof`` is copied into
    ``model_dir`` as ``op_trace.json`` (suffixed with the sub-model label for
    composite models).
    """
    if pin_single_dml_gpu and (
        device != "gpu" or _effective_ep(ep, device) != "DmlExecutionProvider"
    ):
        raise ValueError("--pin-single-dml-gpu requires --ep dml --device gpu")
    device_luid = _single_physical_dml_gpu_luid() if pin_single_dml_gpu else None
    trace = bool(op_tracing) and model_dir is not None

    if not onnx_paths:
        # No pre-built paths: fall back to HF model ID (single model only).
        # winml perf builds internally; the same --no-quant gating used by
        # _run_build must apply here so the EP sees the unquantized variant.
        precision = _resolve_precision(device, None, ep=ep)
        args = [
            *WINML_CLI,
            "perf",
            "-m",
            entry.hf_id,
            "--device",
            device,
        ]
        if precision:
            args += ["--precision", precision]
        if entry.task:
            args += ["--task", entry.task]
        if ep:
            args += ["--ep", ep]
        if _should_skip_winml_quant(ep, device):
            args += ["--no-quant"]
        args += ["--iterations", "10", "--warmup", "2"]
        if trace:
            args += ["--op-tracing", op_tracing]
        args += entry.perf_args
        if device_luid:
            args += ["--device-luid", device_luid]

        proc = _run_structured_perf(args, timeout, model_dir, copy_op_trace=trace)
        proc["device"] = device
        proc["timestamp"] = _utc_now()
        proc["error_summary"] = (
            ""
            if proc["exit_code"] == 0
            else proc.get("error_summary", "")
            if proc.get("error_summary")
            else f"timeout ({timeout}s)"
            if proc["timeout"]
            else f"exit code {proc['exit_code']}"
        )
        return proc

    # Run perf for each sub-model and merge results
    all_stdout: list[str] = []
    all_stderr: list[str] = []
    total_elapsed = 0.0
    worst_exit = 0
    any_timeout = False
    commands: list[str] = []
    perf_results: dict[str, dict] = {}

    for label, path in onnx_paths.items():
        if label:
            safe_print(f"    perf: {label}")

        args = [*WINML_CLI, "perf", "-m", path, "--device", device]
        if ep:
            args += ["--ep", ep]
        args += ["--iterations", "10", "--warmup", "2"]
        if trace:
            args += ["--op-tracing", op_tracing]
        args += entry.perf_args
        if device_luid:
            args += ["--device-luid", device_luid]

        proc = _run_structured_perf(
            args,
            timeout,
            model_dir,
            copy_op_trace=trace,
            op_trace_label=label,
        )
        perf_result = proc["result"]
        if perf_result is not None:
            perf_results[label] = perf_result
        if label:
            all_stdout.append(f"=== {label} ===\n{proc['stdout']}")
            all_stderr.append(f"=== {label} ===\n{proc['stderr']}")
        else:
            all_stdout.append(proc["stdout"])
            all_stderr.append(proc["stderr"])
        total_elapsed += proc["elapsed"]
        commands.append(proc["command"])
        if proc["exit_code"] != 0:
            worst_exit = proc["exit_code"]
        if proc["timeout"]:
            any_timeout = True

    return {
        "stdout": "\n".join(all_stdout),
        "stderr": "\n".join(all_stderr),
        "exit_code": worst_exit,
        "elapsed": round(total_elapsed, 1),
        "timeout": any_timeout,
        "command": commands[0] if len(commands) == 1 else " | ".join(commands),
        "device": device,
        "timestamp": _utc_now(),
        "result": (
            perf_results[""]
            if len(onnx_paths) == 1 and "" in perf_results
            else perf_results or None
        ),
        "error_summary": (
            ""
            if worst_exit == 0
            else f"timeout ({timeout}s)"
            if any_timeout
            else f"exit code {worst_exit}"
        ),
    }


# ---------------------------------------------------------------------------
# Accuracy phase helpers
# ---------------------------------------------------------------------------


def _parse_metric_from_stdout(stdout: str) -> dict | None:
    """Find the last valid JSON object with a 'value' key in stdout."""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "value" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _read_eval_output(output_path: Path) -> tuple[dict | None, dict | None]:
    """Return ``(metrics, dataset)`` dicts from a winml eval --output JSON file.

    ``winml eval`` writes the dataset config (with ``samples``) and the measured
    ``metrics`` map at the top level; the site grades accuracy from these, so the
    runner records both verbatim rather than collapsing to a single value.
    """
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None, None
    metrics = data.get("metrics")
    dataset = data.get("dataset")
    return (
        metrics if isinstance(metrics, dict) else None,
        dataset if isinstance(dataset, dict) else None,
    )


def _build_dataset(ds_config: dict, timeout: int) -> None:
    """If ds_config has a build_script, run it to build the dataset on disk.

    The dataset path is already set in ds_config["dataset"] (from the JSON
    registry).  This function only ensures the data exists on disk.
    """
    build_script = ds_config.get("build_script")
    if not build_script:
        return

    script_path = Path(build_script)
    cache_dir = Path(ds_config.get("dataset", EVAL_DATASETS_CACHE / script_path.stem)).expanduser()

    if (cache_dir / "dataset_info.json").exists():
        safe_print(f"    dataset: cached ({cache_dir})")
    else:
        safe_print(f"    dataset: building via {script_path.name} ...")
        proc = _run_subprocess(
            [sys.executable, str(script_path), "--output", str(cache_dir)],
            timeout,
        )
        if proc["exit_code"] != 0:
            safe_print(f"    dataset build FAILED (exit {proc['exit_code']})")
            for line in proc["stderr"].strip().splitlines()[-5:]:
                safe_print(f"      {line}")


def _run_winml_eval(
    entry: ModelEntry,
    device: str,
    timeout: int,
    ds_config: dict,
    model_dir: Path,
    onnx_paths: dict[str, str] | None = None,
    ep: str | None = None,
    recipe_config: Path | None = None,
    trust_remote_code: bool = False,
) -> dict:
    """Invoke winml eval for one model. Returns process result + parsed metrics.

    Two dataset sources:

    * ``recipe_config`` set — pass ``-c <config>`` so winml eval reads the
      dataset straight from the recipe's ``eval`` section (no explicit dataset
      flags). This is the recipe-driven path.
    * otherwise — build explicit ``--dataset``/``--split``/... flags from
      ``ds_config`` (the registry fallback path).

    The full ``metrics`` and ``dataset`` maps from the eval output are returned
    so the report site can grade accuracy against its baseline cache.
    """
    output_path = model_dir / "winml_eval_output.json"
    model_dir.mkdir(parents=True, exist_ok=True)

    # winml eval requires explicit device ('cpu'/'gpu'/'npu'); 'auto' is not accepted
    eval_device = "npu" if device == "auto" else device
    if onnx_paths:
        args = [
            *WINML_CLI,
            "eval",
            "--model-id",
            entry.hf_id,
            "--device",
            eval_device,
        ]
        # Single model uses {"": path}; composite uses {role: path, ...}.
        for label, path in onnx_paths.items():
            args += ["-m", f"{label}={path}" if label else path]
    else:
        args = [
            *WINML_CLI,
            "eval",
            "-m",
            entry.hf_id,
            "--device",
            eval_device,
        ]
    if entry.task:
        args += ["--task", entry.task]
    if ep:
        args += ["--ep", ep]

    if recipe_config is not None:
        # Recipe drives the dataset: winml eval reads the eval/dataset section
        # from the config. Do not add explicit dataset flags (the recipe wins).
        args += ["-c", str(recipe_config)]
        if trust_remote_code:
            args += ["--trust-remote-code"]
    else:
        # When ds_config is provided, pass explicit dataset args;
        # otherwise winml eval uses its built-in task defaults.
        if ds_config.get("dataset"):
            args += ["--dataset", ds_config["dataset"]]
        if ds_config.get("split"):
            args += ["--split", ds_config["split"]]
        args += ["--samples", str(ds_config.get("num_samples", _DEFAULT_SAMPLES))]
        if ds_config.get("dataset_config"):
            args += ["--dataset-name", ds_config["dataset_config"]]
        if ds_config.get("revision"):
            args += ["--dataset-revision", ds_config["revision"]]
        for k, v in ds_config.get("columns_mapping", {}).items():
            args += ["--column", f"{k}={v}"]
        if ds_config.get("label_mapping_file"):
            args += ["--label-mapping", ds_config["label_mapping_file"]]
        if ds_config.get("streaming"):
            args += ["--streaming"]
    args += ["--output", str(output_path), "--overwrite"]
    args += entry.eval_args

    proc = _run_subprocess(args, timeout)

    metrics: dict | None = None
    dataset: dict | None = None
    metric: dict | None = None
    if proc["exit_code"] == 0 and output_path.exists():
        metrics, dataset = _read_eval_output(output_path)
        # Best-effort single value for log lines; the site reads the full
        # metrics map by its own key, so a miss here is non-fatal.
        winml_key = ds_config.get("winml_metric_key") or ds_config.get("metric")
        if winml_key and metrics and winml_key in metrics:
            num_samples = (dataset or {}).get("samples", ds_config.get("num_samples"))
            metric = {
                "metric": winml_key,
                "value": float(metrics[winml_key]),
                "num_samples": num_samples,
            }

    # PASS requires a non-empty metrics map: a model that exits 0 but emits no
    # measured metrics ({}) is treated as FAIL, not PASS (an empty dict is
    # falsy here on purpose). The legacy PyTorch-baseline path parses a single
    # metric object instead and uses `is not None`; both mean "no metric => not
    # a pass".
    status = "PASS" if (proc["exit_code"] == 0 and metrics) else "FAIL"

    return {
        "status": status,
        "metric": metric,
        "metrics": metrics,
        "dataset": dataset,
        "exit_code": proc["exit_code"],
        "stdout": proc["stdout"],
        "stderr": proc["stderr"],
        "elapsed": proc["elapsed"],
        "timeout": proc["timeout"],
        "command": proc["command"],
    }


# ---------------------------------------------------------------------------
# Baseline cache
# ---------------------------------------------------------------------------


def _baseline_cache_key(hf_id: str, task: str, ds_config: dict) -> str:
    """Build a deterministic cache key from model id, task, and dataset params."""
    parts = [
        hf_id,
        task,
        ds_config.get("dataset", ""),
        ds_config.get("dataset_config", ""),
        ds_config.get("split", ""),
        str(ds_config.get("num_samples", _DEFAULT_SAMPLES)),
    ]
    return "|".join(parts)


def _load_baseline_cache() -> dict:
    """Load baseline cache from disk. Returns {} on any error."""
    try:
        return json.loads(BASELINE_CACHE_PATH.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}


def _save_baseline_cache(cache: dict) -> None:
    """Persist baseline cache to disk."""
    BASELINE_CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _lookup_baseline_cache(hf_id: str, task: str, ds_config: dict) -> dict | None:
    """Return cached baseline result dict, or None if not cached."""
    cache = _load_baseline_cache()
    key = _baseline_cache_key(hf_id, task, ds_config)
    entry = cache.get(key)
    if entry and isinstance(entry, dict) and entry.get("status") == "PASS":
        return entry
    return None


def _shorten_command(cmd: str) -> str:
    """Strip absolute paths from a command string for portable caching."""
    parts = cmd.split()
    shortened = []
    for p in parts:
        # Replace absolute python/script paths with just the filename
        if os.sep in p or (os.altsep and os.altsep in p):
            shortened.append(Path(p).name)
        else:
            shortened.append(p)
    return " ".join(shortened)


def _store_baseline_cache(hf_id: str, task: str, ds_config: dict, result: dict) -> None:
    """Store a successful baseline result in cache."""
    if result.get("status") != "PASS":
        return
    cache = _load_baseline_cache()
    key = _baseline_cache_key(hf_id, task, ds_config)
    cache[key] = {
        "status": result["status"],
        "metric": result["metric"],
        "elapsed": result["elapsed"],
        "command": _shorten_command(result.get("command", "")),
    }
    _save_baseline_cache(cache)


def _run_pytorch_baseline(entry: ModelEntry, device: str, timeout: int) -> dict:
    """Invoke run_pytorch_baseline.py for one model."""
    ds_config = get_dataset_config(entry.hf_id, entry.task) or {}
    args = [
        sys.executable,
        str(BASELINE_SCRIPT),
        "--model",
        entry.hf_id,
        "--task",
        entry.task,
        "--device",
        "cpu",  # baseline always on CPU for reproducibility
    ]
    args += ["--num-samples", str(ds_config.get("num_samples", _DEFAULT_SAMPLES))]
    if ds_config.get("dataset"):
        args += ["--dataset", ds_config["dataset"]]
    if ds_config.get("split"):
        args += ["--split", ds_config["split"]]
    if ds_config.get("dataset_config"):
        args += ["--dataset-config", ds_config["dataset_config"]]
    if ds_config.get("revision"):
        args += ["--dataset-revision", ds_config["revision"]]
    if ds_config.get("columns_mapping"):
        args += ["--columns-mapping", json.dumps(ds_config["columns_mapping"])]
    if ds_config.get("label_mapping_file"):
        args += ["--label-mapping-file", ds_config["label_mapping_file"]]
    winml_key = ds_config.get("winml_metric_key") or ds_config.get("metric")
    if winml_key:
        args += ["--winml-metric-key", winml_key]

    proc = _run_subprocess(args, timeout)
    metric = _parse_metric_from_stdout(proc["stdout"]) if proc["exit_code"] == 0 else None
    status = "PASS" if (proc["exit_code"] == 0 and metric is not None) else "FAIL"

    return {
        "status": status,
        "metric": metric,
        "exit_code": proc["exit_code"],
        "stderr": proc["stderr"],
        "elapsed": proc["elapsed"],
        "timeout": proc["timeout"],
        "command": proc["command"],
    }


def _run_update_baseline(entries: list[ModelEntry], args: argparse.Namespace) -> None:
    """Offline ``--update-baseline`` mode: refresh the PyTorch baseline cache.

    Runs the PyTorch baseline for each filtered model and stores the result in
    ``cache/baseline_cache.json`` (keyed by model/task/dataset/split/samples).
    The per-run accuracy phase no longer computes baselines inline; this mode is
    the independent, offline maintainer of the cache the report site grades
    against. Builds/perf/eval are not run here.
    """
    safe_print(f"Update baseline cache: {len(entries)} models -> {BASELINE_CACHE_PATH}")
    updated = 0
    failed = 0
    for i, entry in enumerate(entries, 1):
        label = f"{entry.hf_id} / {entry.task}" if entry.task else entry.hf_id
        ds_config = get_dataset_config(entry.hf_id, entry.task) or {}
        cached = _lookup_baseline_cache(entry.hf_id, entry.task, ds_config)
        if cached is not None and not args.retry_failed:
            safe_print(f"{_progress_prefix(i, len(entries))} {label}  (cached {cached['metric']})")
            continue

        safe_print(f"{_progress_prefix(i, len(entries))} {label}  running baseline ...")
        _build_dataset(ds_config, args.timeout)
        baseline = _run_pytorch_baseline(entry, args.device, args.timeout)
        if baseline["status"] == "PASS":
            _store_baseline_cache(entry.hf_id, entry.task, ds_config, baseline)
            updated += 1
            safe_print(f"    stored: {baseline['metric']}")
        else:
            failed += 1
            safe_print(f"    FAILED (exit {baseline.get('exit_code')})")
            if args.verbose:
                for line in (baseline.get("stderr", "") or "").strip().splitlines()[-10:]:
                    safe_print(f"      {line}")

    safe_print(f"\nBaseline cache updated: {updated} stored, {failed} failed")
    sys.exit(0 if failed == 0 else 1)


def _run_accuracy_phase(
    entry: ModelEntry,
    device: str,
    timeout: int,
    model_dir: Path,
    onnx_paths: dict[str, str] | None = None,
    ep: str | None = None,
    recipe_config: Path | None = None,
    trust_remote_code: bool = False,
) -> dict:
    """Run winml eval for one model and return the accuracy sub-section dict.

    Records measured facts only — the full ``metrics`` and ``dataset`` maps plus
    the winml-eval status. Grading against a PyTorch baseline (delta/verdict) is
    the report site's job; the runner no longer runs the baseline inline (use
    ``--update-baseline`` to refresh the offline baseline cache separately).

    When ``recipe_config`` is given the dataset comes from the recipe's ``eval``
    section; otherwise the registry's ``dataset_config`` (if any) supplies it.
    """
    ds_config = get_dataset_config(entry.hf_id, entry.task) or {}

    # Build local dataset if a build_script is configured (registry path only).
    if recipe_config is None:
        _build_dataset(ds_config, timeout)

    winml = _run_winml_eval(
        entry,
        device,
        timeout,
        ds_config,
        model_dir,
        onnx_paths,
        ep=ep,
        recipe_config=recipe_config,
        trust_remote_code=trust_remote_code,
    )

    return {
        "skipped": False,
        "skip_reason": None,
        "winml_eval_status": winml["status"],
        "winml_metric": winml["metric"],
        "metrics": winml.get("metrics"),
        "dataset": winml.get("dataset"),
        "winml_eval_exit_code": winml.get("exit_code"),
        "winml_eval_stdout": winml.get("stdout", ""),
        "winml_eval_stderr": winml.get("stderr", ""),
        "elapsed_winml": winml["elapsed"],
        "winml_eval_command": winml["command"],
    }


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def save_environment_info(path: Path) -> None:
    """Save environment metadata for reproducibility."""
    info = {
        "timestamp": _utc_now(),
        "platform": platform.platform(),
        "python_version": sys.version,
    }
    for pkg in ("onnxruntime", "torch", "transformers", "optimum"):
        try:
            mod = __import__(pkg)
            info[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[f"{pkg}_version"] = "not installed"

    # Git HEAD commit info
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%H%n%s%n%ai"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            lines = result.stdout.strip().splitlines()
            info["git_commit"] = lines[0] if lines else ""
            info["git_commit_message"] = lines[1] if len(lines) > 1 else ""
            info["git_commit_date"] = lines[2] if len(lines) > 2 else ""
    except subprocess.TimeoutExpired, FileNotFoundError:
        pass  # git not available or timed out; commit info stays empty

    # `winml sys --format json` captures hardware details (devices, EPs,
    # backends) that the lightweight package-version probes above miss.
    try:
        result = subprocess.run(
            [sys.executable, "-m", "winml", "sys", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            info["winml_sys"] = json.loads(result.stdout)
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError) as exc:
        logger.debug("winml sys skipped: %s", exc)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"


def _get_disk_free_gb() -> float:
    """Get free disk space in GB on the drive where HF cache lives."""
    anchor = HF_CACHE_DIR.anchor or Path.home().anchor
    return shutil.disk_usage(anchor).free / (1024**3)


def _needs_accuracy_backfill(existing: dict, eval_type: str) -> bool:
    """True when an existing result is missing accuracy that this run wants.

    A perf-only result (``accuracy is None``) is *incomplete* for an accuracy
    run, so ``--continue`` should top it up with accuracy instead of skipping —
    reusing the already-recorded perf rather than re-benchmarking it.

    - ``perf``            : never (accuracy is not wanted).
    - ``accuracy``        : always, when accuracy has not been recorded yet.
    - ``both``            : only when the recorded perf passed (a failed-perf
      job would have accuracy skipped as ``perf_failed``, not backfilled).
    """
    if eval_type not in ("both", "accuracy"):
        return False
    if existing.get("accuracy") is not None:
        return False
    if eval_type == "accuracy":
        return True
    return bool((existing.get("perf") or {}).get("passed"))


def _matches_hf_fetch_retry(existing: dict) -> bool:
    """Match supplemental HF fetch markers in a failed perf or accuracy phase.

    This signal is independent of the primary perf classification and coarse
    accuracy status, so the same result can match EXPORT_FAIL or FAIL as well
    as HF_FETCH_FAIL.
    """
    perf = existing.get("perf") or {}
    accuracy = existing.get("accuracy") or {}
    perf_failed = bool(perf) and not perf.get("passed")
    accuracy_failed = (
        bool(accuracy) and not accuracy.get("skipped") and accuracy_status(accuracy) != "PASS"
    )
    if not perf_failed and not accuracy_failed:
        return False

    output = "\n".join(
        value
        for value in (
            perf.get("stdout_output"),
            perf.get("stderr_output"),
            perf.get("raw_stdout"),
            perf.get("raw_stderr"),
            accuracy.get("winml_eval_stdout"),
            accuracy.get("winml_eval_stderr"),
        )
        if isinstance(value, str)
    )
    return matches_hf_fetch_retry(output)


def _should_skip_existing(existing: dict, retry_types: set[str] | None, eval_type: str) -> bool:
    """Return True if an existing eval_result should be skipped (not re-run).

    Used by both --list-json and the main eval loop to share continue/retry logic.
    """
    # Accuracy backfill takes priority over a plain skip: a perf-only result is
    # not "done" for an accuracy run, so we re-process it (accuracy only).
    if _needs_accuracy_backfill(existing, eval_type):
        return False

    if retry_types is None:
        return True  # --continue without --retry-failed: skip all existing

    perf = existing.get("perf") or {}
    acc = existing.get("accuracy")

    # Supplemental HF evidence can coexist with any primary perf classification
    # or accuracy status, and it also covers accuracy-phase fetches.
    if "HF_FETCH_FAIL" in retry_types and _matches_hf_fetch_retry(existing):
        return False

    # Check perf failure (only when perf ran)
    if eval_type != "accuracy" and not perf.get("passed"):
        cls = classify_result(existing) or "UNKNOWN"
        if not retry_types or cls in retry_types:
            return False  # Should retry

    # Check accuracy status (coarse, baseline-free)
    if acc is not None and not acc.get("skipped"):
        status = accuracy_status(acc)
        # Empty retry_types = "retry all non-PASS": a PASS accuracy is a completed
        # job and stays skipped (--retry-failed implies --continue for passers).
        if (status in retry_types) or (not retry_types and status != "PASS"):
            return False  # Should retry

    return True  # No retry criteria matched — skip


def model_result_dir(
    output_dir: Path, hf_id: str, task: str = "", precision: str | None = None
) -> Path:
    """Convert model ID + task (+ precision) to a results directory slug.

    Recipe runs evaluate multiple precision variants per (model, task), so the
    precision is part of the slug to keep each variant's eval_result.json
    separate (e.g. ``microsoft__resnet-50__image-classification__w8a16``).
    """
    slug = hf_id.replace("/", "__")
    if task:
        slug += f"__{task}"
    if precision:
        slug += f"__{precision}"
    return output_dir / "models" / slug


@dataclass
class EvalJob:
    """One unit of evaluation: a model entry paired with a build source.

    ``variant`` is the authored recipe variant to build (one per precision),
    or ``None`` for the fallback path that generates the build config with
    ``winml config``. ``fallback_precision`` pins the precision of a fallback
    (``variant is None``) job — used on NPU to expand a recipe-less model into
    one job per NPU quantization scheme (see :data:`_NPU_FALLBACK_PRECISIONS`);
    it stays ``None`` for the single default-precision fallback. Each job
    produces one ``eval_result.json``.

    ``precision_locked`` fixes the selected config precision for release jobs.
    Recipes keep their authored configuration; fallback builds pass a non-default
    label as a precision flag without applying legacy expansion/skip-quant policy.
    The label is not a measurement of the produced ONNX tensor dtypes.
    """

    entry: ModelEntry
    variant: RecipeVariant | None
    fallback_precision: str | None = None
    precision_locked: bool = False

    @property
    def precision(self) -> str | None:
        """Recipe precision, else pinned fallback, else the per-model precision.

        Falling back to ``entry.precision`` keeps the result-dir slug, display
        label, and recorded precision in sync with what ``_build_for_job``
        actually builds (it uses ``fallback_precision or entry.precision``) for
        a recipe-less job that carries an explicit per-model precision.
        """
        if self.variant is not None:
            return self.variant.precision
        return self.fallback_precision or self.entry.precision


def _model_sort_key(entry: ModelEntry) -> tuple[int, str]:
    """Sort P0-P3 models by priority, then case-insensitive model ID."""
    return (
        _PRIORITY_RANK.get(entry.priority.upper(), len(_PRIORITY_RANK)),
        entry.hf_id.casefold(),
    )


def _is_quantized_precision(precision: str) -> bool:
    """True if a recipe precision implies quantization.

    Off-NPU devices skip quantized recipe variants (see :func:`_build_jobs`).
    Delegates to winml's precision policy so the classification never drifts
    from the CLI (``fp16`` -> False, ``w8a16``/``w8a8`` -> True).
    """
    from winml.modelkit.config.precision import is_quantized_precision

    return is_quantized_precision(precision)


def _build_jobs(
    entries: list[ModelEntry],
    recipes_dir: Path | None,
    device: str,
    ep: str | None = None,
    *,
    release: bool = False,
) -> list[EvalJob]:
    """Expand entries into jobs. Recipes apply on every device; quant is NPU-only.

    With ``release=True``, create exactly one selected-config job per entry,
    including a single fallback for ``default``. This mode can use a quantized
    GPU recipe when the manifest selected it; legacy expansion is bypassed.

    Automatic EP/device axes are resolved through the runtime target policy
    before recipe lookup so target-specific directories always use concrete
    ``<ep>/<device>`` names.

    Recipes carry the accuracy eval/dataset config, so they are consulted
    regardless of device -- but quantized recipe variants (``w8a16``/``w8a8``)
    only make sense on an NPU running a quantizing EP. For each entry:

    * NPU + recipe variants on disk → one job per variant (``fp16`` + any
      quantized).
    * NPU + no recipe + no per-model precision → one fallback job per NPU
      quantization scheme (:data:`_NPU_FALLBACK_PRECISIONS`, i.e. ``w8a8`` +
      ``w8a16``). Skipped for skip-quant EPs (VitisAI), which build a single
      unquantized fallback -- otherwise both precisions collapse onto the same
      unquantized artifact (``_resolve_precision`` forces the flag off).
    * NPU + no recipe + explicit per-model precision → a single fallback job
      honoring that precision (``winml config``).
    * non-NPU (or a skip-quant EP) + non-quantized recipe variants → one job
      per such variant (quantized variants are dropped).
    * non-NPU (or a skip-quant EP) with no applicable recipe variant → a single
      ``winml config`` fallback job (``variant=None``).
    """
    resolved_ep, resolved_device = _resolve_eval_target(ep, device)
    npu = resolved_device == "npu"
    # Skip-quant EPs (VitisAI) are evaluated on the unquantized model: the
    # fallback path forces --no-quant, so the NPU multi-precision expansion
    # would produce duplicate artifacts under distinct precision slugs, and an
    # authored quantized recipe would hand the EP a QDQ graph its compiler is
    # not expected to consume.  Both are suppressed.
    skip_quant = _should_skip_winml_quant(resolved_ep, resolved_device)
    expand_npu_quant = npu and not skip_quant
    jobs: list[EvalJob] = []
    for entry in entries:
        variants = (
            discover_recipe_variants(
                recipes_dir,
                entry.hf_id,
                entry.task,
                ep=resolved_ep,
                device=resolved_device,
            )
            if recipes_dir is not None
            else []
        )
        if release:
            matching = next(
                (variant for variant in variants if variant.precision == entry.precision), None
            )
            jobs.append(EvalJob(entry, matching, precision_locked=True))
            continue
        if not npu or skip_quant:
            # Off-NPU and skip-quant EPs still use recipes for their eval
            # config, but drop quantized variants -- quantization here is only
            # for NPU EPs that consume a winml-quantized model.
            variants = [v for v in variants if not _is_quantized_precision(v.precision)]
        if variants:
            jobs.extend(EvalJob(entry, variant) for variant in variants)
        elif expand_npu_quant and entry.precision is None:
            # NPU without a recipe: build both NPU quantization precisions. An
            # explicit per-model precision (e.g. fp16) skips this and is honored
            # by the single-fallback branch below via _resolve_precision.
            jobs.extend(
                EvalJob(entry, None, fallback_precision=prec) for prec in _NPU_FALLBACK_PRECISIONS
            )
        else:
            jobs.append(EvalJob(entry, None))
    return sorted(
        jobs,
        key=lambda job: _model_sort_key(job.entry),
    )


def _build_for_job(
    job: EvalJob, args: argparse.Namespace, model_dir: Path
) -> tuple[dict, Path | None, bool]:
    """Build a job's model, returning ``(build_result, recipe_meta, trust)``.

    Shared by the normal perf/accuracy path and the accuracy-backfill path: an
    authored recipe is built with ``winml build -c`` when the job has a variant,
    otherwise the ``winml config`` fallback is used. ``recipe_meta`` is the
    eval/dataset config for ``winml eval -c`` (None for the fallback) and
    ``trust`` is whether the recipe's dataset needs ``--trust-remote-code``.
    Release checks compare declared case/recipe labels, not the loaded recipe's
    quantization config or the ONNX artifact's dtypes. Recipes are not converted
    to match a label: preserving their configuration preserves the historical case.
    """
    if job.variant is not None:
        build_result = _run_recipe_build(
            job.entry, job.variant, args.timeout, model_dir, ep=args.ep
        )
        recipe_meta = build_result.get("meta_config")
        trust = _needs_trust_remote_code(recipe_meta)
    else:
        # Fallback: winml config. A fallback job may pin an NPU precision
        # (w8a8/w8a16); otherwise the per-model precision (if any) applies.
        explicit_precision = job.fallback_precision or job.entry.precision
        build_result = _run_build(
            job.entry,
            args.device,
            explicit_precision
            if job.precision_locked
            else _resolve_precision(args.device, explicit_precision, ep=args.ep),
            args.timeout,
            model_dir,
            ep=args.ep,
            **({"honor_precision": True} if job.precision_locked else {}),
        )
        recipe_meta = None
        trust = False
    if (
        job.precision_locked
        and job.precision is not None
        and build_result["success"]
        and build_result.get("precision") != job.precision
    ):
        raise ValueError(
            f"Release precision mismatch for {job.entry.hf_id}/{job.entry.task}: "
            f"requested {job.precision}, built {build_result.get('precision')}"
        )
    return build_result, recipe_meta, trust


def _merge_backfill_result(
    existing: dict, accuracy_result: dict | None, precision: str | None
) -> dict:
    """Splice a freshly-run accuracy into an existing result.

    The recorded perf section is preserved verbatim (it already ran and passed);
    ``accuracy_result`` has the same shape :func:`build_eval_result` stores, so
    it is spliced in directly.

    ``precision`` is what the backfill's rebuild reported and always replaces the
    recorded value -- including when it is None (a skip-quant/unquantized build),
    since leaving the old value would let a stale declared precision keep
    claiming an artifact that was never built.
    """
    result = dict(existing)
    result["accuracy"] = accuracy_result
    if precision is None:
        result.pop("precision", None)
    else:
        result["precision"] = precision
    eval_types = result.get("eval_types_run") or []
    if "accuracy" not in eval_types:
        result["eval_types_run"] = [*eval_types, "accuracy"]
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="E2E evaluation runner — unified perf + accuracy")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path(__file__).parent / "testsets" / "models_all.json",
        help="Model registry JSON (default: scripts/e2e_eval/testsets/models_all.json)",
    )
    parser.add_argument("--hf-model", help="Single model (overrides registry)")
    parser.add_argument("--output-dir", type=Path, help="Output directory")
    parser.add_argument(
        "--recipes-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "examples" / "recipes",
        help=(
            "Directory of authored recipe configs (default: examples/recipes). "
            "Each model with a recipe for its task is built per precision variant "
            "via `winml build -c`; models without one fall back to `winml config`."
        ),
    )
    parser.add_argument(
        "--no-recipes",
        action="store_true",
        help="Ignore examples/recipes and build every model via winml config.",
    )
    parser.add_argument(
        "--copy-recipes-from",
        nargs=2,
        metavar=("EP", "DEVICE"),
        help=(
            "Before evaluation, copy missing recipe configs from each model's "
            "<EP>/<DEVICE> directory into the target --ep/--device directory. "
            "Existing target configs are never overwritten."
        ),
    )
    parser.add_argument(
        "--eval-type",
        choices=["perf", "accuracy", "both"],
        default="perf",
        help=(
            "Evaluation signals to run (default: perf). "
            "both: winml perf runs first; winml eval runs only when perf passes. "
            "Delta/verdict grading (vs the PyTorch baseline) is done by the report site."
        ),
    )
    parser.add_argument("--task", help="Filter by HF task")
    parser.add_argument(
        "--priority",
        nargs="+",
        choices=["P0", "P1", "P2", "P3"],
        default=["P0", "P1", "P2", "P3"],
        metavar="{P0,P1,P2,P3}",
        help=("Filter by priority. Pass one or more, e.g. --priority P0 P1. Default: P0 P1 P2 P3."),
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Evaluate the fixed release manifest at each model's selected target precision.",
    )
    parser.add_argument("--model-type", help="Filter by model_type")
    parser.add_argument("--group", help="Filter by group")
    parser.add_argument("--device", default="auto", help="Target device (default: auto)")
    parser.add_argument("--ep", default=None, help="Execution provider (e.g. qnn, dml, ov)")
    parser.add_argument(
        "--pin-single-dml-gpu",
        action="store_true",
        help=(
            "CI workaround for RDP duplicate adapters: pin perf to the sole DXCore GPU. "
            "Requires --ep dml --device gpu --eval-type perf."
        ),
    )
    parser.add_argument(
        "--update-baseline",
        dest="update_baseline",
        action="store_true",
        help=(
            "Offline mode: run the PyTorch baseline for the filtered models and "
            "store the results in the baseline cache (cache/baseline_cache.json), "
            "then exit. Does not build/perf/eval. The report site reads this cache "
            "to grade accuracy deltas; run this when baselines need refreshing."
        ),
    )
    parser.add_argument(
        "--op-tracing",
        dest="op_tracing",
        choices=["basic", "detail", "disabled"],
        default=None,
        help=(
            "Operator-level profiling in winml perf (requires onnxruntime-qnn). "
            "'basic'/'detail' force the tracing level; 'disabled' turns it off even "
            "for models that opt in via 'op_tracing_targets'. When omitted, tracing "
            "defaults to 'basic' for a model whose 'op_tracing_targets' includes the "
            "current <EP>_<device> target (e.g. QNNExecutionProvider_npu) — this "
            "auto-enable requires both --ep and --device to be set explicitly "
            "(the default --device auto does not match). The resulting perf JSON, "
            "including its embedded op trace, is copied into each model's output "
            "folder as op_trace.json."
        ),
    )
    parser.add_argument(
        "--build-only",
        dest="build_only",
        action="store_true",
        help=(
            "Build-only mode: run config + build with --no-compile and write each "
            "stage's ONNX (export/optimize/quantize) to the output dir. No execution "
            "provider required; perf/accuracy are skipped. When --ep/--device are "
            "omitted, builds once per EP in the build-only matrix "
            "(qnn/openvino/mlas/dml/vitisai) into <model_dir>/<ep>_<device>/ subdirs. "
            "Identical export.onnx is deduped into <model_dir>/_shared/."
        ),
    )
    # --- Build-only feed upload (Azure Artifacts Universal Packages) ---
    parser.add_argument(
        "--upload",
        dest="upload",
        action="store_true",
        help=(
            "Build-only only: as each EP/device combo is built, publish that combo "
            "to an Azure Artifacts feed as its own Universal Package version and "
            "delete it locally to bound disk usage (peak disk ~= one combo). Auth "
            "via 'az login' (no PAT)."
        ),
    )
    parser.add_argument(
        "--feed",
        default="Modelkit",
        help="Azure Artifacts feed name for --upload (default: Modelkit)",
    )
    parser.add_argument(
        "--feed-org",
        default="https://dev.azure.com/microsoft",
        help="Azure DevOps org URL for --upload (default: https://dev.azure.com/microsoft)",
    )
    parser.add_argument(
        "--feed-project",
        default="windows.ai.toolkit",
        help="Azure DevOps project for the project-scoped feed (default: windows.ai.toolkit)",
    )
    parser.add_argument(
        "--package-name",
        default="winml-cli-models",
        help="Universal Package name for --upload (default: winml-cli-models)",
    )
    parser.add_argument(
        "--run-stamp",
        dest="run_stamp",
        default=None,
        help=(
            "Batch stamp used as the feed version prefix "
            "(<stamp>-<ep>-<device>-<model-slug>). "
            "Defaults to today's date (YYYYMMDD). Pass the SAME stamp with "
            "--continue to resume an interrupted batch."
        ),
    )
    parser.add_argument(
        "--keep-local",
        dest="keep_local",
        action="store_true",
        help=(
            "With --upload, do NOT delete local combo dirs after any outcome "
            "(uploaded / failed / timed-out / build-failed). For debugging."
        ),
    )
    parser.add_argument(
        "--upload-skip-existing",
        dest="upload_skip_existing",
        action="store_true",
        help=(
            "With --upload: treat a 'version already exists' publish conflict as "
            "success (and delete the local copy) instead of a failure. This does "
            "NOT skip the build. To skip rebuilding already-uploaded combos "
            "entirely, use --continue. Recommended on any --continue resume: a "
            "previously timed-out upload may have already committed server-side, "
            "so the retry hits a 409 that should count as done, not failed."
        ),
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="Per-subprocess timeout in seconds (default: 600)"
    )
    parser.add_argument(
        "--hf-download-stall-timeout",
        type=int,
        default=_DEFAULT_HF_DOWNLOAD_STALL_TIMEOUT,
        help=(
            "Hugging Face download inactivity timeout in seconds; active download "
            "time is excluded and --timeout restarts after download completion "
            f"(default: {_DEFAULT_HF_DOWNLOAD_STALL_TIMEOUT})"
        ),
    )
    parser.add_argument(
        "--clean-cache",
        dest="clean_cache",
        nargs="*",
        metavar="TARGET",
        choices=list(_CACHE_CLEAN_TARGETS),
        help=(
            "After each job, delete selected caches. TARGET can be one or more of "
            "winml, huggingface, others (others = VitisAI cache + temp/cwd leaked "
            "scratch files). Use --clean-cache with no TARGET to keep legacy behavior "
            "and clear all."
        ),
    )
    parser.add_argument("--list", action="store_true", help="List filtered models and exit")
    parser.add_argument(
        "--list-json",
        type=Path,
        metavar="PATH",
        help="Write filtered model list as JSON to PATH and exit (for pipeline orchestration)",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help=(
            "Suppress the final console tally. Per-job eval_result.json files are "
            "always written; the report HTML is generated by the site scripts."
        ),
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument(
        "--raw-output",
        action="store_true",
        help="Keep raw subprocess output in eval_result.json without sanitization",
    )
    parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help=(
            "Skip jobs that already have an eval_result.json. Exception: with "
            "--eval-type accuracy/both, a perf-only result (accuracy not yet run) "
            "is topped up with accuracy, reusing its cached perf instead of "
            "re-benchmarking."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        nargs="*",
        type=str.upper,
        choices=_RETRY_FAILED_TYPES,
        metavar="TYPE",
        help=(
            "Re-run jobs whose recorded status matches one of the given types. "
            "Valid values are the primary perf failure classifications "
            "(EXPORT_FAIL, ANALYZER_BLOCK, OPT_FAIL, COMPILE_FAIL, RUNTIME_FAIL, "
            "HF_FETCH_FAIL, ENVIRONMENT, TIMEOUT, UNKNOWN) and the accuracy status "
            "FAIL (e.g. --retry-failed HF_FETCH_FAIL ENVIRONMENT). "
            "Retry criteria can overlap: HF_FETCH_FAIL also independently matches "
            "failed perf or accuracy logs containing WinError 10060, a Hugging Face "
            "connection failure, or a failed Hugging Face HEAD request, even when "
            "the primary perf classification is another type or accuracy is FAIL. "
            "Use without args to retry ALL non-PASS jobs. "
            "Implies --continue for passing jobs."
        ),
    )
    args = parser.parse_args()
    if args.release:
        conflict_names = (
            "priority",
            "hf_model",
            "registry",
            "task",
            "group",
            "model_type",
            "build_only",
            "update_baseline",
        )
        explicit_args = parser.parse_args(
            namespace=argparse.Namespace(**dict.fromkeys(conflict_names))
        )
        conflicts = [
            f"--{name.replace('_', '-')}"
            for name in conflict_names
            if getattr(explicit_args, name) is not None
        ]
        if conflicts:
            parser.error(f"--release cannot be combined with {', '.join(conflicts)}")
    if args.pin_single_dml_gpu and (
        args.device != "gpu"
        or args.eval_type != "perf"
        or args.build_only
        or args.update_baseline
        or _effective_ep(args.ep, args.device) != "DmlExecutionProvider"
    ):
        parser.error(
            "--pin-single-dml-gpu requires --ep dml --device gpu --eval-type perf "
            "(not build/baseline-only)"
        )
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run E2E evaluation pipeline."""
    global _HF_DOWNLOAD_STALL_TIMEOUT

    args = parse_args()
    if args.hf_download_stall_timeout <= 0:
        raise ValueError("--hf-download-stall-timeout must be positive")
    _HF_DOWNLOAD_STALL_TIMEOUT = float(args.hf_download_stall_timeout)
    clean_cache_targets = _resolve_clean_cache_targets(args.clean_cache)
    args.clean_cache_targets = clean_cache_targets

    if not (
        args.list or args.list_json or args.update_baseline or args.build_only
    ) and not _is_eval_target_available(args.ep, args.device):
        return

    # 1. Load registry
    release_mode = args.release
    if release_mode:
        args.ep, args.device = _resolve_eval_target(args.ep, args.device)
        entries, args.release_target = load_release_registry(
            _RELEASE_MANIFEST,
            load_registry(args.registry),
            ep=args.ep,
            device=args.device,
            output_dir=args.output_dir,
        )
        safe_print(f"Release: {_RELEASE_MANIFEST} | Target: {args.release_target}")
    elif args.hf_model:
        # Try to find the model in the registry (preserves dataset_config, etc.)
        matched_entry: ModelEntry | None = None
        try:
            registry_entries = load_registry(args.registry)
            for e in registry_entries:
                if e.hf_id == args.hf_model and (not args.task or e.task == args.task):
                    matched_entry = e
                    break
            # Fallback: match by hf_id only if task-specific match not found
            if matched_entry is None:
                for e in registry_entries:
                    if e.hf_id == args.hf_model:
                        matched_entry = e
                        break
        except Exception as e:
            safe_print(f"  [registry] Optional enrichment skipped: {e}")
        if matched_entry is not None:
            # Override task if explicitly provided on CLI
            if args.task and args.task != matched_entry.task:
                matched_entry = ModelEntry(
                    hf_id=matched_entry.hf_id,
                    task=args.task,
                    model_type=matched_entry.model_type,
                    group=matched_entry.group,
                    priority=matched_entry.priority,
                    dataset_config=matched_entry.dataset_config,
                )
            entries = [matched_entry]
        else:
            entries = [make_adhoc_entry(args.hf_model, args.task)]
    else:
        entries = load_registry(args.registry)
        entries = filter_registry(
            entries,
            task=args.task,
            priority=args.priority,
            model_type=args.model_type,
            group=args.group,
        )

    if not entries:
        safe_print("No models matched the filters.")
        sys.exit(1)
    entries.sort(key=_model_sort_key)

    # Register dataset configs from registry entries as fallback
    register_from_registry(entries)

    # --list mode
    if args.list:
        safe_print(f"Registry: {len(entries)} models  (eval-type: {args.eval_type})")
        for e in entries:
            ds = get_dataset_config(e.hf_id, e.task)
            skip_acc = "" if args.eval_type == "perf" else "  [task_default]" if ds is None else ""
            precision_label = f"  [precision={e.precision or 'default'}]" if release_mode else ""
            safe_print(
                f"  [{e.priority}] {e.hf_id} / {e.task}  ({e.model_type}, {e.group}){precision_label}{skip_acc}"
            )
        sys.exit(0)

    # --list-json mode: write machine-readable JSON and exit
    if args.list_json:
        # --continue / --retry-failed: filter out already-evaluated models
        if args.continue_run or args.retry_failed is not None:
            output_dir = args.output_dir or Path(f"eval_results/{date.today().isoformat()}")
            retry_types: set[str] | None = None
            if args.retry_failed is not None:
                args.continue_run = True
                retry_types = {t.upper() for t in args.retry_failed} if args.retry_failed else set()

            filtered: list[ModelEntry] = []
            skipped_count = 0
            for e in entries:
                result_path = (
                    model_result_dir(
                        output_dir, e.hf_id, e.task, e.precision if release_mode else None
                    )
                    / "eval_result.json"
                )
                if args.continue_run and result_path.exists():
                    try:
                        existing = load_result_json(result_path)
                        if _should_skip_existing(existing, retry_types, args.eval_type):
                            skipped_count += 1
                            continue
                    except (OSError, json.JSONDecodeError, KeyError) as exc:
                        safe_print(
                            f"  [continue] Corrupt result file {result_path}: {exc} — re-evaluating"
                        )
                filtered.append(e)
            if skipped_count:
                safe_print(
                    f"--continue: skipped {skipped_count} already-evaluated models "
                    f"(output_dir: {output_dir})"
                )
            entries = filtered

        model_list = [
            {
                "hf_id": e.hf_id,
                "task": e.task,
                "model_type": e.model_type,
                "group": e.group,
                "priority": e.priority,
                **(
                    {"precision": e.precision, "release_target": args.release_target}
                    if release_mode
                    else {}
                ),
            }
            for e in entries
        ]
        args.list_json.parent.mkdir(parents=True, exist_ok=True)
        args.list_json.write_text(json.dumps(model_list, indent=2), encoding="utf-8")
        safe_print(f"Wrote {len(model_list)} models to {args.list_json}")
        sys.exit(0)

    # Update-baseline mode: refresh the offline PyTorch baseline cache and exit.
    if args.update_baseline:
        _run_update_baseline(entries, args)
        return

    # Build-only mode: generate export+optimize+quantize artifacts only (no EP).
    # Loops the EP matrix unless --ep/--device pinned. Skips perf/accuracy.
    if args.build_only:
        _run_build_only(entries, args)
        return

    # 2. Setup output directory
    output_dir = args.output_dir or Path(f"eval_results/{date.today().isoformat()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_environment_info(output_dir / "environment.json")

    # eval_types_run reflects what actually runs for each job:
    #   "perf"     → winml perf only
    #   "accuracy" → winml eval only (perf skipped)
    #   "both"     → winml perf first; winml eval only when perf passes
    eval_types_run = (
        ["accuracy"]
        if args.eval_type == "accuracy"
        else ["perf", "accuracy"]
        if args.eval_type == "both"
        else ["perf"]
    )

    # --retry-failed implies --continue for passing models
    retry_types: set[str] | None = None
    if args.retry_failed is not None:
        args.continue_run = True
        retry_types = {t.upper() for t in args.retry_failed} if args.retry_failed else set()

    # Expand entries into jobs. Recipes drive the build on every device (they
    # carry the eval/dataset config), but quantized variants are NPU-only: on
    # NPU a model builds one job per recipe precision variant (or, recipe-less
    # with no per-model precision, one per NPU quantization scheme -- w8a8 +
    # w8a16); off-NPU builds only the non-quantized recipe variants, else a
    # single winml-config fallback (variant=None).
    recipes_dir = None if args.no_recipes else args.recipes_dir
    if args.copy_recipes_from:
        if recipes_dir is None:
            parser_error = "--copy-recipes-from cannot be used with --no-recipes"
            raise ValueError(parser_error)
        _validate_recipe_copy_target(args.ep, args.device)
        source_ep, source_device = args.copy_recipes_from
        copied_count = 0
        for entry in entries:
            copied = copy_recipe_target(
                recipes_dir,
                entry.hf_id,
                source_ep,
                source_device,
                args.ep,
                args.device,
            )
            copied_count += len(copied)
            for path in copied:
                safe_print(f"  [recipe] Copied: {path}")
        safe_print(
            f"Recipe copy: {copied_count} configs from {source_ep}/{source_device} "
            f"to {args.ep}/{args.device}"
        )
    jobs = _build_jobs(entries, recipes_dir, args.device, ep=args.ep, release=release_mode)
    total_jobs = len(jobs)

    safe_print(f"E2E Evaluation: {len(entries)} models -> {total_jobs} jobs -> {output_dir}")
    ep_label = args.ep or "auto"
    safe_print(
        f"Device: {args.device} | EP: {ep_label} | Timeout: {args.timeout}s | Eval: {args.eval_type}"
    )
    safe_print(f"Disk free: {_get_disk_free_gb():.1f} GB")
    if release_mode:
        safe_print(
            "Release jobs: one precision per model from the manifest; matching recipe or winml config fallback"
        )
    elif recipes_dir is not None and args.device == "npu":
        safe_print(
            f"Recipes: {recipes_dir}  "
            f"(NPU; winml config {'+'.join(_NPU_FALLBACK_PRECISIONS)} fallback when a model has none)"
        )
    elif recipes_dir is not None:
        safe_print(
            f"Recipes: {recipes_dir}  "
            f"(non-NPU '{args.device}'; non-quantized variants only, winml config fallback)"
        )
    else:
        safe_print("Recipes: disabled (winml config for all builds)")
    if clean_cache_targets:
        safe_print(f"Cache cleanup: ON ({', '.join(sorted(clean_cache_targets))})")
        # Sweep any stray scratch models left in the cwd by a prior interrupted
        # run so a resumed run does not start from an already-polluted root.
        if "others" in clean_cache_targets:
            _clean_stray_cwd_artifacts(Path.cwd())
    if retry_types is not None:
        if retry_types:
            safe_print(f"Retry mode: {', '.join(sorted(retry_types))}")
        else:
            safe_print("Retry mode: ALL non-PASS jobs")
    elif args.continue_run:
        safe_print("Continue mode: skipping jobs with existing eval_result.json")

    # 3. Run evaluation
    results: list[dict] = []
    skipped = 0
    run_start = time.perf_counter()
    interrupted = False
    resolved_ep = _effective_ep(args.ep, args.device)
    timeout_skip_rules = _load_timeout_skip_rules()
    if timeout_skip_rules:
        normalized_resolved_ep = _normalize_skip_ep(resolved_ep)
        if normalized_resolved_ep:
            applicable_rules = sum(
                1
                for rule in timeout_skip_rules
                if not rule.get("ep") or rule.get("ep") == normalized_resolved_ep
            )
            safe_print(
                f"Timeout skip list: {len(timeout_skip_rules)} rules loaded "
                f"({applicable_rules} applicable for EP={resolved_ep})"
            )
        else:
            safe_print(f"Timeout skip list: {len(timeout_skip_rules)} rules loaded")

    for i, job in enumerate(jobs, 1):
        entry = job.entry
        precision = job.precision
        # What the build reports it applied; stays None until the build phase runs
        # (and for a job whose build applies no precision at all).
        recorded_precision: str | None = None
        prec_tag = f" [{precision}]" if precision else ""
        base_label = f"{entry.hf_id} / {entry.task}" if entry.task else entry.hf_id
        label = f"{base_label}{prec_tag}"
        model_dir = model_result_dir(output_dir, entry.hf_id, entry.task, precision)
        result_path = model_dir / "eval_result.json"

        # Timeout skip list: skip known-timeout models and write a TIMEOUT result
        timeout_rule = _find_timeout_skip_rule(
            timeout_skip_rules,
            entry.hf_id,
            entry.task or "",
            resolved_ep,
            precision,
        )
        if timeout_rule is not None:
            reason = timeout_rule.get("reason") or "timeout"
            safe_print(f"\n{_progress_prefix(i, total_jobs)} {label}  (SKIP - TIMEOUT: {reason})")
            model_dir.mkdir(parents=True, exist_ok=True)
            timeout_result = build_eval_result(
                entry=entry,
                perf_proc={
                    "stdout": "",
                    "stderr": f"Skipped: known timeout model. Reason: {reason}",
                    "exit_code": -1,
                    "elapsed": 0,
                    "timeout": True,
                    "command": "skipped",
                },
                device=args.device,
                eval_types_run=eval_types_run,
                accuracy_result=None,
                ep=args.ep,
                precision=precision,
            )
            write_result_json(timeout_result, result_path)
            results.append(timeout_result)
            skipped += 1
            continue

        # --continue / --retry-failed: check existing eval_result.json
        backfill_existing: dict | None = None
        if args.continue_run and result_path.exists():
            try:
                existing = load_result_json(result_path)

                if _should_skip_existing(existing, retry_types, args.eval_type):
                    results.append(existing)
                    skipped += 1
                    perf = existing.get("perf") or {}
                    acc = existing.get("accuracy")
                    perf_cls = classify_result(existing) or "UNKNOWN"
                    perf_tag = "PASS" if perf.get("passed") else f"FAIL/{perf_cls}"
                    acc_tag = f"  acc={accuracy_status(acc)}" if acc is not None else ""
                    safe_print(
                        f"\n{_progress_prefix(i, total_jobs)} {label}  "
                        f"(SKIP - {perf_tag}{acc_tag}, cached)"
                    )
                    continue

                if _needs_accuracy_backfill(existing, args.eval_type):
                    # Perf already recorded (and passed); only (re)build + run
                    # accuracy, then merge it into the existing result.
                    backfill_existing = existing
                    safe_print(
                        f"\n{_progress_prefix(i, total_jobs)} {label}  "
                        "(BACKFILL accuracy - perf cached)"
                    )
                else:
                    retry_label = classify_result(existing) or (
                        accuracy_status(existing.get("accuracy"))
                        if existing.get("accuracy")
                        else "?"
                    )
                    safe_print(
                        f"\n{_progress_prefix(i, total_jobs)} {label}  (RETRY - was {retry_label})"
                    )
            except json.JSONDecodeError, KeyError:
                pass  # Corrupted result file — re-run

        if backfill_existing is None:
            safe_print(
                f"\n{_progress_prefix(i, total_jobs)} {label}  ({entry.priority}, {entry.group})"
            )

        try:
            perf_proc: dict | None = None
            accuracy_result: dict | None = None
            op_tracing = _resolve_op_tracing(args.op_tracing, entry, args.ep, args.device)

            # Build phase: an authored recipe (winml build -c) when one exists
            # for this precision, else the winml-config fallback. Both return
            # {success, onnx_paths, stage, proc}; build is shared by perf + eval.
            build_result, recipe_meta, trust = _build_for_job(job, args, model_dir)

            # Record what the build applied, never what the job declared: a
            # fallback job with no pinned precision still builds at the device
            # default (NPU -> w8a16), while a skip-quant EP drops even an explicit
            # per-model precision. The declared value stays in the dir slug/label.
            recorded_precision = build_result.get("precision")

            onnx_paths = build_result["onnx_paths"] if build_result["success"] else {}
            onnx_size = _compute_onnx_size(onnx_paths)

            if backfill_existing is not None:
                # Accuracy backfill: perf was already recorded (and passed), so
                # skip run_model and only (re)build + run accuracy. A build that
                # now fails records a skipped accuracy without touching perf.
                if not build_result["success"]:
                    accuracy_result = {"skipped": True, "skip_reason": "build_failed"}
                else:
                    accuracy_result = _run_accuracy_phase(
                        entry,
                        args.device,
                        args.timeout,
                        model_dir,
                        onnx_paths,
                        ep=args.ep,
                        recipe_config=recipe_meta,
                        trust_remote_code=trust,
                    )
            elif not build_result["success"]:
                # Build failed — synthesize failed result for downstream phases
                fail_proc = build_result["proc"]
                fail_proc["device"] = args.device
                fail_proc["timestamp"] = _utc_now()
                fail_proc["error_summary"] = f"build_{build_result['stage']}_failed"

                if args.eval_type != "accuracy":
                    perf_proc = fail_proc
                if args.eval_type != "perf":
                    accuracy_result = {"skipped": True, "skip_reason": "build_failed"}
            elif args.eval_type == "accuracy":
                accuracy_result = _run_accuracy_phase(
                    entry,
                    args.device,
                    args.timeout,
                    model_dir,
                    onnx_paths,
                    ep=args.ep,
                    recipe_config=recipe_meta,
                    trust_remote_code=trust,
                )
            elif args.eval_type == "perf":
                perf_proc = run_model(
                    entry,
                    args.device,
                    args.timeout,
                    onnx_paths,
                    ep=args.ep,
                    op_tracing=op_tracing,
                    model_dir=model_dir,
                    pin_single_dml_gpu=args.pin_single_dml_gpu,
                )
            else:
                # "both": perf runs first; accuracy only when perf passes.
                perf_proc = run_model(
                    entry,
                    args.device,
                    args.timeout,
                    onnx_paths,
                    ep=args.ep,
                    op_tracing=op_tracing,
                    model_dir=model_dir,
                )
                if perf_proc["exit_code"] != 0:
                    accuracy_result = {"skipped": True, "skip_reason": "perf_failed"}
                else:
                    accuracy_result = _run_accuracy_phase(
                        entry,
                        args.device,
                        args.timeout,
                        model_dir,
                        onnx_paths,
                        ep=args.ep,
                        recipe_config=recipe_meta,
                        trust_remote_code=trust,
                    )

        except KeyboardInterrupt:
            safe_print("\n\n[Ctrl+C] Interrupted — writing results for completed jobs...")
            interrupted = True
            break

        if backfill_existing is not None:
            result = _merge_backfill_result(backfill_existing, accuracy_result, recorded_precision)
        else:
            result = build_eval_result(
                entry,
                perf_proc,
                args.device,
                eval_types_run,
                accuracy_result,
                ep=args.ep,
                onnx_size_bytes=onnx_size,
                sanitize_fn=None if args.raw_output else _sanitize_output,
                precision=recorded_precision,
            )
        results.append(result)

        # Write eval_result.json immediately (crash-safe, facts only)
        write_result_json(result, result_path)

        # Print status line (coarse accuracy status; the site grades delta/verdict)
        acc_tag = ""
        if accuracy_result is not None:
            if accuracy_result.get("skipped"):
                acc_tag = f"  acc=SKIP/{accuracy_result['skip_reason']}"
            else:
                acc_tag = f"  acc={accuracy_status(accuracy_result)}"

        if backfill_existing is not None:
            # Perf was reused from the cached result; report the backfilled acc.
            safe_print(f"  [BACKFILL]{acc_tag}")
        elif perf_proc is not None:
            perf_passed = perf_proc["exit_code"] == 0
            perf_cls = classify_result(result) or "UNKNOWN"
            perf_tag = "PASS" if perf_passed else f"FAIL ({perf_cls})"
            safe_print(f"  [{perf_tag}] {result['perf']['elapsed']}s{acc_tag}")
            if args.verbose and not perf_passed:
                combined = (perf_proc["stdout"] + perf_proc["stderr"]).strip()
                for line in combined.splitlines()[-10:]:
                    safe_print(f"    {line}")
        else:
            safe_print(f"  [acc only]{acc_tag}")

        if clean_cache_targets:
            if "others" in clean_cache_targets:
                _clean_stray_cwd_artifacts(Path.cwd())
            _clear_disk_caches(clean_cache_targets)

    run_duration = time.perf_counter() - run_start

    if not results:
        safe_print("\nNo results to report.")
        sys.exit(1)

    # 4. Final tally. Per-job eval_result.json files are already written; the
    #    perf + accuracy reports are rendered by the ModelKitArtifacts-site
    #    scripts from those files (delta/verdict graded there against the
    #    baseline cache). The runner only prints a coarse console summary.
    classify_results(results)

    perf_results = [r for r in results if r.get("perf") is not None]
    perf_pass = sum(1 for r in perf_results if (r.get("perf") or {}).get("passed"))
    acc_results = [
        r
        for r in results
        if r.get("accuracy") is not None and not (r.get("accuracy") or {}).get("skipped")
    ]
    acc_pass = sum(1 for r in acc_results if accuracy_status(r.get("accuracy")) == "PASS")

    if not args.no_report:
        safe_print(f"\nResults saved to: {output_dir}  ({run_duration:.1f}s, {len(results)} jobs)")
        if perf_results:
            rate = perf_pass / len(perf_results) * 100
            safe_print(f"Perf pass: {perf_pass}/{len(perf_results)} ({rate:.1f}%)")
        if acc_results:
            arate = acc_pass / len(acc_results) * 100
            safe_print(
                f"Accuracy eval pass: {acc_pass}/{len(acc_results)} ({arate:.1f}%)  "
                "(metric measured; delta/verdict graded by the report site)"
            )
        if skipped:
            safe_print(f"  ({skipped} cached from previous run)")
        if interrupted:
            safe_print(f"  (interrupted — {total_jobs - len(results)} jobs not evaluated)")

    all_perf_pass = all((r.get("perf") or {}).get("passed", False) for r in perf_results)
    all_acc_pass = all(accuracy_status(r.get("accuracy")) == "PASS" for r in acc_results)

    sys.exit(0 if not interrupted and all_perf_pass and all_acc_pass else 1)


if __name__ == "__main__":
    main()
