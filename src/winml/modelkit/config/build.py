# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""WinML Build Configuration - Dataclass and Generation.

This module provides:
- WinMLBuildConfig: Combined config dataclass for WinML pipeline
- generate_build_config(): Backward-compatible dispatcher
- generate_hf_build_config(): Config from HuggingFace model (Scenarios A/B/C)
- generate_onnx_build_config(): Config from pre-exported ONNX (Scenario D)

Configuration Hierarchy:
    WinMLBuildConfig (Top-level aggregator)
    ├── loader: WinMLLoaderConfig       # from modelkit/loader/config.py
    ├── export: WinMLExportConfig       # from modelkit/export/config.py
    ├── optim: WinMLOptimizationConfig  # from modelkit/optim/config.py
    ├── quant: WinMLQuantizationConfig  # from modelkit/quant/config.py
    ├── compile: WinMLCompileConfig     # from modelkit/compiler/configs.py
    └── eval: WinMLEvaluationConfig     # from modelkit/eval/config.py

Design Principles (P1 FUNDAMENTAL):
- CALLS existing APIs from loader/, export/, models/hf/
- Does NOT reimplement their logic
- Only NEW logic is assembly and submodule specialization
- NO HARDCODED VALUES - all shapes from parameters, all defaults from dataclasses

Usage:
    from winml.modelkit.config import WinMLBuildConfig, generate_build_config

    # Auto-generate complete config
    config = generate_build_config("microsoft/resnet-50")

    # Use dataclass directly
    config = WinMLBuildConfig()

    # From dictionary
    config = WinMLBuildConfig.from_dict({
        "loader": {"task": "image-classification"}
    })
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

from ..compiler import EPConfig, WinMLCompileConfig
from ..export.config import (
    InputTensorSpec,
    OutputTensorSpec,
    WinMLExportConfig,
    _resolve_export_config_from_specs,
)
from ..export.policy import export_policy_targets_for_request, resolve_export_compatibility
from ..loader.config import WinMLLoaderConfig, resolve_loader_config
from ..optim.config import WinMLOptimizationConfig
from ..quant.config import WinMLQuantizationConfig
from ..utils import constants, normalize_ep_name
from ..utils.config_utils import merge_config


# NOTE: WinMLEvaluationConfig is imported lazily to avoid pulling
# eval/__init__.py which imports heavy deps (torch, sklearn, etc.).
# NOTE: MODEL_BUILD_CONFIGS is imported lazily inside generate_build_config()
# to avoid circular import: config -> models.hf -> config


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch
    from torch import nn

    from ..eval.config import WinMLEvaluationConfig  # noqa: TC004
    from ..utils.constants import RuntimeBackend
    from .precision import PrecisionPolicy

ExportPolicyTargetRequest = tuple[str | None, str | None]

__all__ = [
    "WinMLBuildConfig",
    "generate_build_config",
    "generate_hf_build_config",
    "generate_onnx_build_config",
    "resolve_quant_compile_config",
]

logger = logging.getLogger(__name__)


# =============================================================================
# WINML BUILD CONFIG DATACLASS
# =============================================================================


@dataclass
class WinMLBuildConfig:
    """Combined configuration for WinML model pipeline.

    Attributes:
        loader: Loader configuration (task, model_class, user_script)
        export: Export configuration
        optim: Optimization configuration
        quant: Quantization configuration
        compile: Compilation configuration
        convert: Optional ONNX-to-MLIR export configuration for the build CLI
        eval: Evaluation configuration
        is_cgc: Whether the build uses CGC compatibility optimization policy

    Example:
        from winml.modelkit.config import WinMLBuildConfig
        from ..optim import WinMLOptimizationConfig

        # Default config
        config = WinMLBuildConfig()

        # With explicit optim
        config = WinMLBuildConfig(
            optim=WinMLOptimizationConfig(
                gelu_fusion=True,
                matmul_add_fusion=True,
            ),
        )

        # With loader config for explicit model class
        config = WinMLBuildConfig.from_dict({
            "loader": {
                "task": "feature-extraction",
                "model_class": "CLIPTextModelWithProjection"
            }
        })
    """

    loader: WinMLLoaderConfig = field(default_factory=WinMLLoaderConfig)
    export: WinMLExportConfig | None = field(default_factory=WinMLExportConfig)
    optim: WinMLOptimizationConfig = field(default_factory=WinMLOptimizationConfig)
    quant: WinMLQuantizationConfig | None = field(default_factory=WinMLQuantizationConfig)
    compile: WinMLCompileConfig | None = field(default_factory=WinMLCompileConfig)
    eval: WinMLEvaluationConfig | None = None
    auto: bool = True
    # Skip ORT optimization. Pre-quantized inputs also clear ``quant``.
    skip_optimize: bool = False
    convert: WinMLExportConfig | None = None
    is_cgc: bool = False

    def __post_init__(self) -> None:
        # Lazy import: inject into module globals so typing.get_type_hints()
        # can resolve the eval field annotation (used by merge_config).
        from ..eval.config import WinMLEvaluationConfig

        globals().setdefault("WinMLEvaluationConfig", WinMLEvaluationConfig)

    @classmethod
    def from_dict(cls, config_dict: dict) -> WinMLBuildConfig:
        """Create config from nested dictionary."""
        from ..eval.config import WinMLEvaluationConfig

        loader_data = config_dict.get("loader", {})
        export_data = config_dict.get("export", {})
        quant_data = config_dict.get("quant")
        compile_data = config_dict.get("compile")
        convert_data = config_dict.get("convert")
        eval_data = config_dict.get("eval")
        eval_cfg = None
        if eval_data is not None:
            eval_cfg = WinMLEvaluationConfig.from_dict(eval_data)
        return cls(
            loader=WinMLLoaderConfig.from_dict(loader_data),
            export=(WinMLExportConfig.from_dict(export_data) if export_data is not None else None),
            optim=WinMLOptimizationConfig.from_dict(config_dict.get("optim", {})),
            quant=(
                WinMLQuantizationConfig.from_dict(quant_data) if quant_data is not None else None
            ),
            compile=(
                WinMLCompileConfig.from_dict(compile_data) if compile_data is not None else None
            ),
            eval=eval_cfg,
            auto=config_dict.get("auto", True),
            skip_optimize=config_dict.get("skip_optimize", False),
            convert=(
                WinMLExportConfig.from_dict(convert_data) if convert_data is not None else None
            ),
            is_cgc=config_dict.get("is_cgc", False),
        )

    def to_dict(self) -> dict:
        """Convert config to nested dictionary."""
        result: dict = {}
        if not self.auto:
            result["auto"] = False
        if self.skip_optimize:
            result["skip_optimize"] = True
        if self.is_cgc:
            result["is_cgc"] = True
        result.update(
            {
                "export": self.export.to_dict() if self.export is not None else None,
                "optim": self.optim.to_dict(),
                "quant": self.quant.to_dict() if self.quant is not None else None,
                "compile": self.compile.to_dict() if self.compile is not None else None,
            }
        )
        # Only include loader if it has non-default values
        loader_dict = self.loader.to_dict()
        if loader_dict:
            result["loader"] = loader_dict
        if self.eval is not None:
            result["eval"] = self.eval.to_dict()
        if self.convert is not None:
            result["convert"] = self.convert.to_dict()
        return result

    def validate(self) -> None:
        """Validate config completeness for a build pipeline.

        Checks that all required sections and fields are set. Collects ALL
        validation errors before raising, so the user sees every problem at once.

        Build types:
            - HF build (export is not None): requires loader.task, quant.task,
              quant.model_id when quant is enabled
            - ONNX build (export is None): relaxed — loader.task and quant
              fields are optional since the ONNX model is pre-exported

        Raises:
            ValueError: If one or more validation checks fail. The message
                lists every failure found.
        """
        errors: list[str] = []
        is_onnx_build = self.export is None

        # 1. Loader/export requirements differ by build type
        is_submodule = bool(self.loader and self.loader.module_path)
        if not is_submodule and not is_onnx_build and (not self.loader or not self.loader.task):
            errors.append("loader.task is required for full model builds")
        # export=None is valid for ONNX builds

        # 2. optim config always required (runtime callers may pass None despite the type)
        if self.optim is None:
            errors.append("optim config is required")  # type: ignore[unreachable]

        # 3. quant validation (when present)
        # Exceptions: ONNX builds (export=None) don't need quant.task/model_id
        # because the ONNX model is pre-exported. Submodule builds (module_path
        # set) use RandomDataset which only needs the ONNX model_path.
        # Algorithms that skip calibration (fp16, rtn, dynamic) also don't
        # need task/model_id since they don't generate calibration datasets.
        if self.quant is not None:
            needs_calibration = self.quant.mode == "static"
            needs_quant_ids = not is_onnx_build and not is_submodule and needs_calibration
            if needs_quant_ids and not self.quant.task:
                errors.append("quant.task is required when quant is enabled for HF builds")
            if needs_quant_ids and not self.quant.model_id:
                errors.append("quant.model_id is required when quant is enabled for HF builds")

        # 4. compile validation (when present)
        if self.compile is not None and (
            not self.compile.ep_config or not self.compile.ep_config.provider
        ):
            errors.append("compile.ep_config.provider is required when compile is enabled")

        if self.convert is not None and self.convert.target != "cgir":
            errors.append("convert.target must be 'cgir'")

        if errors:
            raise ValueError("Invalid WinMLBuildConfig:\n" + "\n".join(f"  - {e}" for e in errors))

    def generate_cache_key(self) -> str:
        """Generate deterministic cache key for caching pipeline outputs."""
        components = self.to_dict()
        components.pop("auto", None)
        # Compiler logging does not affect the generated artifacts.
        if components["compile"] is not None:
            components["compile"].pop("verbose", None)
        json_str = json.dumps(components, sort_keys=True)
        return hashlib.sha256(json_str.encode()).hexdigest()[:16]


BuildConfigOverride = WinMLBuildConfig | dict[str, Any]


# =============================================================================
# SUBMODULE INFO DATACLASS
# =============================================================================


class SubmoduleClassNotFoundError(LookupError):
    """Raised when no submodule matches the requested class name.

    Attributes:
        class_name: The class name that was requested.
        available_classes: Sorted list of submodule class names actually
            present (and executed) in the traced model — used by callers to
            render "did you mean…?" suggestions.
    """

    def __init__(self, class_name: str, available_classes: list[str]) -> None:
        self.class_name = class_name
        self.available_classes = available_classes
        super().__init__(f"No submodule with class '{class_name}' found")


@dataclass
class SubmoduleInfo:
    """Info about a discovered submodule from torchinfo.

    All fields are derived from torchinfo's LayerInfo during summary() trace.
    No hardcoded values — shapes and dtypes come from the actual forward pass.

    Attributes:
        class_name: Module class name (e.g., "Conv2d", "ResNetConvLayer")
        module_path: Full dotted path matching named_modules()
        input_shapes: Shape of each input tensor (e.g., [[1,16,64], [1,16,64]])
        output_shapes: Shape of each output tensor (e.g., [[1,16,64]])
        input_dtypes: Dtype of each input tensor (e.g., ["float32", "float32"])
        output_dtypes: Dtype of each output tensor (e.g., ["float32"])
        input_names: Forward-arg names for each input (e.g., ["hidden_state"]
            or ["pixel_values"]). Empty when hook capture didn't run; callers
            then fall back to generic ``input_{i}`` names.
    """

    class_name: str
    module_path: str
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]
    input_dtypes: list[str]
    output_dtypes: list[str]
    input_names: list[str] = field(default_factory=list)


# =============================================================================
# DEVICE / PRECISION POLICY (shared by HF and ONNX paths)
# =============================================================================
def _resolve_policy_target(device: str, ep: str | None) -> tuple[str, str | None]:
    """Resolve an unpinned auto device to its validated EP/device binding."""
    requested_device = device.lower()
    if requested_device != "auto" or ep is not None:
        return requested_device, ep

    from ..ep_path import EP_CATALOG
    from ..session import (
        EP_DEVICE_SPECS,
        DeviceNotFound,
        EPDeviceTarget,
        UnknownListingPick,
        WinMLEPNotDiscovered,
        WinMLEPRegistrationFailed,
        WinMLEPRegistry,
        auto_detect_device,
    )

    detected_device = auto_detect_device()
    if detected_device == "auto":
        return detected_device, None

    registry = WinMLEPRegistry.instance()
    available_eps = registry.available_eps()
    detection_error: RuntimeError | None = None
    for spec in EP_DEVICE_SPECS:
        policy_devices = constants.EP_SUPPORTED_DEVICES[spec.ep]
        if (
            spec.device != detected_device
            or detected_device not in policy_devices
            or spec.ep not in available_eps
        ):
            continue
        try:
            if not EP_CATALOG.is_compatible(spec.ep, spec.device):
                continue
        except RuntimeError as e:
            detection_error = e
            logger.debug("Hardware compatibility probe failed for %s: %s", spec.ep, e)
            continue
        target = EPDeviceTarget(ep=spec.ep, device=detected_device)
        try:
            registry.auto_device(target)
        except (
            DeviceNotFound,
            WinMLEPNotDiscovered,
            WinMLEPRegistrationFailed,
            UnknownListingPick,
        ):
            continue
        return target.device, target.ep
    if detection_error is not None:
        raise ValueError(
            f"Hardware detection failed while resolving build target: {detection_error}"
        ) from detection_error
    raise ValueError(
        f"No build-compatible EP/device pair is available for automatic {detected_device!r} "
        "selection."
    )


def _apply_target_policy(
    config: WinMLBuildConfig,
    *,
    device: str,
    precision: str,
    ep: str | None,
    backend: RuntimeBackend | None = None,
) -> None:
    """Apply resolved device/precision policy to quant and compile sections."""
    from ..sysinfo.hardware import get_available_devices
    from .precision import (
        extract_weight_bits,
        is_weight_only_precision,
        resolve_precision,
    )

    requested_device = device.lower()
    available_devices = get_available_devices()
    resolved_device, resolved_ep = _resolve_policy_target(device, ep)
    logger.info(
        "Device resolved: %s (available: %s)",
        resolved_device,
        ", ".join(available_devices),
    )

    policy = resolve_precision(
        device=requested_device if ep is not None else resolved_device,
        precision=precision,
        ep=resolved_ep,
        available_devices=available_devices,
        task=config.loader.task,
        backend=backend,
    )

    # Mutate quant in place so calibration identity fields stamped by
    # _assemble_config survive policy resolution.
    if policy.skip_quantization:
        # Same operation --no-quant performs. Checked first: the policy carries
        # no precision choice in this case, so the branches below do not apply.
        config.quant = None
    elif policy.weight_type is not None and policy.activation_type is not None:
        if config.quant is None:
            config.quant = WinMLQuantizationConfig()
        config.quant.mode = "static"
        config.quant.weight_type = policy.weight_type
        config.quant.activation_type = policy.activation_type
    elif policy.precision == "fp16":
        if config.quant is None:
            config.quant = WinMLQuantizationConfig()
        config.quant.mode = "fp16"
    elif policy.precision and is_weight_only_precision(policy.precision):
        if config.quant is None:
            config.quant = WinMLQuantizationConfig()
        config.quant.mode = "rtn"
        config.quant.rtn_bits = extract_weight_bits(policy.precision)
    else:
        config.quant = None

    # Store resolved precision for multi-pass expansion.
    config.precision = policy.precision  # type: ignore[attr-defined]

    if policy.compile_provider is not None:
        config.compile = WinMLCompileConfig.for_provider(
            cast("constants.EPNameOrAlias", policy.compile_provider),
            device=policy.device,
        )
    else:
        from ..session import default_ep_for_device, ep_short_or_none

        canonical = resolved_ep or default_ep_for_device(resolved_device)
        provider = ep_short_or_none(canonical) if canonical is not None else None
        config.compile = WinMLCompileConfig.for_provider(
            cast("constants.EPNameOrAlias | None", provider),
            device=resolved_device,
        )


def _is_explicit_export_policy_target(*, device: str | None, ep: str | None) -> bool:
    """Return whether the request named a specific EP/device export target."""
    return (ep is not None and ep.lower() != "auto") or (
        device is not None and device.lower() != "auto"
    )


def apply_export_compatibility_policy(
    config: WinMLBuildConfig | Sequence[WinMLBuildConfig],
    *,
    device: str | None = "auto",
    ep: str | None = None,
) -> None:
    """Populate export compatibility when the config has an export stage."""
    export_policy_targets = export_policy_targets_for_request(
        ep=ep,
        device=device,
        target_was_explicit=_is_explicit_export_policy_target(device=device, ep=ep),
    )
    configs = (config,) if isinstance(config, WinMLBuildConfig) else config
    for cfg in configs:
        if cfg.export is None:
            continue
        if cfg.export.compatibility:
            continue
        cfg.export.compatibility = resolve_export_compatibility(export_policy_targets)


def resolve_quant_compile_config(
    *,
    device: str = "auto",
    precision: str = "auto",
    ep: str | None = None,
    task: str | None = None,
    backend: RuntimeBackend | None = None,
) -> tuple[WinMLQuantizationConfig | None, WinMLCompileConfig | None]:
    """Resolve quantization and compilation config from device/precision policy.

    Detects hardware and resolves optimal precision. Returns the appropriate
    quant and compile configs as a tuple. The caller decides how to use them
    (e.g., whether to skip stages based on model state).

    Args:
        device: Target device ("auto", "npu", "gpu", "cpu").
        precision: Target precision ("auto", "fp32", "fp16", "int8",
            "int16", or "w{x}a{y}" e.g. "w8a16").
        ep: Explicit execution provider override.
        task: Model task (used for precision heuristics, e.g., LLM on GPU).
        backend: Runtime backend used to resolve default precision and compilation.

    Returns:
        Tuple of (quant_config, compile_config). Either may be None when the
        policy does not require that stage (e.g., CPU with fp32).
    """
    from ..sysinfo.hardware import get_available_devices

    return _resolve_quant_compile_config(
        device=device,
        precision=precision,
        ep=ep,
        task=task,
        backend=backend,
        available_devices=get_available_devices(),
    )


def _resolve_quant_compile_config(
    *,
    device: str,
    precision: str,
    ep: str | None,
    task: str | None,
    backend: RuntimeBackend | None,
    available_devices: list[str],
) -> tuple[WinMLQuantizationConfig | None, WinMLCompileConfig | None]:
    """Use the same hardware snapshot for the initial and saved targets."""
    from .precision import resolve_precision

    requested_device = device.lower()
    resolved_device, resolved_ep = _resolve_policy_target(device, ep)
    logger.info(
        "Device resolved: %s (available: %s)",
        resolved_device,
        ", ".join(available_devices),
    )

    policy = resolve_precision(
        device=requested_device if ep is not None else resolved_device,
        precision=precision,
        ep=resolved_ep,
        available_devices=available_devices,
        task=task,
        backend=backend,
    )

    if policy.device == "auto":
        return None, None

    compile_config = WinMLCompileConfig.for_provider(
        cast("constants.EPNameOrAlias | None", policy.compile_provider), device=policy.device
    )
    return _quant_config_for_policy(policy), compile_config


def _quant_config_for_policy(policy: PrecisionPolicy) -> WinMLQuantizationConfig | None:
    """Build the quantization stage independently of provider discovery and compilation."""
    from .precision import extract_weight_bits, is_weight_only_precision

    if policy.skip_quantization:
        return None
    if policy.weight_type is not None and policy.activation_type is not None:
        return WinMLQuantizationConfig(
            weight_type=policy.weight_type, activation_type=policy.activation_type
        )
    if policy.precision == "fp16":
        return WinMLQuantizationConfig(mode="fp16")
    if is_weight_only_precision(policy.precision):
        return WinMLQuantizationConfig(mode="rtn", rtn_bits=extract_weight_bits(policy.precision))
    return None


# =============================================================================
# GENERATE ONNX BUILD CONFIG (Scenario D)
# =============================================================================


def _apply_cgc_config(
    config: WinMLBuildConfig, *, backend: RuntimeBackend | None, ep: str | None
) -> None:
    """Populate CGC optimization and conversion stages and disable compilation."""
    if backend == "cgc" or normalize_ep_name(ep) == "WinMLCGExecutionProvider":
        config.is_cgc = True
        config.skip_optimize = False
        config.auto = False
        config.optim = WinMLOptimizationConfig.for_cgc()
        config.compile = None
    if backend == "cgc" and config.convert is None:
        config.convert = WinMLExportConfig(target="cgir")


def _compile_target(config: WinMLCompileConfig | None) -> tuple[str | None, str]:
    """A resolved binding takes precedence over the flat provider and device."""
    if config is None:
        return None, "auto"
    if config.ep_device is not None:
        return normalize_ep_name(config.ep_device.ep), config.ep_device.device
    return normalize_ep_name(config.ep_config.provider), config.ep_config.device


def generate_onnx_build_config(
    onnx_path: str | Path,
    *,
    task: str | None = None,
    device: str | None = None,
    precision: str | None = None,
    ep: str | None = None,
    override: BuildConfigOverride | None = None,
    no_compile: bool = False,
    backend: RuntimeBackend | None = None,
    policy_overrides_config: bool = False,
) -> WinMLBuildConfig:
    """Generate build config for a pre-exported ONNX model (Scenario D).

    Skips loader resolution, export, and registry lookup. Assembles a minimal
    config with ``export=None``, auto-detects whether the model is already
    quantized, and applies device/precision policy.

    Args:
        onnx_path: Path to the pre-exported ONNX file.
        task: Optional task name (e.g., "image-classification").
        device: Target device ("auto", "npu", "gpu", "cpu").
        precision: Target precision ("auto", "fp32", "fp16", "int8",
            "int16", or "w{x}a{y}" e.g. "w8a16").
        ep: Explicit execution provider override.
        override: Partial WinMLBuildConfig to merge on top of auto-detected.
        policy_overrides_config: Give supplied target values precedence over
            conflicting fields in a sparse override. None leaves a choice unset,
            while "auto" explicitly requests automatic selection. By default
            the override takes precedence.
        no_compile: If True, drop the compile stage (compile=None) regardless
            of device/precision policy or override. Applied last so it always wins.

    Returns:
        WinMLBuildConfig with export=None and device/precision applied.
    """
    from ..onnx import is_compiled_onnx, is_quantized_onnx

    precision_supplied = precision is not None
    if precision is None:
        precision = "auto"

    onnx_path_resolved = Path(onnx_path)
    if not onnx_path_resolved.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {onnx_path_resolved}. "
            f"Provide a valid path to an existing ONNX file."
        )

    # Start with full pipeline config
    config = WinMLBuildConfig(
        loader=WinMLLoaderConfig(task=task),
        export=None,  # sentinel: already ONNX
        optim=WinMLOptimizationConfig(),
    )

    # Detect model state and apply resolved configs accordingly
    # Priority: compiled > quantized > raw (default)
    compiled = is_compiled_onnx(onnx_path_resolved)
    quantized = False
    available_devices: list[str] = []
    preserve_target = policy_overrides_config and (device is not None or ep is not None)
    if policy_overrides_config and isinstance(override, WinMLBuildConfig):
        # Keep typed sections until their runtime-only fields have been captured.
        override = override.to_dict() | {"quant": override.quant, "compile": override.compile}
    if compiled:
        # Skip all stages — quant=None, compile=None
        config.quant = None
        config.compile = None
        logger.info("Compiled model (EPContext) detected")
    else:
        # Resolve quant + compile from device/precision policy
        from ..sysinfo.hardware import get_available_devices

        # Complete a partially specified target before probing the host. An
        # explicit saved device can be valid for a different deployment host.
        saved = override.get("compile") if isinstance(override, dict) else None
        if preserve_target and saved is not None and (device is None or ep is None):
            fields = _compile_override_fields(saved)
            saved_ep = normalize_ep_name(
                cast("constants.EPNameOrAlias | None", fields.get("execution_provider"))
            )
            saved_device = fields.get("device", "auto")
            if ep is not None:
                selected = normalize_ep_name(cast("constants.EPNameOrAlias", ep))
                supported = constants.EP_SUPPORTED_DEVICES.get(selected, ())
                if saved_ep in (None, selected) and saved_device in supported:
                    device = saved_device
            elif (
                device is not None
                and saved_ep is not None
                and saved_device in ("auto", device.lower())
                and device.lower() in constants.EP_SUPPORTED_DEVICES.get(saved_ep, ())
            ):
                ep = saved_ep
        available_devices = get_available_devices()
        resolved_quant, resolved_compile = _resolve_quant_compile_config(
            available_devices=available_devices,
            device=device if device is not None else "auto",
            precision=precision,
            ep=ep,
            task=task,
            backend=backend,
        )

        quantized = is_quantized_onnx(onnx_path_resolved)
        if quantized:
            # Skip optimize+quantize, compile with resolved policy.
            config.quant = None
            config.skip_optimize = True
            config.compile = resolved_compile
            logger.info("Quantized model (QDQ) detected")
        else:
            # Raw/optimized: apply full resolved policy
            config.quant = resolved_quant
            config.compile = resolved_compile

    # Preserve sparse tuning options and explicit null stages.
    if override:
        quant_override = override.get("quant") if isinstance(override, dict) else override.quant
        if isinstance(quant_override, WinMLQuantizationConfig):
            quant_override = vars(quant_override)
            if isinstance(override, dict):
                override = {**override, "quant": quant_override}
        if isinstance(override, dict):
            override = _deserialize_sparse_build_override(override)
            override.pop("export", None)
            if policy_overrides_config and compiled:
                override.pop("compile", None)
            if "compile" in override:
                original_target = _compile_target(config.compile)
                compile_override = override.pop("compile")
                config = _merge_compile_override(
                    config,
                    compile_override,
                    preserve_target=preserve_target,
                    bind_auto_device=True,
                )
                provider, target_device = _compile_target(config.compile)
                # A provider without an offline compiler still determines automatic precision.
                if config.compile is None and compile_override is not None and not preserve_target:
                    fields = _compile_override_fields(compile_override)
                    provider = normalize_ep_name(fields.get("execution_provider"))
                    target_device = fields.get("device", "auto")
                binding = config.compile.ep_device if config.compile else None
                update_quant = (
                    not compiled
                    and not quantized
                    and precision.lower() == "auto"
                    and (provider, target_device) != original_target
                )
                # A saved binding bypasses device resolution in the compiler. Resolve
                # it even for fixed precision and already quantized models. Flat
                # targets can still resolve on the destination host at compile time.
                if provider in constants.EP_SUPPORTED_DEVICES and (
                    update_quant or (binding is not None and target_device == "auto")
                ):
                    from .precision import resolve_precision

                    # With no compatible local hardware use the offline EP default.
                    compatible = not set(available_devices).isdisjoint(
                        constants.EP_SUPPORTED_DEVICES[provider]
                    )
                    policy = resolve_precision(
                        device=target_device,
                        ep=provider,
                        precision=precision,
                        available_devices=available_devices if compatible else None,
                        task=task,
                        backend=backend,
                    )
                    target_device = policy.device
                    if update_quant:
                        config.quant = _quant_config_for_policy(policy)
                if config.compile is not None and binding is not None:
                    config.compile.ep_device = replace(binding, device=target_device)
                    settings = config.compile.ep_config
                    settings.provider = cast("constants.EPAlias", binding.ep)
                    settings.device = target_device
                    if "device_type" in settings.provider_options:
                        settings.provider_options = {
                            **settings.provider_options,
                            "device_type": target_device.upper(),
                        }
            if policy_overrides_config:
                if quantized:
                    override.pop("skip_optimize", None)
                precision_fields = {"mode", "weight_type", "activation_type", "rtn_bits"}
                # Only an explicit target can suppress a tuning-only quant section.
                tuning_only = isinstance(quant_override, dict) and precision_fields.isdisjoint(
                    quant_override
                )
                if (
                    compiled
                    or quantized
                    or (
                        config.quant is None
                        and (precision_supplied or (preserve_target and tuning_only))
                    )
                ):
                    override.pop("quant", None)
                elif precision_supplied and isinstance(override.get("quant"), dict):
                    for key in precision_fields:
                        override["quant"].pop(key, None)
        config = merge_config(config, override)
        if config.compile is not None:
            # QAIRT only targets QNN HTP, including when the device was auto-detected.
            provider, target_device = _compile_target(config.compile)
            settings = config.compile.ep_config
            if policy_overrides_config and not provider:
                # Tuning cannot create a compiler on a target without one.
                config.compile = None
            elif provider != "QNNExecutionProvider" or target_device not in ("npu", "auto"):
                settings.qnn_sdk_root = None
                if settings.compiler == "qairt":
                    settings.compiler = EPConfig.compiler
        # A live calibration reader is not a JSON field. Keep its identity even
        # when the merge constructed a quant section from scratch.
        if config.quant is not None and isinstance(quant_override, dict):
            reader = quant_override.get("calibration_data")
            if callable(getattr(reader, "get_next", None)):
                config.quant.calibration_data = reader
        # Preserve export=None sentinel for ONNX builds.
        # merge_config may reconstruct a default WinMLExportConfig from the
        # override's default field, but ONNX builds use export=None to signal
        # "already exported, skip export stage".
        config.export = None

    _apply_cgc_config(config, backend=backend, ep=ep)

    # no_compile overrides policy and override — applied last so it always wins
    if no_compile:
        config.compile = None

    return config


# =============================================================================
# GENERATE HF BUILD CONFIG (Scenarios A/B/C)
# =============================================================================


def _patch_input_tensors(
    resolved: list[InputTensorSpec] | None,
    patches: list[InputTensorSpec],
) -> list[InputTensorSpec]:
    """Patch user ``--input-specs`` onto auto-resolved input tensors by name.

    Mirrors the ``export`` command: for a name that matches an auto-resolved
    tensor, only the fields the user explicitly set (dtype/shape/value_range)
    are overwritten, so unspecified fields keep their resolved values. Names
    that don't match any resolved tensor are appended. Auto-resolved tensors
    the user didn't mention are preserved untouched.
    """
    result = [copy.deepcopy(t) for t in (resolved or [])]
    by_name = {t.name: t for t in result}
    for patch in patches:
        existing = by_name.get(patch.name)
        if existing is not None:
            if patch.dtype is not None:
                existing.dtype = patch.dtype
            if patch.shape is not None:
                existing.shape = patch.shape
            if patch.value_range is not None:
                existing.value_range = patch.value_range
        else:
            new_spec = copy.deepcopy(patch)
            result.append(new_spec)
            by_name[new_spec.name] = new_spec
    return result


def merge_export_overrides(
    config: WinMLBuildConfig,
    export_overrides: Mapping[str, Any],
) -> WinMLBuildConfig:
    """Merge export CLI overrides onto a build config, returning a new config.

    Handles ``--export-config``/``--dynamic-axes``/``--input-specs``.
    ``input_tensors`` (from ``--input-specs``) are patched onto the config's
    auto-resolved specs *by name* rather than replacing the list wholesale, so
    inputs the user didn't mention (e.g. ``attention_mask``) and their
    dtype/value_range are preserved. The patched list is routed back through
    ``merge_config`` so ``WinMLExportConfig.__post_init__`` re-runs and
    re-derives ``dynamic_axes`` from any symbolic ``--input-specs`` dims;
    assigning the list directly would bypass that and silently produce a static
    model for e.g. ``--input-specs '{"input_ids": {"shape": ["batch", "seq"]}}'``.
    """
    export_overrides = dict(export_overrides)
    input_spec_patches = export_overrides.pop("input_tensors", None)

    if input_spec_patches is not None:
        base_tensors = config.export.input_tensors if config.export is not None else None
        export_overrides["input_tensors"] = _patch_input_tensors(base_tensors, input_spec_patches)
        if config.export is not None and config.export.dynamic_axes:
            # Saved configs include inferred axes alongside explicit ones. Remove
            # symbols from the old shapes before deriving axes from the new ones.
            axes = copy.deepcopy(config.export.dynamic_axes)
            for spec in base_tensors or []:
                if not spec.name or spec.name not in axes:
                    continue
                for index, dim in enumerate(spec.shape or ()):
                    if isinstance(dim, str) and axes[spec.name].get(index) == dim:
                        del axes[spec.name][index]
                if not axes[spec.name]:
                    del axes[spec.name]
            # Apply patched shapes and explicit axis overrides in the same merge.
            # Otherwise an old explicit axis can reject its replacement prematurely.
            export = replace(config.export, input_tensors=None, dynamic_axes=axes or None)
            config = replace(config, export=export)

    return merge_config(config, {"export": export_overrides}) if export_overrides else config


def _compile_override_fields(override: WinMLCompileConfig | dict[str, Any]) -> dict[str, Any]:
    """Read the effective target and options from typed or serialized compile settings."""
    if isinstance(override, WinMLCompileConfig):
        override = vars(override)
    if not isinstance(override, dict):
        raise TypeError(
            "compile override must be a mapping, WinMLCompileConfig, or None, "
            f"got {type(override).__name__}"
        )

    # Python callers can supply nested dataclass fields instead of flat JSON.
    nested = override.get("ep_config")
    if isinstance(nested, EPConfig):
        nested = vars(nested)
    if isinstance(nested, dict):
        flat = dict(nested)
        if "provider" in flat:
            flat["execution_provider"] = flat.pop("provider")
        override = flat | override
    target = override.get("ep_device")
    if target is not None:
        # The compiler gives a resolved binding precedence over the flat fields.
        from ..session import EPDeviceTarget

        if not isinstance(target, EPDeviceTarget):
            target = EPDeviceTarget.from_dict(target)
        override = {
            **override,
            "ep_device": target.to_dict(),
            "execution_provider": target.ep,
            "device": target.device,
        }
    return override


def _merge_compile_override(
    config: WinMLBuildConfig,
    override: WinMLCompileConfig | dict[str, Any] | None,
    *,
    preserve_target: bool = False,
    bind_auto_device: bool = False,
) -> WinMLBuildConfig:
    """Merge a serialized compile section through its public flat schema."""
    if override is None:
        config.compile = None
        return config
    if preserve_target and config.compile is None:
        return config
    if isinstance(override, WinMLCompileConfig) and not preserve_target:
        config.compile = copy.deepcopy(override)
        return config

    override = _compile_override_fields(override)
    merged = config.compile.to_dict() if config.compile is not None else {}
    binding = merged.get("ep_device") or {}
    provider = binding.get("ep", merged.get("execution_provider"))
    device = binding.get("device", merged.get("device"))
    provider_changed = normalize_ep_name(
        override.get("execution_provider", provider)
    ) != normalize_ep_name(provider)
    # Keep the resolved ONNX device when a saved target leaves it unpinned.
    if bind_auto_device and not provider_changed and device and override.get("device") == "auto":
        override = {**override, "device": device}
        if override.get("ep_device") is not None:
            override["ep_device"]["device"] = device
        # A serialized AUTO option must not override the resolved device at session creation.
        options = override.get("provider_options")
        if isinstance(options, dict) and str(options.get("device_type")).lower() == "auto":
            override["provider_options"] = {**options, "device_type": device.upper()}
    target_changed = provider_changed or override.get("device", device) != device
    if preserve_target:
        override = {**override, "execution_provider": provider, "device": device}
        options = override.get("provider_options")
        if isinstance(options, dict) and "device_type" in options:
            override["provider_options"] = {k: v for k, v in options.items() if k != "device_type"}
    elif provider_changed:
        # A new provider can require a different device. Let it resolve the
        # default unless this override specifies a device explicitly.
        merged.pop("device", None)
    if target_changed and bind_auto_device and not preserve_target:
        # Start with the winning provider's own defaults (including discovered files).
        new_device = override.get("device")
        winner = WinMLCompileConfig.for_provider(
            override.get("execution_provider", provider),
            device=None if new_device == "auto" else new_device,
        )
        if winner is None:
            config.compile = None
            return config
        merged = winner.to_dict()
    elif target_changed:
        # Drop options, file-backed keys and resolved bindings from the losing target.
        stale = override if preserve_target else merged
        for key in ("provider_options", "provider_option_file_keys", "ep_device"):
            stale.pop(key, None)
    defaults = merged.get("provider_options")
    inherited_files = set(merged.get("provider_option_file_keys", ()))
    merged.update(override)
    if isinstance(defaults, dict) and isinstance(override.get("provider_options"), dict):
        merged["provider_options"] = defaults | override["provider_options"]
    if bind_auto_device and "provider_option_file_keys" in override:
        inherited_files.difference_update(override.get("provider_options") or {})
        merged["provider_option_file_keys"] = inherited_files.union(
            override["provider_option_file_keys"]
        )
    config.compile = WinMLCompileConfig.from_dict(merged)
    return config


def _deserialize_sparse_section(
    data: dict[str, Any],
    parsed: Any,
    *,
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Keep sparse key presence while using a section's public deserializer."""
    aliases = aliases or {}
    normalized: dict[str, Any] = {}
    for key, value in data.items():
        field_name = aliases.get(key, key)
        normalized[field_name] = (
            copy.deepcopy(getattr(parsed, field_name)) if hasattr(parsed, field_name) else value
        )
    return normalized


def _deserialize_sparse_build_override(override: dict[str, Any]) -> dict[str, Any]:
    """Deserialize present nested sections without filling absent sections."""
    normalized = dict(override)

    loader_data = normalized.get("loader")
    if isinstance(loader_data, dict):
        normalized["loader"] = _deserialize_sparse_section(
            loader_data,
            WinMLLoaderConfig.from_dict(loader_data),
        )

    export_data = normalized.get("export")
    if isinstance(export_data, dict):
        normalized["export"] = _deserialize_sparse_section(
            export_data,
            WinMLExportConfig.from_dict(export_data),
        )

    quant_data = normalized.get("quant")
    if isinstance(quant_data, dict):
        normalized["quant"] = _deserialize_sparse_section(
            quant_data,
            WinMLQuantizationConfig.from_dict(quant_data),
            aliases={"calibration_samples": "samples"},
        )

    return normalized


def _get_export_batch_size_override(override: BuildConfigOverride | None) -> int | None:
    """Return a user-specified export batch size before I/O resolution."""
    export_override: WinMLExportConfig | dict[str, Any] | None
    if isinstance(override, WinMLBuildConfig):
        export_override = override.export
    elif isinstance(override, dict):
        candidate = override.get("export")
        export_override = candidate if isinstance(candidate, (WinMLExportConfig, dict)) else None
    else:
        export_override = None

    if isinstance(export_override, WinMLExportConfig):
        return export_override.batch_size
    if isinstance(export_override, dict) and "batch_size" in export_override:
        batch_size = export_override["batch_size"]
        if not isinstance(batch_size, int):
            raise TypeError(
                f"export.batch_size override must be an integer, got {type(batch_size).__name__}"
            )
        return batch_size
    return None


@overload
def generate_hf_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: None = None,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    policy_overrides_config: bool = False,
    no_compile: bool = False,
    backend: RuntimeBackend | None = None,
) -> WinMLBuildConfig: ...


@overload
def generate_hf_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: str,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    policy_overrides_config: bool = False,
    no_compile: bool = False,
    backend: RuntimeBackend | None = None,
) -> list[WinMLBuildConfig]: ...


@overload
def generate_hf_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    # Catch-all for callers that hold ``module`` as ``str | None`` (e.g. the
    # ``generate_build_config`` dispatcher). Without this overload, mypy can't
    # resolve the call against the two narrower overloads above and fails with
    # "too many union combinations".
    module: str | None,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    policy_overrides_config: bool = False,
    no_compile: bool = False,
    backend: RuntimeBackend | None = None,
) -> WinMLBuildConfig | list[WinMLBuildConfig]: ...


def generate_hf_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: str | None = None,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    policy_overrides_config: bool = False,
    no_compile: bool = False,
    backend: RuntimeBackend | None = None,
) -> WinMLBuildConfig | list[WinMLBuildConfig]:
    """Generate WinMLBuildConfig for a HuggingFace model (Scenarios A/B/C).

    Orchestrates loader resolution, export config, registry lookup, optional
    user override, device/precision policy, and optional submodule
    specialization.

    Resolution Priority (Three-Tier):
        Tier 1 (HIGHEST): override parameter (user-specified WinMLBuildConfig)
        Tier 2 (MIDDLE):  MODEL_BUILD_CONFIGS registry
        Tier 3 (LOWEST):  Optimum/HF defaults via loader/export modules

    Orchestration Flow:
        1. loader.resolve_loader_config()
           -> (WinMLLoaderConfig, hf_config, resolved_class, TaskResolution)
           (includes sub-config consolidation for multimodal)
        2. MODEL_BUILD_CONFIGS.get() — registry lookup (may short-circuit step 3)
        3. Resolve export I/O specs, then apply registered export settings
        4. _assemble_config() + merge -> WinMLBuildConfig
        5. If module: specialize for each matching submodule

    Args:
        model_id: HuggingFace model ID (e.g., "bert-base-uncased") or local path.
                  Optional when model_type is provided.
        task: Override auto-detected task (e.g., "text-classification").
        model_class: Override auto-detected model class.
        model_type: Override auto-detected model type (e.g., "bert", "resnet").
        module: If specified, generate configs for submodules matching this
                class name. Uses torchinfo to discover submodules and infer
                I/O shapes.
        override: Partial WinMLBuildConfig or sparse mapping to merge on top of auto-detected.
        shape_config: Shape overrides passed to resolve_export_config().
        library_name: Source library for TasksManager lookup.
        device: Target device ("auto", "npu", "gpu", "cpu").
        precision: Target precision ("auto", "fp32", "fp16", "int8",
            "int16", or "w{x}a{y}" e.g. "w8a16").
        trust_remote_code: Allow running custom code from model repository.
        ep: Explicit execution provider override.
        export_policy_target: Optional ``(device, ep)`` request used only for
            export compatibility resolution. When omitted, the build target is
            used for both quant/compile policy and export compatibility.
        policy_overrides_config: Apply device/precision/EP policy after
            ``override``. CLI callers set this only when a target option was
            explicitly supplied; otherwise sparse config values remain higher
            priority than command defaults.

    Returns:
        - When module=None: WinMLBuildConfig (single config)
        - When module=str: list[WinMLBuildConfig] (one per matching submodule)

    Raises:
        ValueError: If neither model_id nor model_type is provided, task
                    detection fails, or model_type has no supported tasks.
    """
    if isinstance(override, dict):
        override = _deserialize_sparse_build_override(override)

    # STEP 1: Resolve loader config (ALL loader concerns)
    if isinstance(override, WinMLBuildConfig):
        override_trust_remote_code = override.loader.trust_remote_code if override.loader else False
    elif isinstance(override, dict):
        loader_override = override.get("loader")
        override_trust_remote_code = (
            bool(loader_override.get("trust_remote_code"))
            if isinstance(loader_override, dict)
            else False
        )
    else:
        override_trust_remote_code = False

    _trust_remote_code = trust_remote_code or override_trust_remote_code
    if _trust_remote_code:
        from ..utils.cli import warn_trust_remote_code

        warn_trust_remote_code()
    loader_config, hf_config, resolved_class, _resolution = resolve_loader_config(
        model_id,
        task=task,
        model_class=model_class,
        model_type=model_type,
        trust_remote_code=_trust_remote_code,
        library_name=library_name,
    )
    # resolve_loader_config guarantees both fields are populated (it raises otherwise).
    assert loader_config.model_type is not None
    assert loader_config.task is not None

    # =========================================================================
    # STEP 2: Lookup registered config FIRST (may short-circuit Optimum)
    # =========================================================================
    # Lazy import to avoid circular dependency: config -> models.hf -> config
    from ..models.hf import MODEL_BUILD_CONFIGS

    _registry_key = loader_config.model_type.replace("_", "-")
    registered = MODEL_BUILD_CONFIGS.get(_registry_key)

    # =========================================================================
    # STEP 3: Generate export config
    # =========================================================================
    # Priority: registered config with I/O specs > Optimum lookup.
    # Models not in Optimum's TasksManager (e.g., BLIP) crash at
    # _resolve_export_config_from_specs(). If the registry already has
    # input_tensors, use them directly and skip the Optimum path.
    # Note: None means "not configured" (fall through to Optimum);
    # [] would mean "explicitly no inputs" (use as-is, skip Optimum).
    _registered_export = registered.export if registered else None
    _default_export = WinMLExportConfig()
    _user_batch_size = _get_export_batch_size_override(override)
    if _registered_export is not None and _registered_export.input_tensors is not None:
        # deepcopy to avoid mutating the shared registry singleton
        export_config = copy.deepcopy(_registered_export)
        logger.info(
            "Using registered export config for '%s' (skipping Optimum lookup)",
            _registry_key,
        )
    else:
        # Standard path: resolve I/O specs from Optimum's OnnxConfig
        logger.debug(
            "No registered export I/O specs for '%s'; resolving via Optimum",
            _registry_key,
        )
        export_config = _resolve_export_config_from_specs(
            model_type=loader_config.model_type,
            task=loader_config.task,
            hf_config=hf_config,
            library_name=library_name,
            model_id=model_id,
            batch_size=(
                _user_batch_size
                if _user_batch_size is not None
                else (
                    _registered_export.batch_size
                    if _registered_export is not None
                    and _registered_export.batch_size != _default_export.batch_size
                    else _default_export.batch_size
                )
            ),
            **(shape_config or {}),
        )
        if _registered_export is not None:
            # Optimum supplies I/O while the registry remains authoritative for
            # explicit exporter settings such as opset and dynamo.
            export_config = _merge_export_config(export_config, _registered_export)

    # =========================================================================
    # STEP 4: Assemble config + merge override
    # =========================================================================
    parent_config = _assemble_config(
        loader_config=loader_config,
        export_config=export_config,
        registered=registered,
        model_id=model_id,
        model_type=hf_config.model_type,
    )
    generated_quant = copy.deepcopy(parent_config.quant)

    # Generated target policy is a default tier. A sparse user override normally
    # wins by merging afterward; explicit CLI target flags opt into the reverse
    # order through policy_overrides_config.
    if not policy_overrides_config:
        _apply_target_policy(
            parent_config,
            device=device,
            precision=precision,
            ep=ep,
            backend=backend,
        )

    if override:
        quant_override_enabled = (
            isinstance(override, dict) and "quant" in override and override["quant"] is not None
        ) or (isinstance(override, WinMLBuildConfig) and override.quant is not None)
        if parent_config.quant is None and quant_override_enabled:
            parent_config.quant = copy.deepcopy(generated_quant)

        # Export CLI overrides (--export-config/--dynamic-axes/--input-specs) arrive
        # under override["export"] as a plain dict. Route them through
        # merge_export_overrides so --input-specs patches the auto-resolved
        # input_tensors by name (preserving unlisted inputs) and dynamic_axes are
        # re-derived from symbolic dims. Any other override keys (e.g. quant) are
        # merged normally.
        export_overrides = None
        compile_override_present = False
        compile_override: WinMLCompileConfig | dict[str, Any] | None = None
        if isinstance(override, dict) and isinstance(override.get("export"), dict):
            export_overrides = override["export"]
            override = {k: v for k, v in override.items() if k != "export"}
        if isinstance(override, dict) and "compile" in override:
            compile_override_present = True
            compile_override = override["compile"]
            override = {k: v for k, v in override.items() if k != "compile"}
        elif isinstance(override, WinMLBuildConfig):
            compile_override_present = True
            compile_override = override.compile

        if override:
            parent_config = merge_config(parent_config, override)

        if export_overrides is not None:
            parent_config = merge_export_overrides(parent_config, export_overrides)
        if compile_override_present:
            parent_config = _merge_compile_override(parent_config, compile_override)

    if policy_overrides_config:
        # An explicit target can re-enable quantization after a JSON null.
        # Start from the generated calibration settings so the model identity survives.
        if parent_config.quant is None:
            parent_config.quant = generated_quant
        _apply_target_policy(
            parent_config,
            device=device,
            precision=precision,
            ep=ep,
            backend=backend,
        )

    _apply_cgc_config(parent_config, backend=backend, ep=ep)

    # no_compile overrides policy — applied last so it always wins
    if no_compile:
        parent_config.compile = None

    # Apply export compatibility policy so parent_config.export.compatibility is populated
    # (used for serialization/cache-key participation and inheritance by submodules).
    policy_device, policy_ep = export_policy_target or (device, ep)
    apply_export_compatibility_policy(parent_config, device=policy_device, ep=policy_ep)

    # =========================================================================
    # STEP 5: Specialize for submodules if requested
    # =========================================================================
    if module:
        # Instantiate model with RANDOM WEIGHTS -- torchinfo only needs architecture.
        # Concrete classes (BertForMaskedLM, etc.) accept config as constructor arg.
        # Auto classes (AutoModelForMaskedLM, etc.) reject direct construction
        # and require .from_config(). Try direct first, fall back to from_config.
        try:
            model = resolved_class(hf_config)
        except OSError as e:
            logger.debug("Direct construction failed (%s), using from_config()", e)
            # HF Auto* classes expose from_config(); base `type` annotation can't see it.
            model = resolved_class.from_config(hf_config)  # type: ignore[attr-defined]

        # Trace the inputs after applying the same overrides used for full-model export.
        specs = parent_config.export.input_tensors if parent_config.export is not None else None
        input_tensors = [t for t in (specs or []) if t.shape is not None]
        input_shapes = [t.concrete_shape() for t in input_tensors]
        input_dtypes = [t.dtype for t in input_tensors]
        input_names = [t.name for t in input_tensors]
        if not input_shapes:
            raise ValueError(
                "Cannot extract input shapes for submodule discovery. "
                "Ensure export config has input_tensors with shapes populated, "
                "or provide shapes explicitly."
            )
        submodules = _find_submodules_by_class(
            model,
            module,
            input_shapes=input_shapes,
            input_dtypes=input_dtypes,
            input_names=input_names,
        )
        logger.info("Found %d submodules matching '%s'", len(submodules), module)

        return [
            _build_submodule_config(sub_info, parent_config, backend=backend, ep=ep)
            for sub_info in submodules
        ]

    return parent_config


# =============================================================================
# GENERATE BUILD CONFIG - DISPATCHER (backward compat)
# =============================================================================


@overload
def generate_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: None = None,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    onnx_path: str | Path | None = None,
    backend: RuntimeBackend | None = None,
) -> WinMLBuildConfig: ...


@overload
def generate_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: str,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    onnx_path: str | Path | None = None,
    backend: RuntimeBackend | None = None,
) -> list[WinMLBuildConfig]: ...


def generate_build_config(
    model_id: str | None = None,
    *,
    task: str | None = None,
    model_class: str | None = None,
    model_type: str | None = None,
    module: str | None = None,
    override: BuildConfigOverride | None = None,
    shape_config: dict | None = None,
    library_name: str = "transformers",
    device: str = "auto",
    precision: str = "auto",
    trust_remote_code: bool = False,
    ep: str | None = None,
    export_policy_target: ExportPolicyTargetRequest | None = None,
    onnx_path: str | Path | None = None,
    backend: RuntimeBackend | None = None,
) -> WinMLBuildConfig | list[WinMLBuildConfig]:
    """Generate WinMLBuildConfig by orchestrating existing modules.

    Thin dispatcher that routes to :func:`generate_onnx_build_config` (when
    ``onnx_path`` is provided) or :func:`generate_hf_build_config` (otherwise).
    Kept for backward compatibility -- new code should call the specific
    function directly.

    Args:
        model_id: HuggingFace model ID or local path (forwarded to HF path).
        task: Override auto-detected task.
        model_class: Override auto-detected model class.
        model_type: Override auto-detected model type.
        module: If specified, generate configs for submodules matching this
                class name (HF path only).
        override: Partial WinMLBuildConfig to merge on top of auto-detected.
        shape_config: Shape overrides for dummy input generation.
        library_name: Source library for TasksManager lookup.
        device: Target device ("auto", "npu", "gpu", "cpu").
        precision: Target precision ("auto", "fp32", "fp16", "int8",
            "int16", or "w{x}a{y}" e.g. "w8a16").
        trust_remote_code: Allow running custom code from model repository.
        ep: Explicit execution provider override.
        export_policy_target: Optional ``(device, ep)`` request used only for
            export compatibility resolution on HuggingFace exports.
        onnx_path: Path to a pre-exported ONNX file (Scenario D).

    Returns:
        - When module=None: WinMLBuildConfig (single config)
        - When module=str: list[WinMLBuildConfig] (one per matching submodule)
    """
    if onnx_path is not None:
        return generate_onnx_build_config(
            onnx_path,
            task=task,
            device=device,
            precision=precision,
            ep=ep,
            override=override,
            backend=backend,
        )
    # Single call resolves against generate_hf_build_config's `module: str | None`
    # overload, which returns WinMLBuildConfig | list[WinMLBuildConfig] — matching
    # this dispatcher's implementation return type. The dispatcher's own
    # narrowing overloads above still tighten the return type for its callers.
    return generate_hf_build_config(
        model_id,
        task=task,
        model_class=model_class,
        model_type=model_type,
        module=module,
        override=override,
        shape_config=shape_config,
        library_name=library_name,
        device=device,
        precision=precision,
        trust_remote_code=trust_remote_code,
        ep=ep,
        export_policy_target=export_policy_target,
        policy_overrides_config=True,
        backend=backend,
    )


# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _build_submodule_config(
    sub_info: SubmoduleInfo,
    parent_config: WinMLBuildConfig,
    *,
    backend: RuntimeBackend | None = None,
    ep: str | None = None,
) -> WinMLBuildConfig:
    """Build a WinMLBuildConfig for a single discovered submodule.

    Submodules are intermediate nn.Module layers (e.g., ResNetConvLayer) that
    have no OnnxConfig registration and no standard ONNX tensor names.
    All I/O specs (shapes, dtypes, counts) come from torchinfo traces — no
    hardcoded values.

    Args:
        sub_info: Submodule metadata from torchinfo (class_name, shapes, dtypes)
        parent_config: Parent model config to inherit optim/compile from

    Returns:
        WinMLBuildConfig for the submodule with:
        - Generic I/O names ("input_0", "input_1", ...) since no OnnxConfig exists
        - Shapes, dtypes, and tensor count from torchinfo trace
        - Inherited model_type from parent; task intentionally omitted
        - module_path and model_class from sub_info
        - Inherited optim/compile from parent
        - Parent precision with submodule-specific random calibration
    """

    # Build InputTensorSpec for EACH input tensor (not just the first).
    # Use the submodule's actual forward-arg names so build_hf_model can
    # call submodule(**kwargs) correctly — submodule forward args may be
    # positional (e.g. `input`) or keyword (e.g. `hidden_state`). Fall back
    # to generic input_{i} only when names were not discovered.
    def _input_name(i: int) -> str:
        if i < len(sub_info.input_names) and sub_info.input_names[i]:
            return sub_info.input_names[i]
        return f"input_{i}"

    input_tensors = [
        InputTensorSpec(
            name=_input_name(i),
            shape=tuple(shape),
            dtype=sub_info.input_dtypes[i] if i < len(sub_info.input_dtypes) else None,
        )
        for i, shape in enumerate(sub_info.input_shapes)
    ]

    # Build OutputTensorSpec for EACH output tensor
    output_tensors = [
        OutputTensorSpec(name=f"output_{i}") for i in range(len(sub_info.output_shapes))
    ]

    config = WinMLBuildConfig(
        loader=WinMLLoaderConfig(
            # task intentionally omitted — submodules don't have tasks
            model_type=parent_config.loader.model_type,
            model_class=sub_info.class_name,
            module_path=sub_info.module_path,
        ),
        export=WinMLExportConfig(
            input_tensors=input_tensors or None,
            output_tensors=output_tensors or None,
            dynamic_axes={},  # Static shapes for submodules
            dynamo=(
                parent_config.export.dynamo
                if parent_config.export is not None
                else WinMLExportConfig().dynamo
            ),
            compatibility=(
                copy.deepcopy(parent_config.export.compatibility)
                if parent_config.export is not None
                else WinMLExportConfig().compatibility
            ),
            # opset_version and batch_size use dataclass defaults from WinMLExportConfig
        ),
        optim=copy.deepcopy(parent_config.optim),
        # Keep the resolved precision. Submodules have their own input shapes,
        # so calibration uses RandomDataset instead of the parent's dataset.
        quant=(
            WinMLQuantizationConfig(
                mode=parent_config.quant.mode,
                weight_type=parent_config.quant.weight_type,
                activation_type=parent_config.quant.activation_type,
                rtn_bits=parent_config.quant.rtn_bits,
                samples=1,
                task=None,
                model_id=None,
            )
            if parent_config.quant is not None
            else None
        ),
        compile=copy.deepcopy(parent_config.compile),
    )
    _apply_cgc_config(config, backend=backend, ep=ep)
    return config


def _merge_export_config(
    base: WinMLExportConfig,
    override: WinMLExportConfig,
) -> WinMLExportConfig:
    """Merge registered export config on top of Optimum-resolved config.

    Override fields replace base fields when non-None.
    Handles InputTensorSpec/OutputTensorSpec lists correctly
    (unlike generic merge_config which converts them to dicts).

    Args:
        base: Optimum-resolved export config (or empty placeholder).
        override: Registered export config from MODEL_BUILD_CONFIGS.

    Returns:
        New WinMLExportConfig with override fields applied.
    """
    # Pick input/output tensors: override wins when non-None.
    # Deep-copy lists to avoid sharing references with the registry singleton.
    input_tensors = (
        override.input_tensors if override.input_tensors is not None else base.input_tensors
    )
    output_tensors = (
        override.output_tensors if override.output_tensors is not None else base.output_tensors
    )
    defaults = WinMLExportConfig()

    return WinMLExportConfig(
        opset_version=(
            override.opset_version
            if override.opset_version != defaults.opset_version
            else base.opset_version
        ),
        batch_size=(
            override.batch_size if override.batch_size != defaults.batch_size else base.batch_size
        ),
        input_tensors=(copy.deepcopy(input_tensors) if input_tensors is not None else None),
        output_tensors=(copy.deepcopy(output_tensors) if output_tensors is not None else None),
        dynamic_axes=(
            override.dynamic_axes if override.dynamic_axes is not None else base.dynamic_axes
        ),
        export_params=(
            override.export_params
            if override.export_params != defaults.export_params
            else base.export_params
        ),
        do_constant_folding=(
            override.do_constant_folding
            if override.do_constant_folding != defaults.do_constant_folding
            else base.do_constant_folding
        ),
        verbose=override.verbose if override.verbose != defaults.verbose else base.verbose,
        dynamo=(override.dynamo if override.dynamo != defaults.dynamo else base.dynamo),
        enable_hierarchy_tags=(
            override.enable_hierarchy_tags
            if override.enable_hierarchy_tags != defaults.enable_hierarchy_tags
            else base.enable_hierarchy_tags
        ),
        clean_onnx=(
            override.clean_onnx if override.clean_onnx != defaults.clean_onnx else base.clean_onnx
        ),
        hierarchy_tag_format=(
            override.hierarchy_tag_format
            if override.hierarchy_tag_format != defaults.hierarchy_tag_format
            else base.hierarchy_tag_format
        ),
        compatibility=(
            copy.deepcopy(override.compatibility)
            if override.compatibility
            else copy.deepcopy(base.compatibility)
        ),
    )


def _assemble_config(
    loader_config: WinMLLoaderConfig,
    export_config: WinMLExportConfig,
    registered: WinMLBuildConfig | None,
    *,
    model_id: str | None = None,
    model_type: str | None = None,
) -> WinMLBuildConfig:
    """Assemble WinMLBuildConfig from resolved loader and export configs.

    Handles optim/quant/compile from the registry or defaults,
    and populates quant config with task and model_id.

    Args:
        loader_config: Resolved WinMLLoaderConfig (from resolve_loader_config).
        export_config: Resolved WinMLExportConfig
            (from registry or _resolve_export_config_from_specs).
        registered: Registered config from MODEL_BUILD_CONFIGS (or None).
        model_id: HuggingFace model ID (for quant model_id), or None.
        model_type: Parent HF model type (for quant fallback name).

    Returns:
        Assembled WinMLBuildConfig.
    """
    # Get optim/quant/compile from registry if available, else use defaults
    # IMPORTANT: Match WinMLBuildConfig() default behavior - always have quant/compile
    optim_config = (
        copy.deepcopy(registered.optim)
        if registered and registered.optim
        else WinMLOptimizationConfig()
    )
    quant_config = (
        copy.deepcopy(registered.quant)
        if registered and registered.quant
        else WinMLQuantizationConfig()
    )
    compile_config = (
        copy.deepcopy(registered.compile)
        if registered and registered.compile
        else WinMLCompileConfig()
    )

    # Populate quant config with task and model_id for task-aware calibration
    if quant_config:
        quant_config.task = loader_config.task
        if model_id is None and model_type is not None:
            logger.warning(
                "Quantization model_id set to '%s' (model type). "
                "For calibration datasets, provide --model with a full model ID.",
                model_type,
            )
        quant_config.model_id = model_id or model_type
        # Carry the resolved model_type so quantize_onnx can resolve a
        # model-type-specific quant policy (e.g. the qwen3_transformer_only
        # w8a16 finalizer) from the exported graph.
        quant_config.model_type = loader_config.model_type

    return WinMLBuildConfig(
        loader=loader_config,
        export=export_config,
        optim=optim_config,
        quant=quant_config,
        compile=compile_config,
        skip_optimize=registered.skip_optimize if registered else False,
    )


def _get_dtype_map() -> dict[str, torch.dtype]:
    """Return mapping from dtype string names to torch.dtype.

    Lazy helper: imports torch and builds the dict on each call.
    Both ``_find_submodules_by_class`` and ``_build_dummy_inputs``
    share this single definition to avoid duplication.
    """
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint8": torch.uint8,
        "bool": torch.bool,
    }


def _find_submodules_by_class(
    model: nn.Module,
    class_name: str,
    *,
    input_shapes: list[tuple[int, ...]],
    input_dtypes: list[str | None] | None = None,
    input_names: list[str | None] | None = None,
) -> list[SubmoduleInfo]:
    """Find all submodules matching a class name using torchinfo.

    IMPORTANT: NO HARDCODED INPUT SHAPES OR DTYPES. The caller must provide
    input_shapes and input_dtypes obtained from io_specs or other configuration
    sources.

    Args:
        model: PyTorch model instance
        class_name: Class name to match (e.g., "ResNetConvLayer")
        input_shapes: List of input tensor shapes for torchinfo.summary().
                     Must be provided by caller (from io_specs).
        input_dtypes: Optional list of dtype strings (e.g., ["int32", "float32"])
                     for each input tensor. When provided, torchinfo uses these
                     instead of defaulting to float32. Required for models with
                     integer inputs (e.g., BERT's input_ids).
        input_names: Optional model forward argument names for each input tensor.

    Returns:
        List of SubmoduleInfo with I/O shapes from torchinfo

    Raises:
        ValueError: If input_shapes is empty (caller must provide shapes)

    Example:
        # Shapes and dtypes come from io_specs, via resolve_io_specs()
        submodules = _find_submodules_by_class(
            model,
            "ResNetConvLayer",
            input_shapes=[(1, 3, 224, 224)],
            input_dtypes=["float32"],
        )
    """
    if not input_shapes:
        raise ValueError(
            "input_shapes must be provided. No hardcoded shapes allowed. "
            "Pass shapes from io_specs obtained via resolve_io_specs()."
        )

    import torch
    from torchinfo import summary

    # Use the first input shape for torchinfo (most models have single input)
    # For multi-input models, torchinfo accepts a list
    input_size = input_shapes[0] if len(input_shapes) == 1 else input_shapes

    # Map dtype strings to torch.dtype for torchinfo
    torch_dtypes = None
    if input_dtypes:
        dtype_map = _get_dtype_map()
        torch_dtypes = [
            dtype_map.get(d, torch.float32) if d else torch.float32 for d in input_dtypes
        ]

    dummy_inputs = _build_dummy_inputs(input_shapes, input_dtypes, input_names)

    use_named_inputs = False
    if input_names and len(input_names) == len(input_shapes):
        keyword_names = [name for name in input_names if isinstance(name, str) and name]
        if len(keyword_names) == len(input_names) and len(set(keyword_names)) == len(keyword_names):
            try:
                inspect.signature(model.forward).bind(**dummy_inputs)
            except (TypeError, ValueError):
                pass
            else:
                use_named_inputs = True

    # Run torchinfo to get module hierarchy with shapes
    if use_named_inputs:
        model_info = summary(
            model,
            input_data=dummy_inputs,
            verbose=0,
            depth=10,
        )
    else:
        model_info = summary(
            model,
            input_size=input_size,
            dtypes=torch_dtypes,
            verbose=0,
            depth=10,
        )

    # Collect torchinfo-discovered modules matching class_name, plus the
    # full set of executed class names — surfaced via SubmoduleClassNotFoundError
    # so the CLI can suggest valid alternatives on a typo.
    torchinfo_modules: list[tuple[str, Any]] = []  # (full_path, layer_info)
    executed_class_names: set[str] = set()
    for layer_info in model_info.summary_list:
        if not layer_info.executed:
            continue
        executed_class_names.add(layer_info.class_name)
        if layer_info.class_name != class_name:
            continue

        # Build full dotted path by walking parent chain (matches named_modules())
        parts = []
        node = layer_info
        while node.parent_info is not None:
            parts.append(node.var_name or "")
            node = node.parent_info
        full_path = ".".join(reversed(parts))
        torchinfo_modules.append((full_path, layer_info))

    if not torchinfo_modules:
        raise SubmoduleClassNotFoundError(class_name, sorted(executed_class_names))

    # Second pass: hook-based capture for complete multi-input I/O data.
    # torchinfo only captures the first input tensor per module; our hooks
    # capture ALL positional args AND keyword args.
    from ..inspect.module_io_capture import capture_module_io

    hook_data = capture_module_io(model, dummy_inputs, target_class=class_name)

    results = []
    for full_path, layer_info in torchinfo_modules:
        io_info = hook_data.get(full_path)
        layer_input_names: list[str] = []
        if io_info and io_info.input_shapes:
            # Prefer hook-captured data (has complete multi-input info)
            layer_input_shapes = io_info.input_shapes
            layer_output_shapes = io_info.output_shapes
            layer_input_dtypes = io_info.input_dtypes
            layer_output_dtypes = io_info.output_dtypes
            layer_input_names = io_info.input_names
        else:
            # Fall back to torchinfo data (single input only)
            layer_input_shapes = [layer_info.input_size] if layer_info.input_size else []
            layer_output_shapes = [layer_info.output_size] if layer_info.output_size else []

            # torchinfo does not expose per-layer dtypes; infer from module
            # parameters, falling back to "float32" for parameter-free layers.
            param_dtype = "float32"
            params = list(layer_info.module.parameters())
            if params:
                param_dtype = str(params[0].dtype).replace("torch.", "")

            layer_input_dtypes = [param_dtype] * len(layer_input_shapes)
            layer_output_dtypes = [param_dtype] * len(layer_output_shapes)

            # Without hook data, derive names from the forward signature so
            # build_hf_model can invoke the submodule with the correct kwargs.
            try:
                sig = inspect.signature(layer_info.module.forward)
                layer_input_names = [p.name for p in sig.parameters.values() if p.name != "self"][
                    : len(layer_input_shapes)
                ]
            except (TypeError, ValueError):
                layer_input_names = []

        results.append(
            SubmoduleInfo(
                class_name=layer_info.class_name,
                module_path=full_path,
                input_shapes=layer_input_shapes,
                output_shapes=layer_output_shapes,
                input_dtypes=layer_input_dtypes,
                output_dtypes=layer_output_dtypes,
                input_names=layer_input_names,
            )
        )

    return results


def _build_dummy_inputs(
    input_shapes: list[tuple[int, ...]],
    input_dtypes: list[str | None] | None = None,
    input_names: list[str | None] | None = None,
) -> dict[str, torch.Tensor]:
    """Build dummy input tensors for hook capture forward pass.

    Args:
        input_shapes: List of input tensor shapes.
        input_dtypes: Optional list of dtype strings per tensor.
        input_names: Optional model forward argument names per tensor.

    Returns:
        Dictionary of named dummy tensors matching the given shapes and dtypes.
    """
    import torch

    dtype_map = _get_dtype_map()

    inputs: dict[str, torch.Tensor] = {}
    for i, shape in enumerate(input_shapes):
        dtype_str = input_dtypes[i] if input_dtypes and i < len(input_dtypes) else None
        torch_dtype = dtype_map.get(dtype_str, torch.float32) if dtype_str else torch.float32
        configured_name = input_names[i] if input_names and i < len(input_names) else None
        input_name = configured_name or f"input_{i}"
        if not torch_dtype.is_floating_point:
            inputs[input_name] = torch.ones(shape, dtype=torch_dtype)
        else:
            inputs[input_name] = torch.randn(shape, dtype=torch_dtype)
    return inputs
