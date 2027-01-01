# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""WinMLAutoModel - Factory class for automatic model selection.

Implements the from_pretrained() pattern with two-level task mapping.
Delegates the build pipeline to ``build_hf_model()`` or ``build_onnx_model()``
from ``modelkit.build``.

Design Principles
-----------------
1. FACTORY PATTERN: WinMLAutoModel orchestrates pipeline, task-specific classes are thin wrappers
2. CONFIG-DRIVEN: All pipeline behavior controlled by WinMLBuildConfig, no hardcoded logic
3. SEPARATION OF CONCERNS: WinMLAutoModel does NOT parse config internals - passes config to
   each module and lets the module decide behavior
4. OPTIONAL STAGES: config.quant = None skips quantization, config.compile = None skips compile
5. CACHE-FIRST: Cache check happens BEFORE build (skip on cache hit)
6. ARTIFACT FILES: All stages produce artifact files in cache directory
7. ONNX PATH: If model_id ends with .onnx and the file exists, uses build_onnx_model() directly

"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..cache import get_cache_dir, get_cache_key, get_model_dir
from ..config import WinMLBuildConfig
from ..loader.task import get_task_abbrev
from ..session import short_ep_name
from ..utils.constants import resolve_runtime_api_backend

# Import task mapping from winml/ subpackage
from .winml import get_supported_tasks, get_winml_class


if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import PretrainedConfig

    from ..build import BuildResult
    from ..compiler import EPConfig
    from ..session import WinMLEPDevice
    from ..utils.constants import RuntimeBackend, RuntimeName
    from .winml.base import WinMLPreTrainedModel
    from .winml.composite_model import WinMLCompositeModel

logger = logging.getLogger(__name__)


def _get_cache_build_controls(
    *,
    skip_build: bool = False,
    skip_optimize: bool = False,
    hack_max_optim_iterations: int | None = None,
) -> dict[str, Any]:
    """Return only the non-default artifact-changing build controls."""
    build_controls: dict[str, Any] = {}
    if skip_build:
        build_controls["skip_build"] = True
    if skip_optimize:
        build_controls["skip_optimize"] = True
    if hack_max_optim_iterations is not None and hack_max_optim_iterations != 3:
        build_controls["hack_max_optim_iterations"] = hack_max_optim_iterations
    return build_controls


def _resolved_ep_short_name(ep_device: WinMLEPDevice) -> str:
    """Short alias for the resolved catalog EP behind a runtime device handle."""
    ep_short_name = getattr(ep_device, "ep_short_name", None)
    if isinstance(ep_short_name, str):
        return ep_short_name
    return short_ep_name(ep_device.device.ep_name)


def _uses_cgc_online(
    runtime: RuntimeName, backend: RuntimeBackend | None, ep_device: WinMLEPDevice
) -> bool:
    """Return whether the execution layer handles CGC conversion from ONNX."""
    return (runtime == "winml-runtime" and backend == "cgc") or (
        runtime == "winml-ort" and _resolved_ep_short_name(ep_device) == "winmlcg"
    )


@dataclass(frozen=True)
class _PretrainedArtifact:
    result: "BuildResult"
    build_config: WinMLBuildConfig
    hf_config: "PretrainedConfig"
    task: str
    model_type: str


# =============================================================================
# WinMLAutoModel Factory
# =============================================================================


class WinMLAutoModel:
    """Factory class for automatic WinML model selection.

    This is a FACTORY - it is NOT instantiable. Use from_pretrained().

    Design Principles:
        1. FACTORY PATTERN: Orchestrates pipeline, does NOT do inference
        2. CONFIG-DRIVEN: All behavior controlled by WinMLBuildConfig
        3. SEPARATION OF CONCERNS: Does NOT parse config internals - passes
           config to each module and lets the module decide behavior
        4. OPTIONAL STAGES: config.quant = None skips quantization,
           config.compile = None skips compilation
        5. CACHE-FIRST: Check cache BEFORE build, skip on hit

    Pipeline:
        HF model: Load → Export to ONNX → Optimize → [Quantize] → [Compile]
        ONNX file: Optimize → [Quantize] → [Compile]
        → Return inference-ready WinMLPreTrainedModel subclass

    Example:
        >>> from winml.modelkit import WinMLAutoModel
        >>> # From HuggingFace model
        >>> model = WinMLAutoModel.from_pretrained("microsoft/resnet-50")
        >>> # Returns WinMLModelForImageClassification (inference-ready)
        >>>
        >>> # From pre-exported ONNX file (auto-generates config)
        >>> model = WinMLAutoModel.from_onnx("model.onnx", device="npu")
        >>>
        >>> # Or via from_pretrained (delegates to from_onnx)
        >>> model = WinMLAutoModel.from_pretrained("model.onnx", config=my_config)
        >>>
        >>> # Use forward() for inference
        >>> output = model.forward(pixel_values=images)
        >>> # Or use __call__
        >>> output = model(pixel_values=images)
        >>>
        >>> # Use to() for device placement
        >>> model.to("npu")
    """

    def __init__(self) -> None:
        raise OSError(
            "WinMLAutoModel is designed to be instantiated using the "
            "`WinMLAutoModel.from_pretrained(model_id)` class method."
        )

    @classmethod
    def from_onnx(
        cls,
        onnx_path: str | Path | Mapping[str, str | Path],
        *,
        ep_device: WinMLEPDevice | None = None,
        device: str | None = None,
        ep: str | None = None,
        task: str | None = None,
        config: WinMLBuildConfig | None = None,
        precision: str = "auto",
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        force_rebuild: bool = False,
        skip_build: bool = False,
        no_compile: bool = False,
        provider_options: dict[str, str] | None = None,
        compile_provider_options: dict[str, str] | None = None,
        session_options: Callable[[], Any] | None = None,
        ep_config: EPConfig | None = None,
        hf_config: PretrainedConfig | None = None,
        runtime: RuntimeName = "winml-ort",
        backend: RuntimeBackend | None = None,
        **kwargs: Any,
    ) -> WinMLPreTrainedModel | WinMLCompositeModel:
        """Build from a pre-exported ONNX file.

        Runs optimize -> [quantize] -> [compile] via ``build_onnx_model()``.
        If *config* is None, auto-generates via ``generate_build_config(onnx_path=...)``.

        Args:
            onnx_path: Path to existing ONNX model file.
            ep_device: Resolved (EP, device) target. Use ``resolve_device(EPDeviceTarget(...))``
                from ``session.ep_device`` to construct this.
            task: Task name. Optional for ONNX builds (not needed for build pipeline).
            config: Build config. If None, auto-generated with device/precision resolution.
            precision: Target precision ("auto", "fp32", "fp16", "int8").
            cache_dir: Override cache directory.
            use_cache: Whether to use persistent cache.
            force_rebuild: Force rebuild even if cached.
            ep_config: Runtime winml-ort session configuration, separate from
                build-stage compilation settings. Explicit provider_options
                override matching entries without modifying this configuration.
            hf_config: HF ``PretrainedConfig`` for composite (dict) dispatch only.
                Required when ``onnx_path`` is a dict so the composite registry
                lookup can resolve ``(model_type, task)``. Ignored for single-file
                builds.
            **kwargs: Forwarded to ``build_onnx_model()``.

        Returns:
            WinMLPreTrainedModel inference wrapper.
        """
        backend = resolve_runtime_api_backend(runtime, onnx_path, backend)
        if ep_config is not None and runtime != "winml-ort":
            raise ValueError("ep_config requires runtime='winml-ort'.")

        # Ergonomic path: resolve ep_device from device/ep shortcuts.
        if ep_device is None:
            from ..session import EPDeviceTarget, WinMLEPRegistry, resolve_device

            target = resolve_device(
                EPDeviceTarget(ep=ep or "auto", device=(device or "auto").lower()),
                backend=backend,
            )
            ep_device = WinMLEPRegistry.instance().auto_device(target)

        if isinstance(onnx_path, Mapping):
            from .winml.composite_model import WinMLCompositeModel

            return WinMLCompositeModel.from_onnx(
                onnx_path,
                task=task,
                hf_config=hf_config,
                ep_device=ep_device,
                precision=precision,
                cache_dir=cache_dir,
                use_cache=use_cache,
                force_rebuild=force_rebuild,
                skip_build=skip_build,
                no_compile=no_compile,
                provider_options=provider_options,
                compile_provider_options=compile_provider_options,
                session_options=session_options,
                ep_config=ep_config,
                runtime=runtime,
                backend=backend,
                **kwargs,
            )

        onnx_path = Path(onnx_path)
        from ..onnx import get_onnx_model_hash
        from ..utils.manifest import _artifact_lock

        # Resolve configuration and source identity against one generation. A direct
        # load also constructs its session before a publisher can replace the input.
        with _artifact_lock(onnx_path.parent, graph=onnx_path):
            if not onnx_path.is_file():
                raise FileNotFoundError(
                    f"ONNX model not found: {onnx_path}. "
                    "Provide a valid path to an existing ONNX file."
                )
            logger.info("Loading WinML model from ONNX: %s", onnx_path)

            # Always generate config with device/precision resolution.
            # If user provides config, treat it as an override (merged on top).
            from ..config import generate_onnx_build_config

            skip_build = skip_build or _uses_cgc_online(runtime, backend, ep_device)
            config = generate_onnx_build_config(
                onnx_path,
                task=task,
                device=ep_device.device.device_type.lower(),
                precision=precision,
                ep=_resolved_ep_short_name(ep_device),
                override=config,
                no_compile=no_compile,
                backend=backend,
            )

            if compile_provider_options and not skip_build:
                if config.compile is None:
                    raise ValueError("compile_provider_options requires compilation to be enabled.")
                config.compile.ep_config.provider_options = {
                    **config.compile.ep_config.provider_options,
                    **compile_provider_options,
                }

            # Resolve task from explicit arg or generated config
            resolved_task = task or (config.loader.task if config.loader else None)

            # Skip build for compiled models or explicit skip.
            # Check is_compiled_onnx directly — don't rely on config shape alone
            # because auto+auto also produces quant=None, compile=None for raw models.
            from ..onnx import is_compiled_onnx

            if skip_build or is_compiled_onnx(onnx_path):
                logger.info(
                    "Skipping build (compiled model or explicit skip). Using original ONNX."
                )
                # TODO: run analyze_onnx for validation/lint
                winml_class = get_winml_class(None, resolved_task)
                return winml_class(
                    onnx_path=onnx_path,
                    config=None,
                    ep_device=ep_device,
                    provider_options=provider_options,
                    session_options=session_options,
                    ep_config=ep_config,
                    runtime=runtime,
                    backend=backend,
                )

            source_hash = get_onnx_model_hash(onnx_path, strict=True)

        # Resolve output directory
        if use_cache:
            cache_dir_path = get_cache_dir(override=cache_dir)
            output_dir = get_model_dir(
                f"onnx-{source_hash}",
                cache_dir=cache_dir_path,
            )
        else:
            import tempfile

            cache_dir_path = Path(tempfile.mkdtemp(prefix="winml_"))
            output_dir = cache_dir_path
            force_rebuild = True
            logger.info("Cache disabled -- using temp directory: %s", output_dir)

        # Build: optimize → [quantize] → [compile]
        from ..build import build_onnx_model

        cache_task = resolved_task or "onnx"
        controls = _get_cache_build_controls(
            skip_optimize=bool(kwargs.get("skip_optimize", False)),
            hack_max_optim_iterations=cast("int | None", kwargs.get("hack_max_optim_iterations")),
        )
        controls["onnx_analysis"] = (
            bool(config.auto),
            _resolved_ep_short_name(ep_device).lower(),
            ep_device.device.device_type.lower(),
            bool(kwargs.get("allow_unsupported_nodes", False)),
        )
        cache_key = get_cache_key(
            get_task_abbrev(cache_task),
            config.generate_cache_key(),
            controls,
        )
        result = build_onnx_model(
            onnx_path=onnx_path,
            config=config,
            output_dir=output_dir,
            rebuild=force_rebuild,
            ep=_resolved_ep_short_name(ep_device),
            device=ep_device.device.device_type.lower(),
            cache_key=cache_key,
            _expected_source_hash=source_hash,
            **kwargs,
        )

        # Wrap in inference model (task-specific or generic fallback)
        winml_class = get_winml_class(None, resolved_task)
        logger.info("Creating inference wrapper: %s", winml_class.__name__)

        final = Path(result.final_onnx_path)
        with _artifact_lock(final.parent, graph=final):
            return winml_class(
                onnx_path=result.final_onnx_path,
                config=None,  # No HF PretrainedConfig for bare ONNX builds
                ep_device=ep_device,
                provider_options=provider_options,
                session_options=session_options,
                ep_config=ep_config,
                runtime=runtime,
                backend=backend,
            )

    @classmethod
    def from_mlir(
        cls,
        mlir_path: str | Path,
        *,
        ep_device: WinMLEPDevice,
        task: str | None = None,
        runtime: RuntimeName = "winml-runtime",
        backend: RuntimeBackend = "cgc",
    ) -> WinMLPreTrainedModel:
        """Load a pre-built CGC MLIR artifact."""
        if runtime != "winml-runtime":
            raise ValueError("MLIR inputs require runtime='winml-runtime'.")
        if task == "text-generation":
            raise ValueError("from_mlir does not support task='text-generation'.")
        resolved_backend = resolve_runtime_api_backend(runtime, mlir_path, backend)

        mlir_path = Path(mlir_path)
        if not mlir_path.is_file():
            raise FileNotFoundError(f"CGC MLIR model not found: {mlir_path}")

        winml_class = get_winml_class(None, task)
        return winml_class(
            onnx_path=mlir_path,
            config=None,
            ep_device=ep_device,
            runtime=runtime,
            backend=resolved_backend,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        ep_device: WinMLEPDevice | None = None,
        *,
        device: str | None = None,
        ep: str | None = None,
        task: str | None = None,
        config: WinMLBuildConfig | dict[str, Any] | None = None,
        precision: str = "auto",
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        force_rebuild: bool = False,
        skip_build: bool = False,
        trust_remote_code: bool = False,
        shape_config: dict | None = None,
        model_type: str | None = None,
        provider_options: dict[str, str] | None = None,
        session_options: Callable[[], Any] | None = None,
        ep_config: EPConfig | None = None,
        allow_unsupported_nodes: bool = False,
        no_compile: bool = False,
        skip_optimize: bool = False,
        hack_max_optim_iterations: int = 3,
        runtime: RuntimeName = "winml-ort",
        backend: RuntimeBackend | None = None,
        **kwargs: Any,
    ) -> WinMLPreTrainedModel | WinMLCompositeModel:
        """Load appropriate WinML model based on task detection.

        Supports two input modes:

        **HF model path** (default): Runs the full pipeline --
        CONFIG -> LOAD -> BUILD (export -> optimize -> [quantize] -> [compile]) -> RUNTIME.

        **ONNX file path**: If ``model_id_or_path`` ends with ``.onnx`` and the
        file exists, skips HF loading and export, and runs optimize -> [quantize]
        -> [compile] directly via ``build_onnx_model()``. Requires ``config`` with
        ``loader.task`` set (task cannot be auto-detected from a bare ONNX file).

        Args:
            model_id_or_path: HF model ID, local path, or path to .onnx file.
            ep_device: Resolved (EP, device) target. Use ``resolve_device(EPDeviceTarget(...))``
                from ``session.ep_device`` to construct this. Required.
            task: Explicit task name. If None, auto-detected from config.
            config: WinMLBuildConfig for pipeline configuration.
                Required when model_id_or_path is an ONNX file.
            precision: Target precision ("auto", "fp32", "fp16", "int8", "int16").
                "auto" selects based on device (npu->int8, gpu->fp16, cpu->fp16).
            cache_dir: Directory for caching. If None, uses default cache dir.
            use_cache: If True (default), use persistent cache directory.
                If False, build in a temp directory and always rebuild.
            force_rebuild: If True, rebuild even if cached model exists.
            skip_build: Use the original ONNX or HF export without further build stages.
            ep_config: Runtime winml-ort session configuration, separate from
                build-stage compilation settings. Explicit provider_options
                override matching entries without modifying this configuration.
            trust_remote_code: Whether to trust remote code in HF models
            shape_config: Shape overrides passed to generate_build_config().
                Valid keys -- text: sequence_length; vision: height, width;
                audio: feature_size, nb_max_frames, audio_sequence_length.
            **kwargs: Additional arguments

        Returns:
            WinMLPreTrainedModel subclass (e.g., WinMLModelForImageClassification)
            with forward(), to(), and __call__() methods for HF compatibility.

        Raises:
            ValueError: If task cannot be detected or is not supported, or if
                an ONNX file is given without a config containing loader.task.
        """
        from ..utils.manifest import _artifact_lock
        from ..utils.model_input import ModelInputKind, classify_model_input, resolve_model_input

        if ep_config is not None and runtime != "winml-ort":
            raise ValueError("ep_config requires runtime='winml-ort'.")
        raw = str(model_id_or_path)
        path = Path(raw).expanduser()
        model_input = None
        # Local ONNX files can briefly disappear during publication. Protect the
        # routing decision, then release the lock before downloading or building.
        if path.suffix.lower() == ".onnx" and path.parent.is_dir():
            with _artifact_lock(path.parent, graph=path):
                model_input = classify_model_input(raw)
        if model_input is None or model_input.kind is ModelInputKind.HUB_ONNX:
            model_input = resolve_model_input(raw)
        model_id = model_input.local_path or model_input.raw
        backend = resolve_runtime_api_backend(runtime, model_id, backend)
        logger.info("Loading WinML model from: %s", model_id)
        request_device = (device or "auto").lower()
        request_ep = ep

        # Resolve a concrete target before every dispatch path, including
        # composites. Explicit incompatible requests intentionally propagate.
        if ep_device is None:
            from ..session import EPDeviceTarget, WinMLEPRegistry, resolve_device

            target = resolve_device(
                EPDeviceTarget(ep=ep or "auto", device=(device or "auto").lower()),
                backend=backend,
            )
            ep_device = WinMLEPRegistry.instance().auto_device(target)

        # =====================================================================
        # ONNX FAST PATH -- skip HF loading and export when given an .onnx file
        # =====================================================================
        if model_input.kind in (ModelInputKind.ONNX_FILE, ModelInputKind.HUB_ONNX):
            if config is not None and not isinstance(config, WinMLBuildConfig):
                raise TypeError("ONNX builds require config to be a WinMLBuildConfig.")
            return cls.from_onnx(
                onnx_path=Path(model_id),
                ep_device=ep_device,
                task=task,
                config=config,
                precision=precision,
                cache_dir=cache_dir,
                use_cache=use_cache,
                force_rebuild=force_rebuild,
                skip_build=skip_build,
                no_compile=no_compile,
                provider_options=provider_options,
                session_options=session_options,
                ep_config=ep_config,
                runtime=runtime,
                backend=backend,
                allow_unsupported_nodes=allow_unsupported_nodes,
                skip_optimize=skip_optimize,
                hack_max_optim_iterations=hack_max_optim_iterations,
                **kwargs,
            )

        # =====================================================================
        # COMPOSITE MODEL CHECK — delegate to WinMLCompositeModel.from_pretrained
        # when (model_type, task) is a registered composite (e.g., T5 translation,
        # Qwen text-generation).  AutoConfig is lightweight (~config.json only).
        # The registry probe (AutoConfig.from_pretrained) is gated on whether
        # `task` appears in any registered composite entry, avoiding an
        # unconditional network/disk round-trip for every non-composite call.
        # =====================================================================
        if task is not None:
            from . import hf as _hf  # noqa: F401 -- populate the registry before lookup
            from .winml.composite_model import COMPOSITE_MODEL_REGISTRY

            _known_composite_tasks = {t for (_, t) in COMPOSITE_MODEL_REGISTRY}
            if task in _known_composite_tasks:
                if model_type is None:
                    from transformers import AutoConfig

                    from ..loader import load_hf_config

                    _hf_cfg = load_hf_config(
                        AutoConfig, model_id, trust_remote_code=trust_remote_code
                    )
                    _model_type = getattr(_hf_cfg, "model_type", None)
                else:
                    _model_type = model_type
            else:
                _model_type = None

            if _model_type is not None and (_model_type, task) in COMPOSITE_MODEL_REGISTRY:
                # Resolve the concrete composite class for the (possibly
                # overridden) model_type so an explicit ``model_type`` (e.g.
                # "qwen3_transformer_only") selects its variant composite.  The
                # base ``WinMLCompositeModel.from_pretrained`` re-derives the
                # native model_type from the HF config, which would silently drop
                # the override and build the stock composite instead.
                composite_cls = COMPOSITE_MODEL_REGISTRY[(_model_type, task)]

                # The composite dispatch path requires a resolved ep_device;
                # downstream ``.device`` access assumes non-None (mirrors the
                # ONNX fast-path guard above).
                return composite_cls.from_pretrained(
                    model_id,
                    task,
                    device=request_device,
                    ep=request_ep,
                    ep_device=ep_device,
                    runtime=runtime,
                    backend=backend,
                    use_cache=use_cache,
                    force_rebuild=force_rebuild,
                    skip_build=skip_build,
                    trust_remote_code=trust_remote_code,
                    shape_config=shape_config,
                    precision=precision,
                    config=config,
                    cache_dir=cache_dir,
                    provider_options=provider_options,
                    session_options=session_options,
                    ep_config=ep_config,
                    allow_unsupported_nodes=allow_unsupported_nodes,
                    no_compile=no_compile,
                    skip_optimize=skip_optimize,
                    hack_max_optim_iterations=hack_max_optim_iterations,
                    **kwargs,
                )

        # =====================================================================
        # [1]-[3] BUILD PHASE - Create or reuse artifact files.
        # =====================================================================
        artifact = cls._build_pretrained_artifact(
            model_id,
            task=task,
            config=config,
            ep_device=ep_device,
            device=request_device,
            ep=ep,
            precision=precision,
            cache_dir=cache_dir,
            use_cache=use_cache,
            force_rebuild=force_rebuild,
            skip_build=skip_build,
            trust_remote_code=trust_remote_code,
            shape_config=shape_config,
            model_type=model_type,
            allow_unsupported_nodes=allow_unsupported_nodes,
            no_compile=no_compile,
            skip_optimize=skip_optimize,
            hack_max_optim_iterations=hack_max_optim_iterations,
            runtime=runtime,
            backend=backend,
            **kwargs,
        )
        onnx_path = artifact.result.final_onnx_path

        # =====================================================================
        # [4] RUNTIME PHASE - Return inference wrapper
        # =====================================================================
        winml_class = get_winml_class(artifact.model_type, artifact.task)
        logger.info("Creating inference wrapper: %s", winml_class.__name__)

        model = winml_class(
            onnx_path=onnx_path,
            config=artifact.hf_config,
            ep_device=ep_device,
            provider_options=provider_options,
            session_options=session_options,
            ep_config=ep_config,
            runtime=runtime,
            backend=backend,
        )
        model._build_config = artifact.build_config
        return model

    @classmethod
    def _build_pretrained_artifact(
        cls,
        model_id_or_path: str | Path,
        ep_device: WinMLEPDevice | None = None,
        *,
        device: str | None = None,
        ep: str | None = None,
        task: str | None = None,
        config: WinMLBuildConfig | dict[str, Any] | None = None,
        precision: str = "auto",
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        force_rebuild: bool = False,
        skip_build: bool = False,
        trust_remote_code: bool = False,
        shape_config: dict | None = None,
        model_type: str | None = None,
        allow_unsupported_nodes: bool = False,
        no_compile: bool = False,
        skip_optimize: bool = False,
        hack_max_optim_iterations: int = 3,
        runtime: RuntimeName = "winml-ort",
        backend: RuntimeBackend | None = None,
        **_kwargs: Any,
    ) -> _PretrainedArtifact:
        from ..utils.model_input import resolve_model_input

        model_input = resolve_model_input(str(model_id_or_path))
        model_id = model_input.local_path or model_input.raw
        backend = resolve_runtime_api_backend(runtime, model_id, backend)
        request_device = (device or "auto").lower()
        request_ep = ep

        if ep_device is None:
            from ..session import EPDeviceTarget, WinMLEPRegistry, resolve_device

            target = resolve_device(
                EPDeviceTarget(ep=request_ep or "auto", device=request_device),
                backend=backend,
            )
            ep_device = WinMLEPRegistry.instance().auto_device(target)
        runtime_device = ep_device.device.device_type.lower()
        runtime_ep = _resolved_ep_short_name(ep_device)
        skip_build = skip_build or _uses_cgc_online(runtime, backend, ep_device)

        from ..config import generate_hf_build_config

        build_config = generate_hf_build_config(
            model_id,
            task=task,
            override=config,
            shape_config=shape_config,
            device=runtime_device,
            precision=precision,
            ep=runtime_ep,
            export_policy_target=(request_device, request_ep),
            model_type=model_type,
            trust_remote_code=trust_remote_code,
            policy_overrides_config=True,
            no_compile=no_compile,
            backend=backend,
        )

        resolved_task = cast("str", build_config.loader.task)
        logger.debug("Generated config with task: %s", resolved_task)

        effective_trust = trust_remote_code or (
            build_config.loader.trust_remote_code if build_config.loader else False
        )
        from transformers import AutoConfig

        from ..loader import load_hf_config

        hf_config = load_hf_config(
            AutoConfig,
            model_id,
            trust_remote_code=effective_trust,
        )
        resolved_model_type = model_type or getattr(hf_config, "model_type", None) or "unknown"
        logger.debug("Model type: %s, task: %s", resolved_model_type, resolved_task)

        if use_cache:
            cache_dir_path = get_cache_dir(override=cache_dir)
        else:
            import tempfile

            cache_dir_path = Path(tempfile.mkdtemp(prefix="winml_"))
            force_rebuild = True
            logger.info("Cache disabled -- using temp directory: %s", cache_dir_path)

        cache_key = get_cache_key(
            get_task_abbrev(resolved_task),
            build_config.generate_cache_key(),
            _get_cache_build_controls(
                skip_build=skip_build,
                skip_optimize=skip_optimize,
                hack_max_optim_iterations=hack_max_optim_iterations,
            ),
        )
        output_dir = get_model_dir(model_id, cache_dir=cache_dir_path)

        from ..build import build_hf_model

        resolved_ep = ep
        if resolved_ep is None and build_config.compile is not None:
            resolved_ep = build_config.compile.ep_config.provider
        if resolved_ep is None:
            resolved_ep = _resolved_ep_short_name(ep_device)
        result = build_hf_model(
            config=build_config,
            output_dir=output_dir,
            model_id=model_id,
            rebuild=force_rebuild,
            skip_build=skip_build,
            trust_remote_code=trust_remote_code,
            cache_key=cache_key,
            ep=resolved_ep,
            device=ep_device.device.device_type.lower(),
            model_type=model_type,
            hf_config=hf_config,
            allow_unsupported_nodes=allow_unsupported_nodes,
            skip_optimize=skip_optimize,
            hack_max_optim_iterations=hack_max_optim_iterations,
        )
        return _PretrainedArtifact(
            result=result,
            build_config=build_config,
            hf_config=hf_config,
            task=resolved_task,
            model_type=resolved_model_type,
        )

    @classmethod
    def supported_tasks(cls) -> list[str]:
        """Get list of supported tasks."""
        return get_supported_tasks()
