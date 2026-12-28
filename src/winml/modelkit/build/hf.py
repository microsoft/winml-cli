# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Build API for HuggingFace models.

Core pipeline: Load -> Export -> Optimize -> [Analyze] -> [Quantize] -> [Compile]

This module is the PRIMARY owner of the build pipeline. CLI and
WinMLAutoModel.from_pretrained() are consumers of this API.

Design Principles:
    1. CONFIG-DRIVEN: All pipeline behavior from WinMLBuildConfig
    2. NO HARDCODED LOGIC: Shapes, tasks, model types all from config
    3. EXPLICIT OUTPUT: User controls where artifacts go
    4. INTERMEDIATE PRESERVATION: All stage outputs kept for debugging
    5. PORTABLE-FIRST: Produce device-agnostic ONNX before compile
"""

from __future__ import annotations

import datetime
import gc
import json
import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..export import export_onnx
from ..onnx import copy_onnx_model
from ..utils import MANIFEST_FILENAME, ManifestStage, WinMLManifest
from .common import StagesResult, _build_workspace, run_build_stages


if TYPE_CHECKING:
    import torch.nn as nn

    from ..config import WinMLBuildConfig

logger = logging.getLogger(__name__)


# =============================================================================
# BUILD RESULT
# =============================================================================


@dataclass
class BuildResult:
    """Result of a build pipeline execution.

    Attributes:
        output_dir: Directory containing all artifacts.
        final_onnx_path: Path to final ONNX model (output_dir/model.onnx).
        config_path: Path to persisted config (output_dir/winml_build_config.json).
        stages_completed: Names of stages that ran (e.g., ["export", "optimize"]).
        stages_skipped: Names of stages that were skipped.
        stage_timings: Per-stage elapsed time in seconds.
        elapsed: Total build time in seconds.
        reused: True if existing artifact was found and no build ran.
    """

    output_dir: Path
    final_onnx_path: Path
    config_path: Path
    stages_completed: list[str] = field(default_factory=list)
    stages_skipped: list[str] = field(default_factory=list)
    stage_timings: dict[str, float] = field(default_factory=dict)
    elapsed: float = 0.0
    reused: bool = False
    manifest_path: Path | None = None

    def _published_to(self, output_dir: Path) -> BuildResult:
        """Point a staged build's result at its published artifacts."""
        return replace(
            self,
            output_dir=output_dir,
            final_onnx_path=output_dir / self.final_onnx_path.name,
            config_path=output_dir / self.config_path.name,
            manifest_path=output_dir / self.manifest_path.name if self.manifest_path else None,
        )


# =============================================================================
# BUILD API
# =============================================================================


def build_hf_model(
    config: WinMLBuildConfig,
    output_dir: Path,
    *,
    model_id: str | None = None,
    pytorch_model: nn.Module | None = None,
    rebuild: bool = False,
    skip_build: bool = False,
    trust_remote_code: bool = False,
    random_init: bool = False,
    cache_key: str | None = None,
    ep: str | None = None,
    device: str | None = None,
    model_type: str | None = None,
    hf_config: Any | None = None,
    **kwargs: Any,
) -> BuildResult:
    """Build an ONNX model from a HuggingFace model architecture.

    Pipeline: [Load] -> Export -> Optimize -> [Analyze] -> [Quantize] -> [Compile]

    The Analyze stage runs an iterative autoconf loop: after optimization,
    the static analyzer detects missed fusion opportunities and feeds them
    back for re-optimization until convergence.

    Args:
        config: Complete build configuration (from ``WinMLBuildConfig.from_dict()``).
            Must contain loader, export, optim sections. quant and compile
            are optional (``None`` = skip stage).
        output_dir: Directory for all build artifacts. Created if missing.
        model_id: HuggingFace model ID for pretrained weights.
            If ``None`` and ``pytorch_model`` is ``None``, instantiates model
            with random/init weights using ``config.loader.model_type``.
        pytorch_model: Pre-loaded PyTorch model. If provided, model_id is
            only used for labeling (not loading).
        rebuild: If True, overwrite existing artifacts and re-run pipeline.
        skip_build: Export ONNX without optimization, analysis, quantization, or compilation.
        trust_remote_code: Whether to trust remote code when loading HF models.
        cache_key: Optional prefix for artifact filenames.
        ep: Target execution provider for the analyzer (e.g., ``"qnn"``).
            If ``None``, analyzer runs without EP filter (all-EP aggregation).
        device: Target device for the analyzer (e.g., ``"NPU"``).
            If ``None``, analyzer runs without device filter.
        **kwargs: Additional options extracted by key:
            - ``hack_max_optim_iterations`` (int, default 3): TEMPORARY HACK —
              Max analyzer iterations. 0 disables analyzer.
              TODO: Move to global env / build config.
            - ``allow_unsupported_nodes`` (bool, default False): If True, warn
              instead of raising when unsupported nodes persist after analysis.
            - ``use_external_data`` (bool, default True): Whether to use ONNX
              external data format. Default True for large model compatibility.
              TODO: Move to global env / build config.

    Returns:
        BuildResult with paths to artifacts and build metadata.

    Raises:
        ValueError: If config is invalid or missing required fields.
        RuntimeError: If a pipeline stage fails, or if unsupported nodes persist
            after analyzer convergence.
    """
    # TODO: Move hack_max_optim_iterations to global env config
    skip_optimize: bool = kwargs.get("skip_optimize", False)
    hack_max_optim_iterations: int = kwargs.get("hack_max_optim_iterations", 3)

    start_time = time.monotonic()

    # =========================================================================
    # [0] VALIDATE & SETUP
    # =========================================================================
    if model_id is not None and not model_id.strip():
        raise ValueError("model_id cannot be an empty string")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path exists but is not a directory: {output_dir}")

    try:
        config.validate()
    except ValueError as e:
        raise ValueError(f"Config validation failed before build: {e}") from e

    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{cache_key}_" if cache_key else ""
    final_path = output_dir / f"{prefix}model.onnx"
    config_path = output_dir / f"{prefix}winml_build_config.json"
    manifest_path = output_dir / f"{prefix}{MANIFEST_FILENAME}"

    # Check for existing artifact (skip build if present and not rebuilding)
    if final_path.exists() and not rebuild:
        logger.info("Existing artifact found: %s", final_path)
        return BuildResult(
            output_dir=output_dir,
            final_onnx_path=final_path,
            config_path=config_path,
            reused=True,
            elapsed=time.monotonic() - start_time,
        )

    with _build_workspace(
        output_dir,
        prefix=prefix,
        stage_prefix=prefix,
        config=config,
        rebuild=rebuild,
        metadata=(config_path, manifest_path),
        skip_optimize=skip_optimize or config.skip_optimize,
        max_iterations=hack_max_optim_iterations,
        skip_build=skip_build,
    ) as staging:
        if staging == output_dir:
            if not final_path.is_file():
                raise FileNotFoundError(
                    f"Cached model changed during reuse: {final_path}. Retry the build."
                )
            return BuildResult(
                output_dir=output_dir,
                final_onnx_path=final_path,
                config_path=config_path,
                reused=True,
                elapsed=time.monotonic() - start_time,
            )
        result = _run_hf_build(
            config=config,
            output_dir=staging,
            model_id=model_id,
            pytorch_model=pytorch_model,
            skip_build=skip_build,
            trust_remote_code=trust_remote_code,
            random_init=random_init,
            cache_key=cache_key,
            ep=ep,
            device=device,
            model_type=model_type,
            hf_config=hf_config,
            kwargs=kwargs,
            start_time=start_time,
        )
    return result._published_to(output_dir)


def _run_hf_build(
    *,
    config: WinMLBuildConfig,
    output_dir: Path,
    model_id: str | None,
    pytorch_model: nn.Module | None,
    skip_build: bool,
    trust_remote_code: bool,
    random_init: bool,
    cache_key: str | None,
    ep: str | None,
    device: str | None,
    model_type: str | None,
    hf_config: Any | None,
    kwargs: dict[str, Any],
    start_time: float,
) -> BuildResult:
    hack_max_optim_iterations: int = kwargs.get("hack_max_optim_iterations", 3)
    allow_unsupported_nodes: bool = kwargs.get("allow_unsupported_nodes", False)
    skip_optimize: bool = kwargs.get("skip_optimize", False)

    # ONNX-level kwargs forwarded to export, optimize, quantize stages
    onnx_kwargs = {
        "use_external_data": kwargs.get("use_external_data", True),
    }

    # Artifact naming — optionally prefixed when cache_key is set so that
    # multiple task/config variants can coexist in one directory.
    def _name(base: str) -> str:
        return f"{cache_key}_{base}" if cache_key else base

    export_path = output_dir / _name("export.onnx")
    optimized_path = output_dir / _name("optimized.onnx")
    quantized_path = output_dir / _name("quantized.onnx")
    compiled_path = output_dir / _name("compiled.onnx")
    final_path = output_dir / _name("model.onnx")
    config_path = output_dir / _name("winml_build_config.json")
    analyze_result_path = output_dir / _name("analyze_result.json")
    manifest_path = output_dir / _name(MANIFEST_FILENAME)

    stages_completed: list[str] = []
    stages_skipped: list[str] = []
    stage_timings: dict[str, float] = {}
    model_label = model_id or "random-init"

    # =========================================================================
    # [1] LOAD — Get PyTorch model (skip if pre-loaded)
    # =========================================================================
    task = config.loader.task
    logger.info("Building model: %s (task=%s)", model_label, task)

    if pytorch_model is None:
        pytorch_model = _load_model(
            config,
            model_id,
            trust_remote_code,
            random_init=random_init,
            hf_config=hf_config,
            model_type=model_type,
        )

    # =========================================================================
    # [2] EXPORT — PyTorch -> ONNX
    # =========================================================================
    logger.info("Exporting to ONNX...")
    t0 = time.monotonic()
    # config.export is None only for the ONNX build path (build_onnx_model);
    # this is the HF path so the field must be populated.
    assert config.export is not None, "build_hf_model requires config.export"
    export_onnx(
        model=pytorch_model,
        output_path=export_path,
        export_config=config.export,
        model_id=model_label,
        task=task,
        verbose=False,
        **onnx_kwargs,
    )
    stage_timings["export"] = time.monotonic() - t0
    stages_completed.append("export")
    logger.info("Export done (%.1fs) -> %s", stage_timings["export"], export_path)
    del pytorch_model
    gc.collect()

    # =========================================================================
    # [3]-[6] OPTIMIZE -> QUANTIZE -> COMPILE -> FINALIZE
    # Shared with build_onnx_model via ``common.run_build_stages``.
    # =========================================================================
    if skip_build:
        copy_onnx_model(export_path, final_path)
        config_path.write_text(json.dumps(config.to_dict(), indent=2))
        stages = StagesResult(
            current_path=final_path,
            is_pre_quantized=False,
            stages_skipped=["optimize", "quantize", "compile"],
        )
    else:
        stages = run_build_stages(
            current_path=export_path,
            optimized_path=optimized_path,
            quantized_path=quantized_path,
            compiled_path=compiled_path,
            final_path=final_path,
            config=config,
            config_path=config_path,
            ep=ep,
            device=device,
            hack_max_optim_iterations=hack_max_optim_iterations,
            skip_optimize=skip_optimize or config.skip_optimize,
            allow_unsupported_nodes=allow_unsupported_nodes,
            analyze_result_path=analyze_result_path,
            onnx_kwargs=onnx_kwargs,
        )
    stages_completed.extend(stages.stages_completed)
    stages_skipped.extend(stages.stages_skipped)
    stage_timings.update(stages.stage_timings)
    analyze_iterations = stages.analyze_iterations
    analyze_unsupported_nodes = stages.analyze_unsupported_nodes
    analyze_details = stages.analyze_details
    quant_result = stages.quant_result

    elapsed = time.monotonic() - start_time
    logger.info("Build complete in %.1fs -> %s", elapsed, final_path)

    # =========================================================================
    # [7] BUILD MANIFEST — Machine-readable build provenance
    # =========================================================================
    manifest_stages: list[ManifestStage] = []
    stage_filenames = {
        "export": export_path.name,
        "optimize": optimized_path.name,
        "quantize": quantized_path.name,
        "compile": compiled_path.name,
    }
    for stage_name in ["export", "optimize", "quantize", "compile"]:
        if stage_name in stages_completed:
            stage = ManifestStage(
                name=stage_name,
                status="completed",
                filename=stage_filenames[stage_name],
                elapsed_seconds=round(stage_timings.get(stage_name, 0), 3),
            )
            # Thread QuantizeResult metrics into manifest
            if stage_name == "quantize" and quant_result is not None:
                stage.nodes_quantized = quant_result.nodes_quantized
                stage.nodes_skipped = quant_result.nodes_skipped
                stage.calibration_time_seconds = round(quant_result.calibration_time_seconds, 3)
                stage.qdq_insertion_time_seconds = round(quant_result.qdq_insertion_time_seconds, 3)
            manifest_stages.append(stage)
        elif stage_name in stages_skipped:
            manifest_stages.append(ManifestStage(name=stage_name, status="skipped"))

    manifest = WinMLManifest(
        source="hf",
        model_id=model_label,
        task=task,
        cache_key=cache_key,
        config_hash=cache_key.rsplit("_", 1)[-1] if cache_key and "_" in cache_key else None,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        elapsed_seconds=round(elapsed, 3),
        final_artifact=final_path.name,
        stages=manifest_stages,
        analyze_iterations=analyze_iterations,
        analyze_unsupported_node_count=analyze_unsupported_nodes,
        analyze_details=analyze_details,
    )
    manifest.save(manifest_path)

    return BuildResult(
        output_dir=output_dir,
        final_onnx_path=final_path,
        config_path=config_path,
        stages_completed=stages_completed,
        stages_skipped=stages_skipped,
        stage_timings=stage_timings,
        elapsed=elapsed,
        manifest_path=manifest_path,
    )


# =============================================================================
# INTERNAL HELPERS
# =============================================================================


def _load_model(
    config: WinMLBuildConfig,
    model_id: str | None,
    trust_remote_code: bool,
    random_init: bool = False,
    hf_config: Any | None = None,
    model_type: str | None = None,
) -> Any:
    """Load PyTorch model — pretrained or random weights.

    Args:
        config: Build config (loader fields used).
        model_id: HuggingFace model ID or local path.
        trust_remote_code: Whether to trust remote code.
        random_init: If True, build with random weights (no download).
        hf_config: Optional pre-loaded ``PretrainedConfig`` to reuse. When
            provided, skips the ``AutoConfig.from_pretrained`` round-trip in
            both the random-init path and the pretrained ``load_hf_model``
            path (PR #719 dedup pattern).
    """
    task = config.loader.task
    attn_implementation = (
        config.export.compatibility.transformers_attention if config.export else None
    )

    if random_init:
        from transformers import AutoConfig

        from ..loader import load_hf_config

        if hf_config is not None:
            pass
        elif model_id is not None:
            hf_config = load_hf_config(AutoConfig, model_id, trust_remote_code=trust_remote_code)
        else:
            logger.warning(
                "--random-init without --model falls back to AutoConfig.for_model() "
                "class defaults, which may differ from pretrained configs and cause "
                "export failures. "
                "Prefer passing model_id when --random-init=True"
            )
            model_type = config.loader.model_type
            if model_type is None:
                raise ValueError(
                    "Random-weight build requires 'model_type' in loader config.\n"
                    "Options:\n"
                    "  1. Provide --model <model_id> to use pretrained weights\n"
                    "  2. Ensure config has loader.model_type (e.g., 'bert', 'resnet')\n"
                    "  3. Regenerate config: winml config -m <model_id> -o config.json"
                )
            hf_config = AutoConfig.for_model(model_type)

        # Prefer explicit model_class from loader config (set by winml config),
        # fall back to resolve_hf_model_class for auto-detection.
        # Annotated Any: resolvers return bare `type`, but the actual classes are
        # HF model classes with extra methods (from_config, from_pretrained, etc.)
        # that bare `type` doesn't expose.
        model_class: Any = None
        if config.loader.model_class:
            from ..loader import resolve_hf_model_class

            try:
                model_class = resolve_hf_model_class(config.loader.model_class)
            except ImportError:
                logger.warning(
                    "Could not resolve model_class '%s', falling back to auto-detect",
                    config.loader.model_class,
                )

        if model_class is None:
            from ..loader.resolution import resolve_task

            model_class = resolve_task(hf_config, task=task).model_class

        model_label = model_id or config.loader.model_type
        logger.info("Creating random-weight model: %s (from %s)", model_class.__name__, model_label)
        model_kwargs: dict[str, Any] = {}
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation
        return model_class.from_config(hf_config, **model_kwargs)

    if model_id is not None:
        from ..loader import load_hf_model

        effective_trust = trust_remote_code or config.loader.trust_remote_code
        pytorch_model, _, _ = load_hf_model(
            model_name_or_path=model_id,
            task=task,
            model_class=config.loader.model_class,
            user_script=config.loader.user_script,
            trust_remote_code=effective_trust,
            hf_config=hf_config,
            model_type=model_type,
            attn_implementation=attn_implementation,
        )
        return pytorch_model

    raise ValueError("Impossible to load model: no model_id provided and random_init=False.")
