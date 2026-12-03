# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Qwen3 genai bundle support built on :mod:`winml.modelkit.utils.genai`.

The generic, execution-provider-agnostic machinery (``PipelineStage``,
``DecoderIOMapping``, ``build_genai_config``, ``build_decoder_pipeline_stages``,
``write_genai_bundle``) lives in :mod:`winml.modelkit.utils.genai` so it can be
reused by other model families.

This module adds the **Qwen3-specific** layer on top: the Qwen3 transformer
stages run on an NPU backend, so this is where the per-EP ``session_options``
are constructed.  Three NPU execution providers are supported for the
transformer (context/iterator) stages:

* **QNN HTP** — Qualcomm Snapdragon NPU (``ep="qnn"``).
* **VitisAI** — AMD Ryzen AI NPU (``ep="vitisai"``).
* **OpenVINO** — Intel NPU via the plugin EP (``ep="openvino"``).

Keeping the EP-specific logic here lets the generic utilities stay universal
while the Qwen3 bundle emits the correct per-EP ``genai_config.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from ....onnx import strip_node_attrs
from ....session import lookup_device_spec, short_ep_name
from ....utils.constants import normalize_ep_name
from ....utils.genai import (
    DEFAULT_CONTEXT_FILENAME,
    DEFAULT_EMBEDDINGS_FILENAME,
    DEFAULT_ITERATOR_FILENAME,
    DEFAULT_LM_HEAD_FILENAME,
    DecoderIOMapping,
    PipelineStage,
    build_decoder_pipeline_stages,
    build_genai_config,
)
from ....utils.genai import (
    write_genai_bundle as _write_genai_bundle,
)
from ...winml.genai_bundle import (
    GenaiBundleRecipe,
    GenaiCompanionSpec,
    GenaiTarget,
    GenaiTransformerSpec,
    register_genai_bundle,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import onnx


# ---------------------------------------------------------------------------
# Qwen3-specific NPU execution-provider routing (QNN / VitisAI / OpenVINO)
# ---------------------------------------------------------------------------


def _stage_session_options(
    log_id: str,
    ep: str,
    device: str,
    *,
    provider_options: dict[str, str] | None = None,
    intra_op_num_threads: int = 2,
) -> dict:
    """Return session options for any cataloged EP/device target.

    Args:
        log_id: ORT log identifier.
        ep: Execution provider alias or full name.
        device: Concrete device category.
        provider_options: Options overlaid on the catalog defaults.
        intra_op_num_threads: Stage intra-op thread count.

    Returns:
        Dict suitable for the ``session_options`` key of a pipeline stage in
        ``genai_config.json``.
    """
    canonical = normalize_ep_name(ep)
    spec = lookup_device_spec(canonical, device)
    if spec is None:
        raise ValueError(f"Unsupported GenAI stage target: ep={ep!r}, device={device!r}")
    options = {**spec.default_provider_options, **(provider_options or {})}
    return {
        "log_id": log_id,
        "provider_options": [{short_ep_name(canonical): options}],
        "intra_op_num_threads": intra_op_num_threads,
        "inter_op_num_threads": 1,
    }


def _transformer_stage_session_options(
    ep: str,
    soc_model: str,
    *,
    device: str = "npu",
    openvino_weights_path: str | Path | None = None,
) -> tuple[dict | None, dict | None]:
    """Return ``(context, iterator)`` session_options for the given EP.

    Routes the Qwen3 transformer (context/iterator) stages to an NPU backend:

    * ``ep="qnn"`` -> Qualcomm QNN HTP (``soc_model`` selects the Snapdragon SoC).
    * ``ep="vitisai"`` -> AMD Ryzen AI NPU.
    * ``ep="openvino"`` -> Intel NPU or GPU selected by ``device``.

    Any other value (e.g. ``"cpu"``) leaves the stages on the default CPU
    provider.  Short aliases and full ``*ExecutionProvider`` names are both
    accepted (normalized via :func:`normalize_ep_name`).
    """
    canonical = normalize_ep_name(ep)
    device = device.lower()
    if canonical != "OpenVINOExecutionProvider" and openvino_weights_path is not None:
        raise ValueError("OpenVINO configuration requires ep='openvino'")
    if canonical == "QNNExecutionProvider":
        provider_options = {
            "backend_path": "QnnHtp.dll",
            "soc_model": soc_model,
        }
        return (
            _stage_session_options(
                "onnxruntime-genai.context", ep, "npu", provider_options=provider_options
            ),
            _stage_session_options(
                "onnxruntime-genai.iterator", ep, "npu", provider_options=provider_options
            ),
        )
    if canonical == "VitisAIExecutionProvider":
        provider_options = {
            "target": "waic_target_vaiml_cpp_me",
            "xmc_runner_config": "1",
            "no_linear_slice": "1",
        }
        return (
            _stage_session_options(
                "onnxruntime-genai.context",
                ep,
                "npu",
                provider_options=provider_options,
                intra_op_num_threads=8,
            ),
            _stage_session_options(
                "onnxruntime-genai.iterator",
                ep,
                "npu",
                provider_options=provider_options,
                intra_op_num_threads=8,
            ),
        )
    if canonical == "OpenVINOExecutionProvider":
        spec = lookup_device_spec(canonical, device)
        if spec is None:
            raise ValueError(f"OpenVINO {device.upper()} is missing from the EP/device catalog")
        openvino_options: dict[str, str] = {}
        if device == "npu":
            load_config = json.loads(spec.default_provider_options["load_config"])
            if openvino_weights_path is not None:
                load_config["NPU"]["WEIGHTS_PATH"] = str(
                    Path(openvino_weights_path).expanduser().resolve()
                )
            openvino_options["load_config"] = json.dumps(load_config, sort_keys=True)
        elif openvino_weights_path is not None:
            raise ValueError("OpenVINO weights path is only supported for device='npu'")
        return (
            _stage_session_options(
                "onnxruntime-genai.context",
                ep,
                device,
                provider_options=openvino_options,
            ),
            _stage_session_options(
                "onnxruntime-genai.iterator",
                ep,
                device,
                provider_options=openvino_options,
            ),
        )
    return None, None


# ---------------------------------------------------------------------------
# Qwen3-specific ONNX graph passes
# ---------------------------------------------------------------------------

# Attributes that com.microsoft::GroupQueryAttention requires for Qwen3.
# Any other attributes (e.g. k_quant_type, local_window_size, qk_output,
# smooth_softmax, v_quant_type) are default-valued extras injected by the
# TorchScript exporter from the ORT op schema; strip them so the bundle
# matches the expected minimal attribute set.
_GQA_KEEP_ATTRS = frozenset({"do_rotary", "kv_num_heads", "num_heads"})


def strip_gqa_default_attrs(model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove exporter-injected default attributes from Qwen3 GQA nodes.

    A ``transformer_onnx_pass`` for :func:`write_genai_bundle`: strips every
    attribute from ``com.microsoft::GroupQueryAttention`` nodes except the ones
    Qwen3 actually needs (:data:`_GQA_KEEP_ATTRS`), removing the default-valued
    extras the TorchScript exporter injects from the ORT op schema.  Mutates
    *model* in-place and returns it for convenient chaining.
    """
    return strip_node_attrs(model, "GroupQueryAttention", _GQA_KEEP_ATTRS, domain="com.microsoft")


# ---------------------------------------------------------------------------
# Qwen3-specific stage factory + bundle assembler
# ---------------------------------------------------------------------------


def build_qwen3_transformer_only_stages(
    context_onnx: str | Path,
    iterator_onnx: str | Path,
    num_layers: int,
    *,
    context_filename: str = DEFAULT_CONTEXT_FILENAME,
    iterator_filename: str = DEFAULT_ITERATOR_FILENAME,
    embeddings_filename: str = DEFAULT_EMBEDDINGS_FILENAME,
    lm_head_filename: str = DEFAULT_LM_HEAD_FILENAME,
    ep: str = "cpu",
    device: str = "npu",
    soc_model: str = "60",
    openvino_weights_path: str | Path | None = None,
) -> tuple[list[PipelineStage], DecoderIOMapping]:
    """Build the Qwen3 4-stage pipeline, routing ctx/iter per ``ep``/``device``.

    Qwen3-specific wrapper over
    :func:`winml.modelkit.utils.genai.build_decoder_pipeline_stages` that injects
    the accelerator ``session_options`` for the transformer stages. Tensor names are
    still discovered by introspecting the ONNX graphs, so nothing is hardcoded.

    Args:
        context_onnx: Path to the built prefill/context ONNX.
        iterator_onnx: Path to the built decode/iterator ONNX.
        num_layers: Number of transformer layers (``hf_config.num_hidden_layers``).
        context_filename: Bundle filename for the context model.
        iterator_filename: Bundle filename for the iterator model.
        embeddings_filename: Bundle filename for the embeddings model.
        lm_head_filename: Bundle filename for the lm_head model.
        ep: Execution provider for the ``context``/``iterator`` stages.
            ``"qnn"`` (Qualcomm), ``"vitisai"`` (AMD), or ``"openvino"`` (Intel)
            injects that EP's ``session_options`` while ``embeddings`` and
            ``lm_head`` stay on CPU. ``"cpu"`` (default) omits them.
        device: Device targeted by ``ep``. OpenVINO supports ``"npu"`` and
            ``"gpu"``; the other accelerated recipe targets use ``"npu"``.
        soc_model: Snapdragon SoC model number forwarded to the QNN backend when
            ``ep="qnn"``.  Default ``"60"`` targets Snapdragon 8 Gen 3.  Ignored
            for non-QNN EPs.
        openvino_weights_path: Optional default external-weights directory for
            OpenVINO.

    Returns:
        ``(stages, decoder_io)`` — see
        :func:`~winml.modelkit.utils.genai.build_decoder_pipeline_stages`.
    """
    ctx_opts, iter_opts = _transformer_stage_session_options(
        ep,
        soc_model,
        device=device,
        openvino_weights_path=openvino_weights_path,
    )
    return build_decoder_pipeline_stages(
        context_onnx,
        iterator_onnx,
        num_layers,
        context_filename=context_filename,
        iterator_filename=iterator_filename,
        embeddings_filename=embeddings_filename,
        lm_head_filename=lm_head_filename,
        context_session_options=ctx_opts,
        iterator_session_options=iter_opts,
    )


def write_genai_bundle(
    output_dir: str | Path,
    *,
    context_onnx: str | Path,
    iterator_onnx: str | Path,
    model_id: str,
    max_cache_len: int,
    prefill_seq_len: int,
    embeddings_src: str | Path | None = None,
    lm_head_src: str | Path | None = None,
    context_filename: str = DEFAULT_CONTEXT_FILENAME,
    iterator_filename: str = DEFAULT_ITERATOR_FILENAME,
    embeddings_filename: str = DEFAULT_EMBEDDINGS_FILENAME,
    lm_head_filename: str = DEFAULT_LM_HEAD_FILENAME,
    ep: str = "cpu",
    device: str = "npu",
    soc_model: str = "60",
    transformer_onnx_passes: Sequence[Callable[[onnx.ModelProto], onnx.ModelProto]] | None = None,
    openvino_weights_path: str | Path | None = None,
) -> Path:
    """Assemble a Qwen3 genai bundle, routing ctx/iter per ``ep``/``device``.

    Qwen3-specific wrapper over
    :func:`winml.modelkit.utils.genai.write_genai_bundle` that supplies the NPU
    ``session_options`` for the transformer stages.  See the generic function for
    the description of every other argument.

    Args:
        ep: Execution provider routing the transformer (context/iterator)
            stages — ``"qnn"`` (Qualcomm HTP), ``"vitisai"`` (AMD Ryzen AI),
            or ``"openvino"`` (Intel NPU/GPU);
            ``"cpu"`` (default) keeps every stage on CPU.
        device: Device targeted by ``ep``. OpenVINO supports ``"npu"`` and
            ``"gpu"``; the other accelerated recipe targets use ``"npu"``.
        soc_model: Snapdragon SoC model passed to the QNN backend when
            ``ep="qnn"``.  Default ``"60"`` = Snapdragon 8 Gen 3 / X Elite.
            Ignored for non-QNN EPs.
        transformer_onnx_passes: Optional ONNX graph transforms applied to the
            copied context/iterator models before ``genai_config.json`` is
            written.  Forwarded verbatim to the generic assembler.
        openvino_weights_path: Default external-weights directory for OpenVINO;
            defaults to the output bundle directory. Other EPs reject this option.

    Returns:
        Path to the written ``genai_config.json``.
    """
    device = device.lower()
    if (
        normalize_ep_name(ep) == "OpenVINOExecutionProvider"
        and device == "npu"
        and openvino_weights_path is None
    ):
        openvino_weights_path = output_dir
    ctx_opts, iter_opts = _transformer_stage_session_options(
        ep,
        soc_model,
        device=device,
        openvino_weights_path=openvino_weights_path,
    )
    return _write_genai_bundle(
        output_dir,
        context_onnx=context_onnx,
        iterator_onnx=iterator_onnx,
        model_id=model_id,
        max_cache_len=max_cache_len,
        prefill_seq_len=prefill_seq_len,
        embeddings_src=embeddings_src,
        lm_head_src=lm_head_src,
        context_filename=context_filename,
        iterator_filename=iterator_filename,
        embeddings_filename=embeddings_filename,
        lm_head_filename=lm_head_filename,
        context_session_options=ctx_opts,
        iterator_session_options=iter_opts,
        transformer_onnx_passes=transformer_onnx_passes,
    )


__all__ = [
    "DEFAULT_CONTEXT_FILENAME",
    "DEFAULT_EMBEDDINGS_FILENAME",
    "DEFAULT_ITERATOR_FILENAME",
    "DEFAULT_LM_HEAD_FILENAME",
    "QWEN3_GENAI_BUNDLE_RECIPE",
    "DecoderIOMapping",
    "PipelineStage",
    "build_decoder_pipeline_stages",
    "build_genai_config",
    "build_qwen3_transformer_only_stages",
    "strip_gqa_default_attrs",
    "write_genai_bundle",
]


# ---------------------------------------------------------------------------
# Genai-bundle recipe registration
# ---------------------------------------------------------------------------
#
# Register Qwen3 as a genai-bundle family so ``winml build`` can assemble the
# full onnxruntime-genai bundle in one command (see
# ``winml.modelkit.models.winml.genai_bundle``).  Registered at import time so
# merely importing ``winml.modelkit.models.hf`` populates the registry,
# mirroring the composite-model registration pattern.
QWEN3_GENAI_BUNDLE_RECIPE = register_genai_bundle(
    GenaiBundleRecipe(
        family="qwen3",
        transformer=GenaiTransformerSpec(
            model_type="qwen3_transformer_only",
            task="text-generation",
            precision="w8a16",
            context_sub_model="decoder_prefill",
            iterator_sub_model="decoder_gen",
        ),
        companions=(
            GenaiCompanionSpec(
                role="embeddings",
                model_type="qwen3_embeddings_only",
                task="feature-extraction",
                precision="fp32",
            ),
            GenaiCompanionSpec(
                role="lm_head",
                model_type="qwen3_lm_head_only",
                task="feature-extraction",
                precision="w4a32",
            ),
        ),
        assemble=write_genai_bundle,
        supported_targets=(
            GenaiTarget(ep="qnn", device="npu"),  # Qualcomm Snapdragon NPU
            GenaiTarget(ep="vitisai", device="npu"),  # AMD Ryzen AI NPU
            GenaiTarget(ep="openvino", device="npu"),  # Intel NPU
            GenaiTarget(ep="openvino", device="gpu"),  # Intel GPU
            GenaiTarget(ep="cpu", device="cpu"),
        ),
        transformer_onnx_passes=(strip_gqa_default_attrs,),
        max_cache_len=2048,
        prefill_seq_len=64,
        soc_model="60",
    )
)
