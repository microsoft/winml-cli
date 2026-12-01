# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Configuration for evaluation module."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from ..utils.constants import EPNameOrAlias, RuntimeBackend
from ..utils.eval_utils import EvalMode, InputMode, parse_input_mode, read_input_mode


EvalRuntime = Literal["winml-ort", "winml-runtime", "pytorch"]

# Comparing a whole input operates on already-built local models.
WHOLE_INPUT_OPTIONS = frozenset(
    {
        "mode",
        "input_mode",
        "model_path",
        "runtime",
        "backend",
        "device",
        "device_luid",
        "ep",
        "input_data",
        "output_data",
        "output_path",
        "cgc_lowering_target",
        "allow_cpu_fallback",
        "reference_path",
        "reference_device",
        "reference_device_luid",
        "reference_ep",
    }
)


@dataclass
class DatasetConfig:
    """Dataset configuration, aligned with HF load_dataset() API.

    Attributes:
        path: HF dataset path (e.g., "imagenet-1k", "nyu-mll/glue").
        name: Config name for multi-config datasets (e.g., "mrpc").
        split: Dataset split.
        samples: Number of samples to evaluate.
        shuffle: Whether to shuffle before sampling for label coverage.
        seed: Random seed for reproducible shuffling.
        columns_mapping: Column name overrides as key=value pairs.
            If empty, consumer uses its own defaults.
        streaming: Whether to stream dataset (avoids full download).
        revision: Git revision (branch, tag, or commit) to load. Useful for
            datasets pinned to a specific snapshot (e.g.
            ``refs/convert/parquet``).
        build_script: Path to a Python script that builds the dataset locally.
            When set alongside ``path``, the script is invoked with
            ``--output <path>`` before the dataset is loaded.
        label_mapping_file: Path to a JSON file with label mapping.
            Resolved into ``label_mapping`` at eval time.
    """

    path: str | None = field(default=None, metadata={"cli_name": "dataset_path"})
    name: str | None = field(default=None, metadata={"cli_name": "dataset_name"})
    split: str = "validation"
    samples: int = 100
    shuffle: bool = True
    seed: int = 42
    columns_mapping: dict[str, str] = field(default_factory=dict)
    label_mapping: dict[str, int] | None = None
    streaming: bool = False
    revision: str | None = field(default=None, metadata={"cli_name": "dataset_revision"})
    build_script: str | None = field(default=None, metadata={"cli_name": "dataset_script"})
    label_mapping_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = {
            "split": self.split,
            "samples": self.samples,
            "shuffle": self.shuffle,
            "seed": self.seed,
        }
        if self.path is not None:
            result["path"] = self.path
        if self.name is not None:
            result["name"] = self.name
        if self.columns_mapping:
            result["columns_mapping"] = self.columns_mapping
        if self.label_mapping:
            result["label_mapping"] = self.label_mapping
        if self.streaming:
            result["streaming"] = self.streaming
        if self.revision is not None:
            result["revision"] = self.revision
        if self.build_script is not None:
            result["build_script"] = self.build_script
        if self.label_mapping_file is not None:
            result["label_mapping_file"] = self.label_mapping_file
        return result


def _serialize_export_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    """Render export overrides JSON-safe for :meth:`WinMLEvaluationConfig.to_dict`.

    ``--input-specs`` is parsed into ``InputTensorSpec`` objects (via
    ``load_export_overrides``), which are not JSON serializable; convert them to
    plain dicts. Every other override key (``dynamic_axes`` mapping, opset ints,
    bool flags) is already JSON-safe and passed through unchanged.
    """
    serialized: dict[str, Any] = {}
    for key, value in overrides.items():
        if key == "input_tensors" and isinstance(value, list):
            serialized[key] = [
                spec.to_dict() if hasattr(spec, "to_dict") else spec for spec in value
            ]
        else:
            serialized[key] = value
    return serialized


@dataclass
class WinMLEvaluationConfig:
    """Configuration for model evaluation.

    Attributes:
        model_id: HuggingFace model ID for config/preprocessor resolution.
        model_path: Path to an ONNX or MLIR model file, or a ``{role: path}`` dict for
            composite models (e.g. ``{"image-encoder": "...", "text-encoder": "..."}``).
            None = build from model_id.
        input_data: Named NPZ inputs for compare. By default the first axis is the
            sample axis. With ``input_mode="whole"`` the archive is one inference input.
        input_mode: How compare interprets the NPZ. ``"samples"`` uses the model's
            sample batching rules. ``"whole"`` preserves every input shape and dtype
            and requires a local model and either reference_path or output_data.
        output_data: Optional destination for named candidate outputs with ``input_mode="whole"``.
        cgc_lowering_target: Optional GPU CGC compiler target for source ONNX capture.
        allow_cpu_fallback: Optional WinMLCG execution provider fallback policy for capture.
        reference_path: Path to an ONNX file used as the reference in
            ``--mode compare``. When set, both ``model_path`` and ``reference_path``
            load as WinML model instances and their output tensors are compared
            directly, so no ``model_id`` / ``task`` / HF reference is needed.
        reference_device: Device used for a reference ONNX model. Defaults to CPU.
        reference_device_luid: Optional physical adapter LUID for a reference
            ONNX model.
        reference_ep: Explicit execution provider for a reference ONNX model.
        task: HF pipeline task. Auto-detected from model_id if omitted.
        device: Target device for inference.
        device_luid: Optional adapter LUID from ``winml sys`` used to select a
            physical adapter within the resolved EP/device pair.
        ep: Explicit execution provider (e.g., "qnn", "dml"). Overrides
            device-to-provider mapping when provided.
        shape_config: Shape overrides for the auto-generated HuggingFace export
            config. Only used when building from ``model_id`` (ignored for
            pre-built ONNX inputs).
        export_overrides: Sparse ONNX export overrides
            (``--input-specs``/``--export-config``/``--dynamic-axes``) merged
            under the build config's ``export`` section. Only used when building
            from ``model_id`` (ignored for pre-built ONNX inputs).
        dataset: Dataset configuration.
        output_path: Path to write JSON results.
        runtime: Evaluation runtime.

            - ``"winml-ort"`` (default): export Hugging Face checkpoints to ONNX
              and evaluate with WinML.
            - ``"winml-runtime"``: evaluate a pre-built CGC MLIR artifact.
            - ``"pytorch"``: evaluate the original Hugging Face checkpoint.
        mode: Evaluation mode (see :data:`EvalMode`).

            - ``"onnx"`` (default): evaluate the candidate model on the
              labeled dataset.
            - ``"compare"``: compare candidate vs reference output tensors
              on identical random inputs and report tensor-similarity
              metrics per output tensor. When ``reference_path`` is set,
              the reference is a second ONNX file instead of the HF model.

    Usage:
        config = WinMLEvaluationConfig(
            model_id="microsoft/resnet-50",
            dataset=DatasetConfig(path="imagenet-1k", samples=10),
        )
    """

    model_id: str | None = None
    model_path: str | dict[str, str] | None = None
    input_data: str | None = None
    input_mode: InputMode = field(default="samples", kw_only=True)
    output_data: str | None = field(default=None, kw_only=True)
    cgc_lowering_target: str | None = field(default=None, kw_only=True)
    allow_cpu_fallback: bool | None = field(default=None, kw_only=True)
    reference_path: str | None = field(default=None, metadata={"cli_name": "reference"})
    reference_device: str = "cpu"
    reference_device_luid: str | None = None
    reference_ep: EPNameOrAlias | None = None
    task: str | None = None
    device: str = "auto"
    device_luid: str | None = None
    precision: str = "auto"
    ep: EPNameOrAlias | None = None
    allow_unsupported_nodes: bool = False
    # Build-pipeline toggles, applied when building from model_id (ignored for
    # pre-built ONNX inputs). Shared semantics with winml build/perf.
    quant: bool = True
    optimize: bool = True
    analyze: bool = True
    max_optim_iterations: int | None = None
    # HuggingFace export overrides, applied only when building from model_id
    # (ignored for pre-built ONNX inputs). Shared semantics with winml
    # build/perf: ``shape_config`` is passed straight to from_pretrained, while
    # ``export_overrides`` (--input-specs/--export-config/--dynamic-axes) is
    # merged under the build config's ``export`` section.
    shape_config: dict | None = None
    export_overrides: dict[str, Any] | None = None
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    output_path: Path | None = field(default=None, metadata={"cli_name": "output"})
    mode: EvalMode = "onnx"
    skip_build: bool = True
    use_cache: bool = True
    rebuild: bool = False
    runtime: EvalRuntime = "winml-ort"
    backend: RuntimeBackend | None = None
    trust_remote_code: bool = False
    _auto_device_selected: bool = field(default=False, repr=False, compare=False, kw_only=True)
    _pipeline_device_override: str | None = field(
        default=None,
        repr=False,
        compare=False,
        kw_only=True,
    )

    @property
    def pipeline_device(self) -> str:
        """Return the tensor-placement device expected by Transformers pipelines."""
        if self._pipeline_device_override is not None:
            return self._pipeline_device_override
        if self.runtime == "pytorch" and self.device.lower() == "gpu":
            return "cuda"
        return "cpu"

    def validate_input_mode_options(self) -> None:
        """Validate input interpretation and the options supported by that mode."""
        if parse_input_mode(self.input_mode) == "whole":
            if self.mode != "compare":
                raise ValueError("--input-mode whole requires --mode compare.")
            defaults = WinMLEvaluationConfig()
            invalid = [
                f.name
                for f in fields(self)
                if f.name not in WHOLE_INPUT_OPTIONS
                and not f.name.startswith("_")
                and getattr(self, f.name) != getattr(defaults, f.name)
            ]
            if invalid:
                raise ValueError(
                    f"Unsupported options for --input-mode whole: {', '.join(invalid)}"
                )
        elif any(
            v is not None
            for v in (
                self.output_data,
                self.cgc_lowering_target,
                self.allow_cpu_fallback,
            )
        ):
            raise ValueError(
                "--output-data, --cgc-lowering-target and --allow-cpu-fallback "
                "require --mode compare --input-mode whole."
            )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        result: dict = {"runtime": self.runtime}
        if self.backend is not None:
            result["backend"] = self.backend
        if self.model_id is not None:
            result["model_id"] = self.model_id
        if self.model_path is not None:
            result["model_path"] = self.model_path
        if self.input_data is not None:
            result["input_data"] = self.input_data
        if self.mode == "compare" or self.input_mode != "samples":
            result["input_mode"] = self.input_mode
        if self.output_data is not None:
            result["output_data"] = str(self.output_data)
        if self.cgc_lowering_target is not None:
            result["cgc_lowering_target"] = self.cgc_lowering_target
        if self.allow_cpu_fallback is not None:
            result["allow_cpu_fallback"] = self.allow_cpu_fallback
        if self.reference_path is not None:
            result["reference_path"] = self.reference_path
            result["reference_device"] = self.reference_device
            if self.reference_device_luid is not None:
                result["reference_device_luid"] = self.reference_device_luid
        if self.reference_ep is not None:
            result["reference_ep"] = self.reference_ep
        if self.task is not None:
            result["task"] = self.task
        if self.device != "auto" or self.input_mode != "whole":
            result["device"] = self.device
        if self.device_luid is not None:
            result["device_luid"] = self.device_luid
        if self.precision != "auto":
            result["precision"] = self.precision
        if self.ep is not None:
            result["ep"] = self.ep
        if self.allow_unsupported_nodes:
            result["allow_unsupported_nodes"] = self.allow_unsupported_nodes
        # Emit build toggles only when they deviate from the default so the
        # serialized config stays minimal.
        if not self.quant:
            result["quant"] = self.quant
        if not self.optimize:
            result["optimize"] = self.optimize
        if not self.analyze:
            result["analyze"] = self.analyze
        if self.max_optim_iterations is not None:
            result["max_optim_iterations"] = self.max_optim_iterations
        if self.shape_config:
            result["shape_config"] = self.shape_config
        if self.export_overrides:
            result["export_overrides"] = _serialize_export_overrides(self.export_overrides)
        if self.input_mode != "whole":
            result["dataset"] = self.dataset.to_dict()
        if self.output_path is not None:
            result["output_path"] = str(self.output_path)
        if self.mode != "onnx":
            result["mode"] = self.mode
        if self.input_mode != "whole" and self.runtime in ("winml-ort", "winml-runtime"):
            result["skip_build"] = self.skip_build
            result["use_cache"] = self.use_cache
            result["rebuild"] = self.rebuild
        if self.trust_remote_code:
            result["trust_remote_code"] = True
        return result

    @classmethod
    def from_dict(cls, data: dict) -> WinMLEvaluationConfig:
        """Create from dictionary, ignoring unknown fields."""
        ds_data = data.get("dataset", {})
        dataset = DatasetConfig(
            path=ds_data.get("path"),
            name=ds_data.get("name"),
            split=ds_data.get("split", "validation"),
            samples=ds_data.get("samples", 100),
            shuffle=ds_data.get("shuffle", True),
            seed=ds_data.get("seed", 42),
            columns_mapping=ds_data.get("columns_mapping", {}),
            streaming=ds_data.get("streaming", False),
            revision=ds_data.get("revision"),
            build_script=ds_data.get("build_script"),
            label_mapping_file=ds_data.get("label_mapping_file"),
        )
        return cls(
            model_id=data.get("model_id"),
            model_path=data.get("model_path"),
            input_data=data.get("input_data"),
            input_mode=read_input_mode(data),
            output_data=data.get("output_data"),
            cgc_lowering_target=data.get("cgc_lowering_target"),
            allow_cpu_fallback=data.get("allow_cpu_fallback"),
            reference_path=data.get("reference_path"),
            reference_device=data.get("reference_device", "cpu"),
            reference_device_luid=data.get("reference_device_luid"),
            reference_ep=data.get("reference_ep"),
            task=data.get("task"),
            device=data.get("device", "auto"),
            device_luid=data.get("device_luid"),
            precision=data.get("precision", "auto"),
            ep=data.get("ep"),
            allow_unsupported_nodes=data.get("allow_unsupported_nodes", False),
            quant=data.get("quant", True),
            optimize=data.get("optimize", True),
            analyze=data.get("analyze", True),
            max_optim_iterations=data.get("max_optim_iterations"),
            shape_config=data.get("shape_config"),
            export_overrides=data.get("export_overrides"),
            dataset=dataset,
            output_path=(Path(data["output_path"]) if data.get("output_path") else None),
            mode=data.get("mode", "onnx"),
            skip_build=data.get("skip_build", True),
            use_cache=data.get("use_cache", True),
            rebuild=data.get("rebuild", False),
            runtime=data.get("runtime", "winml-ort"),
            backend=data.get("backend"),
            trust_remote_code=data.get("trust_remote_code", False),
        )
