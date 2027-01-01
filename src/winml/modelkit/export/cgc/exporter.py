# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""ONNX-to-CGC export orchestration."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import time
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from google.protobuf.message import Message
from onnx.external_data_helper import uses_external_data
from rich.console import Console

from .artifacts import cgc_metadata_path
from .foundry import FoundryToolboxUnavailableError, create_foundry_compiler


if TYPE_CHECKING:
    from collections.abc import Iterator

    from _foundry import CompilerError
    from torch import nn

    from ..config import WinMLExportConfig


@dataclass(frozen=True)
class CGCOptions:
    """Configuration shared by CGC export steps."""

    external_weights: bool = False
    topo_sort_nodes: bool = False
    update_opset: bool = True
    freeze_dims: str = ""


@dataclass(frozen=True)
class CGCExportResult:
    """Metadata produced by a CGC export."""

    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    export_stats: dict[str, Any] | None = None


def _external_data_locations(message: Message) -> Iterator[str]:
    """Include nested and sparse tensors, which ONNX's tensor iterator can omit."""
    if isinstance(message, onnx.TensorProto):
        if not uses_external_data(message):
            return
        for entry in message.external_data:
            if entry.key == "location":
                yield entry.value
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in (value,) if isinstance(value, Message) else value:
                yield from _external_data_locations(child)


def _supports_compile_torch() -> bool:
    try:
        fx = import_module("_foundry.fx")
    except ModuleNotFoundError as e:
        if e.name not in {"_foundry", "_foundry.fx"}:
            raise
        return False

    compile_torch = getattr(fx, "compile_torch", None)
    required = {"example_kwargs", "serialization_format", "weights_path", "options"}
    return callable(compile_torch) and required.issubset(
        inspect.signature(compile_torch).parameters
    )


class CGCExporter:
    """Generate standalone CGC Input IR."""

    options_type = CGCOptions

    def __init__(self, options: CGCOptions) -> None:
        """Initialize the exporter with typed CGC options."""
        self.options = options
        self._freeze_dims = _parse_freeze_dims(options.freeze_dims)
        self.console = Console(width=100, highlight=False)

    def export_pytorch(
        self,
        *,
        model: nn.Module,
        output_path: str | Path,
        export_config: WinMLExportConfig,
        model_id: str,
        task: str | None,
        verbose: bool,
        enable_reporting: bool,
        **onnx_kwargs: Any,
    ) -> CGCExportResult:
        """Export PyTorch to CGC without exposing the intermediate representation."""
        if _supports_compile_torch():
            direct = self._try_export_pytorch_direct(
                model=model,
                output_path=output_path,
                export_config=export_config,
                task=task,
                enable_reporting=enable_reporting,
            )
            if direct is not None:
                return direct

        from .. import export_pytorch as export_onnx

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".winml-cgc-source-",
            dir=output_path.parent,
        ) as temporary:
            intermediate_path = Path(temporary) / "model.onnx"
            export_stats = export_onnx(
                model=model,
                output_path=intermediate_path,
                export_config=export_config,
                model_id=model_id,
                task=task,
                verbose=verbose,
                enable_reporting=enable_reporting,
                **onnx_kwargs,
            )
            result = self.export_onnx(
                model=intermediate_path,
                output_path=output_path,
            )
            if enable_reporting:
                self._publish_onnx_reports(intermediate_path, output_path)
        return replace(result, export_stats=export_stats)

    def _try_export_pytorch_direct(
        self,
        *,
        model: nn.Module,
        output_path: str | Path,
        export_config: WinMLExportConfig,
        task: str | None,
        enable_reporting: bool,
    ) -> CGCExportResult | None:
        """Return None when the model needs constant arguments supplied by HTP."""
        from contextlib import ExitStack

        import _foundry
        import torch
        from torch.utils._pytree import tree_leaves

        from .foundry import find_foundry_toolbox

        if export_config.dynamic_axes and export_config.input_tensors:
            sizes = {"batch_size": 1, **_parse_freeze_dims(self.options.freeze_dims)}
            specs = []
            for spec in export_config.input_tensors:
                shape = list(spec.shape or ())
                for axis, name in export_config.dynamic_axes.get(spec.name or "", {}).items():
                    if axis >= len(shape):
                        raise ValueError(f"Invalid axis {axis} for input {spec.name!r}.")
                    if name not in sizes:
                        raise ValueError(
                            f"Unresolved dimension {name!r} for input {spec.name!r}. "
                            f"Provide --cgc-options freeze-dims={name}=<size>."
                        )
                    shape[axis] = sizes[name]
                specs.append(spec if spec.shape is None else replace(spec, shape=tuple(shape)))
            export_config = replace(export_config, input_tensors=specs, dynamic_axes=None)

        inputs = export_config.generate_dummy_inputs()
        model.eval()
        with torch.no_grad():
            try:
                outputs = model(**inputs)
            except (TypeError, ValueError):
                # Constructing an Optimum patcher can change model configuration.
                # Only consult it when the unpatched forward fails.
                from ..htp import HTPExporter

                patcher = HTPExporter._get_optimum_patcher(model, task)
                if getattr(patcher, "model_kwargs", {}).keys() - inputs.keys():
                    return None
                raise
        count = sum(isinstance(value, torch.Tensor) for value in tree_leaves(outputs))
        names = export_config.get_output_names()
        if len(names) != count and isinstance(outputs, dict):
            names = [str(k) for k, v in outputs.items() if isinstance(v, torch.Tensor)]
        if len(names) != count:
            names = [f"output_{index}" for index in range(count)]
        result = CGCExportResult(input_names=tuple(inputs), output_names=tuple(names))
        del outputs

        if enable_reporting:
            self.console.print(
                "[yellow]Warning:[/yellow] Direct PyTorch to CGIR export does not support "
                "HTP reports. Continuing without a report."
            )

        _foundry.load_library(find_foundry_toolbox())
        compile_torch = import_module("_foundry.fx").compile_torch

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{output_path.name}.", dir=output_path.parent
        ) as temporary:
            staging_dir = Path(temporary)
            staged_output = staging_dir / output_path.name
            artifacts = self.output_artifacts(staged_output)
            # IX reads staged Safetensors back as embedded resources unless lazy loading is on.
            weights_path = (
                artifacts[1]
                if self.options.external_weights
                else staging_dir / f"{output_path.name}.safetensors"
            )
            serialized: bytes = compile_torch(
                model,
                example_kwargs=inputs,
                options=_foundry.CompileOptions(
                    target=_foundry.Target.DXCGC,
                    enable_lazy_external_data=self.options.external_weights,
                ),
                weights_path=weights_path,
                serialization_format=_foundry.SerializationFormat.TEXT,
            )
            try:
                ir = serialized.decode("utf-8")
            except UnicodeDecodeError as e:
                raise RuntimeError("FoundryToolbox returned non-UTF-8 CGC textual MLIR") from e
            if not ir.strip():
                raise RuntimeError("FoundryToolbox returned empty CGC textual MLIR")
            if "cgc." not in ir.lower() and "#cgc" not in ir.lower():
                raise RuntimeError("FoundryToolbox output does not contain the CGC dialect")
            staged_output.write_text(ir, encoding="utf-8", newline="\n")
            self._write_io_metadata(result, staged_output)

            with ExitStack() as rollback:
                for staged in (*artifacts[1:], staged_output):
                    destination = output_path.parent / staged.name
                    if destination.exists() and not destination.is_file():
                        raise ValueError(f"Output artifact exists but is not a file: {destination}")
                    if destination.exists() or destination.is_symlink():
                        backup = staging_dir / f"{staged.name}.bak"
                        destination.replace(backup)
                        rollback.callback(backup.replace, destination)
                    staged.replace(destination)
                    rollback.callback(destination.unlink, missing_ok=True)
                rollback.pop_all()
        return result

    def export_onnx(
        self,
        model: str | Path,
        output_path: str | Path,
    ) -> CGCExportResult:
        """Export an ONNX model to standalone CGC MLIR."""
        source_path = Path(model)
        if not source_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {source_path}")

        output_path = Path(output_path)

        self.console.print("\n" + "=" * 80)
        self.console.print("[bold cyan]ONNX to CGC export process[/bold cyan]")
        self.console.print("=" * 80)
        self.console.print(f"[bold blue]Input:[/bold blue] {source_path}")
        self.console.print(f"[bold blue]Output:[/bold blue] {output_path}")
        self.console.print("[bold blue]Format:[/bold blue] CGC MLIR")
        export_start = time.monotonic()

        model_proto = onnx.load(str(source_path), load_external_data=False)
        locations = set(_external_data_locations(model_proto))
        resolved_source = source_path.resolve()
        # ONNX collapses .. lexically for weights, while POSIX follows symlinks first.
        lexical_parent = Path(os.path.abspath(source_path)).parent  # noqa: PTH100
        data_dirs = {source_path.parent.resolve(), resolved_source.parent, lexical_parent}
        inputs = {resolved_source}
        # Keep both spellings when a location crosses a symlink before '..'.
        candidates = locations | {os.path.normpath(name) for name in locations}
        inputs.update((base / name).resolve() for base in data_dirs for name in candidates)
        for artifact in self.output_artifacts(output_path):
            if artifact.resolve() in inputs or (
                artifact.exists()
                and any(artifact.samefile(path) for path in inputs if path.exists())
            ):
                raise ValueError(f"CGC output overlaps an ONNX input file: {artifact}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        initializer_names = {initializer.name for initializer in model_proto.graph.initializer}
        initializer_names.update(
            initializer.values.name for initializer in model_proto.graph.sparse_initializer
        )
        self._freeze_dims = _parse_freeze_dims(self.options.freeze_dims)
        self._freeze_batch_size(model_proto, initializer_names)
        self._validate_input_dimensions(model_proto, initializer_names)
        result = CGCExportResult(
            input_names=tuple(
                value.name
                for value in model_proto.graph.input
                if value.name not in initializer_names
            ),
            output_names=tuple(value.name for value in model_proto.graph.output),
        )

        self._export_mlir(
            source_path,
            output_path,
            result,
        )

        self.console.print("\n[bold green]Done: CGC export complete[/bold green]")
        self.console.print(f"[dim]Total time: {time.monotonic() - export_start:.2f}s[/dim]")
        return result

    def _freeze_batch_size(
        self,
        model: onnx.ModelProto,
        initializer_names: set[str],
    ) -> None:
        """Supplement explicit dimension overrides with a detected batch_size default."""
        if "batch_size" not in self._freeze_dims and any(
            dimension.dim_param == "batch_size"
            for value in model.graph.input
            if value.name not in initializer_names and value.type.HasField("tensor_type")
            for dimension in value.type.tensor_type.shape.dim
        ):
            self._freeze_dims["batch_size"] = 1
            self.console.print(
                "[yellow]Warning:[/yellow] Automatically freezing input dimension "
                "'batch_size' to 1. The CGIR artifact will use batch size 1. "
                'Override it with --cgc-options "freeze-dims=batch_size=<N>" '
                "and include any other required dimensions."
            )

    def _validate_input_dimensions(
        self,
        model: onnx.ModelProto,
        initializer_names: set[str],
    ) -> None:
        """Report input symbols missing from the dimension overrides."""
        missing: list[str] = []
        missing_dims: dict[str, str] = {}
        for value in model.graph.input:
            if value.name in initializer_names or not value.type.HasField("tensor_type"):
                continue
            for axis, dimension in enumerate(value.type.tensor_type.shape.dim):
                name = dimension.dim_param
                if name and name not in self._freeze_dims:
                    missing.append(f"  {name!r} - input {value.name!r}, axis {axis}.")
                    missing_dims[name] = f"<{name}>"
        if not missing:
            return

        overrides = {**self._freeze_dims, **missing_dims}
        assignments = ",".join(f"{name}={size}" for name, size in overrides.items())
        raise ValueError(
            "\n".join(
                [
                    "Unresolved dynamic input dimensions for CGIR conversion.",
                    *missing,
                    "Provide all named dimensions with positive deployment sizes:",
                    f'  --cgc-options "freeze-dims={assignments}"',
                    "Use the same --cgc-options with winml export, winml config, or winml build.",
                    "Freezing specializes the model; it does not resize input data.",
                ]
            )
        )

    def export(
        self,
        model: str | Path,
        output_path: str | Path,
    ) -> None:
        """Export ONNX to CGC; retained as a compatibility alias."""
        self.export_onnx(model=model, output_path=output_path)

    def output_artifacts(self, output_path: str | Path) -> tuple[Path, ...]:
        """Return primary and potential sidecar artifacts for output guarding."""
        output_path = Path(output_path)
        artifacts = [output_path]
        if self.options.external_weights:
            artifacts.append(output_path.with_name(f"{output_path.name}.data"))
        artifacts.append(cgc_metadata_path(output_path))
        return tuple(artifacts)

    def _write_io_metadata(
        self,
        result: CGCExportResult,
        output_path: Path,
    ) -> None:
        """Persist source ONNX names for ordinal-only Runtime artifacts."""
        cgc_metadata_path(output_path).write_text(
            json.dumps(
                {
                    "format": "cgc-input-ir",
                    "inputs": [
                        {"name": name, "index": index}
                        for index, name in enumerate(result.input_names)
                    ],
                    "outputs": [
                        {"name": name, "index": index}
                        for index, name in enumerate(result.output_names)
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _publish_onnx_reports(
        intermediate_path: Path,
        output_path: Path,
    ) -> None:
        """Move requested HTP reports out of the temporary ONNX directory."""
        intermediate_base = intermediate_path.with_suffix("")
        output_base = output_path.with_suffix("")
        for suffix in ("_htp_metadata.json", "_htp_export_report.md"):
            source = intermediate_base.with_name(f"{intermediate_base.name}{suffix}")
            destination = output_base.with_name(f"{output_base.name}{suffix}")
            source.replace(destination)

    def _export_mlir(
        self,
        source_path: Path,
        output_path: Path,
        result: CGCExportResult,
    ) -> None:
        """Generate standalone CGC MLIR with optional Foundry weight data."""
        final_weights = (
            output_path.with_name(f"{output_path.name}.data")
            if self.options.external_weights
            else None
        )
        final_metadata = cgc_metadata_path(output_path)
        with tempfile.TemporaryDirectory(
            prefix=f".{output_path.name}.",
            dir=output_path.parent,
        ) as temporary:
            staging_dir = Path(temporary)
            staged_output = staging_dir / output_path.name
            staged_weights = staging_dir / final_weights.name if final_weights is not None else None
            staged_metadata = cgc_metadata_path(staged_output)

            ir = self._convert_to_cgir(
                source_path,
                output_data_file=staged_weights,
            )
            staged_output.write_text(ir, encoding="utf-8", newline="\n")
            self._write_io_metadata(result, staged_output)

            artifacts = [(staged_metadata, final_metadata), (staged_output, output_path)]
            if staged_weights is not None and final_weights is not None:
                artifacts.insert(0, (staged_weights, final_weights))
            for _, destination in artifacts:
                if destination.exists() and not destination.is_file():
                    raise ValueError(f"Output artifact exists but is not a file: {destination}")

            backup_dir = staging_dir / "backup"
            backup_dir.mkdir()
            backups: list[tuple[Path, Path]] = []
            published: list[Path] = []
            try:
                for index, (_, destination) in enumerate(artifacts):
                    if destination.exists() or destination.is_symlink():
                        backup = backup_dir / str(index)
                        destination.replace(backup)
                        backups.append((backup, destination))
                for staged, destination in artifacts:
                    if staged.exists():
                        staged.replace(destination)
                        published.append(destination)
            except BaseException:
                for destination in reversed(published):
                    destination.unlink(missing_ok=True)
                for backup, destination in reversed(backups):
                    backup.replace(destination)
                raise

    def _convert_to_cgir(
        self,
        source_path: Path,
        *,
        output_data_file: Path | None = None,
    ) -> str:
        """Compile ONNX to textual CGC Input IR with FoundryToolbox."""
        try:
            import _foundry
        except ModuleNotFoundError as e:
            if e.name != "_foundry":
                raise
            raise FoundryToolboxUnavailableError(
                "CGC export requires the FoundryToolbox Python bindings. "
                "Install the Windows ML preview wheels that provide "
                "_foundry and FoundryToolbox.dll."
            ) from e

        try:
            options = _foundry.CompileOptions(
                source_format=_foundry.SourceFormat.ONNX_PROTOBUF,
                target=_foundry.Target.DXCGC,
                update_opset=self.options.update_opset,
                topo_sort_nodes=self.options.topo_sort_nodes,
                include_initializers=not self.options.external_weights,
                enable_lazy_external_data=self.options.external_weights,
                output_data_file=output_data_file,
                passes=(
                    [_foundry.OverrideDynamicDimsByDimName(self._freeze_dims)]
                    if self._freeze_dims
                    else []
                ),
            )
            with create_foundry_compiler() as compiler:
                module = compiler.compile_file(source_path, options)
                serialized: bytes = module.serialize(_foundry.SerializationFormat.TEXT)
        except _foundry.CompilerError as e:
            raise RuntimeError(self._format_foundry_error(e)) from e

        try:
            ir = serialized.decode("utf-8")
        except UnicodeDecodeError as e:
            raise RuntimeError("FoundryToolbox returned non-UTF-8 CGC textual MLIR") from e
        if not ir.strip():
            raise RuntimeError("FoundryToolbox returned empty CGC textual MLIR")
        if "cgc." not in ir.lower() and "#cgc" not in ir.lower():
            raise RuntimeError("FoundryToolbox output does not contain the CGC dialect")
        return ir

    def _format_foundry_error(self, error: CompilerError) -> str:
        """Format native Foundry diagnostics for an export user."""
        from _foundry import (
            MissingExternalDataFileError,
            Result,
            ShapeInferenceError,
            UnsupportedOperationError,
        )

        result_name = error.result.name if isinstance(error.result, Result) else str(error.result)
        details = [f"Foundry failed to convert ONNX to CGC IR [{result_name}]."]
        if isinstance(error, UnsupportedOperationError) and error.op_name:
            details.append(f"ONNX operator '{error.op_name}' is not supported.")
        elif isinstance(error, MissingExternalDataFileError) and error.file_path:
            details.append(f"ONNX external weights file was not found: '{error.file_path}'.")
        if error.message:
            details.append(error.message)
        if isinstance(error, ShapeInferenceError) and not self._freeze_dims:
            details.append(
                "If symbolic dimensions caused this failure, retry with "
                "--cgc-options freeze-dims=batch=1,seq=128 "
                "using the model's dimension names."
            )
        return " ".join(details)


def export_cgc(
    model: str | Path,
    output_path: str | Path,
    options: CGCOptions,
) -> None:
    """Export an ONNX model using :class:`CGCExporter`."""
    CGCExporter(options).export_onnx(
        model=model,
        output_path=output_path,
    )


def _parse_freeze_dims(value: str) -> dict[str, int]:
    """Parse comma-separated symbolic dimension overrides."""
    if not value.strip():
        return {}
    overrides: dict[str, int] = {}
    for assignment in value.split(","):
        name, separator, raw_size = assignment.partition("=")
        name = name.strip()
        raw_size = raw_size.strip()
        if not separator or not name or not raw_size:
            raise ValueError(
                f"freeze-dims expects comma-separated NAME=SIZE values, got {assignment!r}."
            )
        try:
            size = int(raw_size)
        except ValueError as e:
            raise ValueError(
                f"freeze-dims value for {name!r} must be an integer, got {raw_size!r}."
            ) from e
        if size <= 0:
            raise ValueError(f"freeze-dims value for {name!r} must be greater than zero.")
        if name in overrides:
            raise ValueError(f"freeze-dims contains duplicate dimension {name!r}.")
        overrides[name] = size
    return overrides


__all__ = ["CGCExportResult", "CGCExporter", "CGCOptions", "export_cgc"]
