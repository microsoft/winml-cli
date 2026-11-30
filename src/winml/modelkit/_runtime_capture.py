# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""One exact feed through a Windows ML Runtime CGC pipeline."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from typing import TYPE_CHECKING, Any

import click
import numpy as np

from ._tensor_inputs import validate_input_names
from .export.cgc.artifacts import cgc_metadata_path
from .export.cgc.ir import is_output_ir
from .session import WinMLRuntimeSession
from .sysinfo import open_gpu_adapter


if TYPE_CHECKING:
    from pathlib import Path


def _output_ir_metadata(model: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Ordinal CGC bindings need the graph's logical names for a reusable capture."""
    path = cgc_metadata_path(model)
    if not path.is_file():
        raise click.UsageError(f"Named Output IR capture requires its I/O metadata: {path}.")
    raw = path.read_bytes()
    metadata = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(metadata, dict):
        raise click.UsageError(f"Invalid Output IR I/O metadata in {path}.")
    with model.open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata_sha = hashlib.sha256(raw).hexdigest()
    receipt = model.with_name(model.stem + "_compile.json")
    if receipt.is_file():
        # winml compile preserves its input sidecar fields, including any input-IR hash.
        # Its artifact roster binds the final pair of files byte for byte.
        compiled = json.loads(receipt.read_text(encoding="utf-8-sig"))
        artifacts = compiled.get("artifacts", [])
        for file, digest in ((model, model_sha), (path, metadata_sha)):
            records = [r for r in artifacts if r.get("filename") == file.name]
            if (
                len(records) != 1
                or records[0].get("sha256") != digest
                or records[0].get("size_bytes") != file.stat().st_size
            ):
                raise click.UsageError(f"Compile receipt does not bind {file.name}.")
    elif "model_sha256" not in metadata:
        raise click.UsageError(
            "Output IR names require a matching compile receipt or model_sha256."
        )
    elif model_sha != metadata["model_sha256"]:
        raise click.UsageError("The I/O metadata identifies a different Output IR.")
    names = {}
    for key in ("inputs", "outputs"):
        entries = metadata.get(key)
        if not isinstance(entries, list) or not entries:
            raise click.UsageError(f"Missing {key} in Output IR metadata {path}.")
        ordered = []
        for index, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or type(entry.get("index")) is not int
                or entry["index"] != index
            ):
                raise click.UsageError(
                    f"Invalid {key} ordinal {index} in Output IR metadata {path}."
                )
            name = entry.get("name")
            if not isinstance(name, str) or not name or name in ordered:
                raise click.UsageError(
                    f"Missing or duplicate {key} name in Output IR metadata {path}."
                )
            ordered.append(name)
        names[key] = ordered
    return names, {"path": str(path), "sha256": metadata_sha, "model_sha256": model_sha}


def capture_runtime(
    model: Path,
    inputs: dict[str, np.ndarray],
    *,
    device_luid: str | None,
    lowering_target: str | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Capture source ONNX or precompiled Output IR on one identified CGC GPU."""
    suffix = model.suffix.lower()
    precompiled = suffix in {".mlir", ".mlirbc"}
    if suffix != ".onnx" and not precompiled:
        raise click.UsageError("Runtime capture requires a local ONNX or precompiled Output IR.")
    if lowering_target not in (None, "auto", "dml"):
        raise click.UsageError("Unsupported CGC lowering target; choose auto or dml.")
    evidence: dict[str, Any] = {"runtime": "winml-runtime", "backend": "cgc", "device": "gpu"}
    metadata = None
    if precompiled:
        if lowering_target is not None:
            raise click.UsageError(
                "Output IR already contains its lowering; omit --cgc-lowering-target."
            )
        if not is_output_ir(model):
            raise click.UsageError("Runtime capture requires compiled Output IR for an MLIR input.")
        metadata, evidence["io_metadata"] = _output_ir_metadata(model)
        evidence["model_format"] = "cg-output-ir"
    else:
        evidence.update(model_format="onnx", cgc_lowering_target=lowering_target or "auto")

    # Resolve the actual DXCore adapter (including when the user omitted the LUID),
    # then use that exact adapter for native compilation and pipeline execution.
    with open_gpu_adapter(device_luid) as adapter:
        high, low = adapter.luid.split("_")
        luid = (int(high, 16) << 32) | int(low, 16)
        with closing(
            WinMLRuntimeSession(
                model, backend="cgc", device_luid=luid, force_dml=lowering_target == "dml"
            )
        ) as session:
            if not precompiled:
                session.set_input_shapes(
                    {name: array.shape for name, array in inputs.items()},
                    use_initializer_defaults=True,
                )
            io = session.io_config
            if metadata is not None and (
                metadata["inputs"] != io["input_names"] or metadata["outputs"] != io["output_names"]
            ):
                raise click.ClickException(
                    "Runtime binding names differ from the Output IR metadata."
                )
            validate_input_names(inputs, io["input_names"])
            for name, shape, dtype in zip(
                io["input_names"], io["input_shapes"], io["input_types"], strict=True
            ):
                value = inputs[name]
                if value.dtype != np.dtype(dtype):
                    raise click.UsageError(
                        f"Input {name!r} has dtype {value.dtype}; Runtime expects {dtype}."
                    )
                if value.ndim != len(shape) or any(
                    required is not None and required != size
                    for required, size in zip(shape, value.shape, strict=False)
                ):
                    raise click.UsageError(
                        f"Input {name!r} has shape {value.shape}; Runtime expects {shape}."
                    )
            outputs = session.run(inputs)
            evidence.update(device_luid=adapter.luid, adapter_name=adapter.name)
            return outputs, evidence
