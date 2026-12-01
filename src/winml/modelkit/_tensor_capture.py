# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Untimed evaluation of a whole input on a candidate and an optional ONNX reference."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any
from zipfile import ZipFile, ZipInfo

import click
import numpy as np
from filelock import FileLock

from ._tensor_inputs import load_named_inputs
from .eval.metrics.tensor_similarity import TensorSimilarityMetric, per_output_statistics
from .utils.cli import guard_output


def _cosine(dot: float, left_sq: float, right_sq: float) -> dict[str, Any]:
    if left_sq == 0 or right_sq == 0:
        zero = "both" if left_sq == right_sq else "reference" if left_sq == 0 else "candidate"
        return {"cosine_similarity": None, "zero_norm": zero}
    score = dot / math.sqrt(left_sq) / math.sqrt(right_sq)
    return {"cosine_similarity": max(-1.0, min(1.0, score))}


def _compare(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict[str, Any]:
    if not reference or reference.keys() != candidate.keys():
        raise ValueError(
            f"Output names differ: reference={list(reference)}, candidate={list(candidate)}"
        )
    per_output = {}
    terms = []
    for name in sorted(reference):
        a, b = reference[name], candidate[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(
                f"Shape or dtype differs for {name!r}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
            )
        if (
            not a.size
            or a.dtype.kind not in "biuf"
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError(f"Cosine requires nonempty, finite, real tensors for output {name!r}")
        # Scale independently before taking dot products to avoid overflow for large floats.
        left = a.astype(np.float64).ravel()
        right = b.astype(np.float64).ravel()
        sa, sb = float(np.max(np.abs(left))), float(np.max(np.abs(right)))
        left /= sa or 1.0
        right /= sb or 1.0
        dot, aa, bb = float(left @ right), float(left @ left), float(right @ right)
        per_output[name] = _cosine(dot, aa, bb)
        terms.append((sa, sb, dot, aa, bb))

    # Reweight the per-output sums to compute cosine of the concatenated tensors
    # without allocating a second copy of every graph output.
    max_a = max(t[0] for t in terms) or 1.0
    max_b = max(t[1] for t in terms) or 1.0
    whole = _cosine(
        math.fsum((sa / max_a) * (sb / max_b) * dot for sa, sb, dot, _, _ in terms),
        math.fsum((sa / max_a) ** 2 * aa for sa, _, _, aa, _ in terms),
        math.fsum((sb / max_b) ** 2 * bb for _, sb, _, _, bb in terms),
    )
    return {"outputs": per_output, "whole_model": whole}


def _write_npz(path: Path, outputs: dict[str, np.ndarray]) -> None:
    with ZipFile(path, "x") as archive:
        for name, value in outputs.items():
            if not isinstance(value, np.ndarray) or value.dtype.hasobject:
                raise ValueError(
                    f"Output {name!r} is not a tensor that NPZ can store without pickle"
                )
            # NpzFile exposes both the stem and the full member name as keys.
            filename = name + ".npy"
            entry = ZipInfo(filename)
            if entry.filename != filename or filename in outputs:
                raise ValueError(f"Output name {name!r} cannot round-trip in a named NPZ.")
            # Explicit members also support np.savez argument names such as 'file'.
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, value, allow_pickle=False)


def _feed_statistics(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    scores: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float | None]]:
    """Measure each already validated tensor pair as one observation of sampled compare."""
    metrics = {}
    # Exact matches have infinite dB; large finite tensors may overflow intermediate
    # float64 sums. Preserve all representable statistics in the strict JSON report.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for name in reference:
            metric = TensorSimilarityMetric()
            # Reuse the scaled cosine. Sampled compare scores two zero vectors as 1
            # and just one zero vector as 0; the strict result identifies which side.
            cosine = scores[name]["cosine_similarity"]
            if cosine is None:
                cosine = float(scores[name]["zero_norm"] == "both")
            metric.update(candidate[name], reference[name], cosine_similarity=cosine)
            metrics[name] = metric
        return {
            stat: {name: value if math.isfinite(value) else None for name, value in values.items()}
            for stat, values in per_output_statistics(metrics).items()
        }


def _install(staged: Path, destination: Path, overwrite: bool) -> None:
    if overwrite:
        staged.replace(destination)
    elif os.name == "nt":
        staged.rename(destination)  # On Windows rename fails if the destination now exists.
    else:
        destination.hardlink_to(staged)


def _publish(
    outputs: dict[str, np.ndarray],
    receipt: dict[str, Any],
    archive: Path | None,
    report: Path | None,
    overwrite: bool,
) -> None:
    staged: dict[Path, Path] = {}
    with ExitStack() as stack:
        for path in (archive, report):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = stack.enter_context(TemporaryDirectory(dir=path.parent))
                staged[path] = Path(temp) / "result"
        if archive is not None:
            _write_npz(staged[archive], outputs)
            with staged[archive].open("rb") as stream:
                receipt["output_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if report is not None:
            staged[report].write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

        # Serialize publication even when two comparisons share only the JSON destination.
        for path in sorted(p.resolve() for p in staged):
            key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
            stack.enter_context(FileLock(Path(gettempdir()) / f"winml-capture-{key}.lock"))
            guard_output(path, overwrite)
        if archive is None or report is None:
            for path, staged_path in staged.items():
                _install(staged_path, path, overwrite)
            return

        previous = staged[archive].with_name("previous.npz")
        if overwrite and archive.is_file():
            try:
                previous.hardlink_to(archive)
            except OSError:
                shutil.copyfile(archive, previous)
        _install(staged[archive], archive, overwrite)
        try:
            _install(staged[report], report, overwrite)  # Commit the hash-bound receipt last.
        except BaseException:
            if previous.exists():
                previous.replace(archive)
            else:
                archive.unlink()
            raise


def capture_outputs(
    model: Path,
    input_data: Path,
    output_data: Path | None = None,
    *,
    runtime: str,
    device: str,
    ep: str | None,
    device_luid: str | None = None,
    backend: str | None = None,
    lowering_target: str | None = None,
    allow_cpu_fallback: bool | None = None,
    overwrite: bool = False,
    reference: Path | None = None,
    reference_device: str = "cpu",
    reference_device_luid: str | None = None,
    reference_ep: str | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Capture one complete input feed on each requested backend, then publish the outputs."""
    from ._ort_capture import capture_ort

    if output_data is None and reference is None:
        raise click.UsageError("--input-mode whole requires --reference or --output-data.")
    if reference is None and (
        reference_device != "cpu" or reference_ep is not None or reference_device_luid is not None
    ):
        raise click.UsageError("Reference device options require --reference.")
    if output_data is not None and output_data.suffix.lower() != ".npz":
        raise click.UsageError("--output-data must be a .npz file.")
    if reference is not None and (reference.suffix.lower() != ".onnx" or not reference.is_file()):
        raise click.UsageError("--reference must be a local ONNX model.")
    paths = [path for path in (output_data, report_path) if path is not None]
    if (
        output_data is not None
        and report_path is not None
        and (
            output_data.resolve().is_relative_to(report_path.resolve())
            or report_path.resolve().is_relative_to(output_data.resolve())
        )
    ):
        raise click.UsageError("The NPZ and JSON outputs must be separate file paths.")
    models = [model] if reference is None else [model, reference]
    protected = {p.resolve() for p in [input_data, *models]}
    if model.suffix.lower() in (".mlir", ".mlirbc"):
        from .export.cgc.artifacts import cgc_metadata_path

        protected.add(cgc_metadata_path(model).resolve())
        compile_receipt = model.with_name(model.stem + "_compile.json")
        protected.add(compile_receipt.resolve())
        if overwrite and any(p.is_file() for p in paths) and compile_receipt.is_file():
            info = json.loads(compile_receipt.read_text(encoding="utf-8-sig"))
            protected.update(
                (model.parent / item["filename"]).resolve() for item in info.get("artifacts", [])
            )
    if overwrite and any(p.is_file() for p in paths):
        from .onnx import get_external_data_files

        for source in models:
            if source.suffix.lower() == ".onnx":
                protected.update(
                    (source.parent / name).resolve() for name in get_external_data_files(source)
                )
    for path in paths:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise click.UsageError(f"Output must be a regular file: {path}")
        if path.resolve() in protected:
            raise click.UsageError(
                f"Output path overlaps an input, external weight, metadata or other output: {path}"
            )
        protected.add(path.resolve())
        guard_output(path, overwrite)

    inputs = load_named_inputs(input_data)
    for name, value in inputs.items():
        if not value.dtype.isnative:
            raise click.UsageError(f"Input {name!r} must use native byte order, got {value.dtype}.")
    if runtime == "winml-ort":
        if backend is not None or model.suffix.lower() != ".onnx":
            raise click.UsageError(
                "ORT capture requires an ONNX model and does not take --backend."
            )
        outputs, identity = capture_ort(
            model,
            inputs,
            device=device,
            ep=ep,
            device_luid=device_luid,
            lowering_target=lowering_target,
            allow_cpu_fallback=allow_cpu_fallback,
        )
    elif runtime == "winml-runtime":
        if (
            device != "gpu"
            or ep is not None
            or backend not in (None, "cgc")
            or allow_cpu_fallback is not None
        ):
            raise click.UsageError(
                "Runtime capture requires GPU/CGC without ORT EP or CPU fallback options."
            )
        from ._runtime_capture import capture_runtime

        outputs, identity = capture_runtime(
            model, inputs, device_luid=device_luid, lowering_target=lowering_target
        )
    else:
        raise click.UsageError("Capture supports winml-ort and winml-runtime.")
    receipt = {
        **identity,
        "mode": "compare",
        "input_mode": "whole",
        "dataset": {"samples": 1},
        "metrics": {},
        "model": str(model),
        "input_data": str(input_data),
        "output_names": list(outputs),
    }
    if output_data is not None:
        receipt["output"] = str(output_data)
    if reference is not None:
        ref_outputs, ref_identity = capture_ort(
            reference,
            inputs,
            device=reference_device,
            ep=reference_ep,
            device_luid=reference_device_luid,
            lowering_target=None,
            allow_cpu_fallback=None,
        )
        comparison = _compare(ref_outputs, outputs)
        receipt["comparison"] = {
            "reference": {**ref_identity, "model": str(reference)},
            **comparison,
        }
        receipt["metrics"] = _feed_statistics(ref_outputs, outputs, comparison["outputs"])
    _publish(outputs, receipt, output_data, report_path, overwrite)
    return receipt
