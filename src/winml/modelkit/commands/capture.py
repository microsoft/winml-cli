# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Capture the raw outputs of one local ONNX inference."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile, ZipInfo

import click

from ..utils import cli as cli_utils


if TYPE_CHECKING:
    import numpy as np


def _save_outputs(
    output: Path, names: list[str], values: list[np.ndarray], overwrite: bool
) -> None:
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "outputs.npz"
        with ZipFile(staged, "x") as archive:
            for name, value in zip(names, values, strict=True):
                if not isinstance(value, np.ndarray) or value.dtype.hasobject:
                    raise ValueError(
                        f"Output {name!r} is not a tensor that NPZ can store without pickle"
                    )
                # NpzFile exposes both the stem and the full member name as keys.
                filename = name + ".npy"
                entry = ZipInfo(filename)
                if entry.filename != filename or filename in names:
                    raise ValueError(f"Output name {name!r} cannot round-trip in a named NPZ.")
                # Write members directly so even np.savez argument names (e.g. file) work.
                with archive.open(entry, "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, value, allow_pickle=False)
        if overwrite:
            staged.replace(output)
        elif os.name == "nt":
            staged.rename(output)  # On Windows rename fails if the destination now exists.
        else:
            output.hardlink_to(staged)  # Atomic no-clobber publication on POSIX.


@click.command()
@click.option(
    "-m",
    "--model",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Local ONNX model, with any external weights alongside it.",
)
@click.option(
    "--input-data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Named NPZ tensors for one inference, with the original shapes and dtypes.",
)
@click.option(
    "--ep",
    type=click.Choice(["cpu", "CPUExecutionProvider"], case_sensitive=False),
    default="cpu",
    show_default=True,
    help="Use the ONNX Runtime CPU execution provider.",
)
@cli_utils.output_option("Output NPZ containing all graph outputs.", required=True)
@cli_utils.overwrite_option()
def capture(model: Path, input_data: Path, ep: str, output: Path, overwrite: bool) -> None:
    """Capture all named ONNX outputs in one CPU inference."""
    import onnxruntime as ort

    from .._tensor_inputs import load_named_inputs

    if output.suffix.lower() != ".npz":
        raise click.UsageError("--output must be a .npz file.")
    if output.resolve() in (input_data.resolve(), model.resolve()):
        raise click.UsageError("Choose an output path separate from the model and inputs.")
    cli_utils.guard_output(output, overwrite)
    provider = "CPUExecutionProvider" if ep.lower() == "cpu" else ep
    try:
        if overwrite and output.is_file():
            from ..onnx import get_external_data_files

            weights = get_external_data_files(model)
            if any((model.parent / name).resolve() == output.resolve() for name in weights):
                raise click.UsageError("The output path is an external weight of the input model.")
        # Pass the path (not serialized graph bytes) so ORT resolves external weights.
        session = ort.InferenceSession(str(model), providers=[provider])
        session.disable_fallback()
        providers = session.get_providers()
        if providers != [provider]:
            raise click.ClickException(f"Requested {provider}, but ONNX Runtime bound {providers}.")
        inputs = load_named_inputs(input_data, [node.name for node in session.get_inputs()])
        for name, value in inputs.items():
            if not value.dtype.isnative:
                raise click.UsageError(
                    f"Input {name!r} must use native byte order, got {value.dtype}."
                )
        names = [node.name for node in session.get_outputs()]
        # ORT validates shapes and element types; pass the arrays without casting or slicing.
        values = session.run(names, inputs)
        _save_outputs(output, names, values, overwrite)
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(json.dumps({"providers": providers, "output_names": names, "output": str(output)}))
