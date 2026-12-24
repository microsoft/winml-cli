# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Load named NPZ tensors as-is or validate and cast them to model input dtypes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile, ZipFile

import click
import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)


def validate_input_names(inputs: Mapping[str, object], expected_names: Sequence[str]) -> None:
    missing = [name for name in expected_names if name not in inputs]
    unexpected = [name for name in inputs if name not in expected_names]
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if unexpected:
            parts.append(f"unexpected {unexpected}")
        raise click.UsageError(
            f"--input-data keys do not match the model inputs ({', '.join(parts)}). "
            f"Expected exactly: {list(expected_names)}."
        )


def load_named_inputs(
    path: Path, expected_names: Sequence[str] | None = None
) -> dict[str, np.ndarray]:
    """Load named NPY members, preserving each tensor's shape and element type."""
    if path.suffix.lower() == ".npy":
        raise click.UsageError(
            f"--input-data does not support .npy files ({path.name}). "
            "Use a named .npz archive with one array per model input."
        )
    if path.suffix.lower() != ".npz":
        raise click.UsageError(
            f"--input-data must be a .npz file, got '{path.suffix or path.name}'."
        )

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            # NpzFile also accepts NPY members without the optional .npy suffix.
            by_name = {item.filename.removesuffix(".npy"): item for item in members}
            if len(members) != len(by_name):
                raise click.UsageError("--input-data contains duplicate input names.")
            if expected_names is not None:
                validate_input_names(by_name, expected_names)
            inputs = {}
            for name in by_name if expected_names is None else expected_names:
                with archive.open(by_name[name]) as stream:
                    inputs[name] = np.lib.format.read_array(stream, allow_pickle=False)
            return inputs
    except (BadZipFile, OSError, EOFError, ValueError) as exc:
        raise click.UsageError(f"Could not read --input-data file {path}: {exc}") from exc


def load_input_data(
    path: Path,
    io_config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Load model inputs from a ``.npz`` file, validated against the model.

    Lets ``winml perf`` / ``winml eval`` run with real input tensors instead
    of randomly generated ones. Only ``.npz`` (a named-array archive) is
    supported today; a single-array ``.npy`` carries no input names to bind
    against and is rejected with guidance to repackage as ``.npz``.

    Validation:

    * the archive's keys must exactly match the model's input names -- any
      missing or unexpected key is an error (an unexpected key is usually a
      typo that would otherwise leave a required input silently unset);
    * an array whose dtype differs from the model's expected input dtype is
      cast to the expected dtype with a warning, matching the silent casting
      ``WinMLSession._prepare_inputs`` does on a normal run (e.g. numpy's
      default int64 literals binding to an int32 input).

    Shapes are taken from the arrays as-is; correctness beyond dtype (e.g. a
    static dimension the data violates) surfaces as a runtime error from the
    inference session.

    Args:
        path: Path to the ``.npz`` file.
        io_config: Model I/O configuration (``input_names``, ``input_types``).

    Returns:
        Dictionary of ``input_name -> numpy array``.

    Raises:
        click.UsageError: On a non-``.npz`` file or a key mismatch.
    """
    expected_names = list(io_config["input_names"])
    expected_types = list(io_config["input_types"])
    provided = load_named_inputs(Path(path), expected_names)

    # Cast dtype mismatches instead of failing, mirroring the session's
    # _prepare_inputs, so inputs that would run fine on a normal invocation
    # (e.g. int64 literals against an int32 input) don't hard-error here.
    for name, expected_dtype in zip(expected_names, expected_types, strict=True):
        want = np.dtype(expected_dtype)
        got = provided[name].dtype
        if got != want:
            logger.warning(
                "--input-data dtype for '%s' is %s; casting to the model's expected %s.",
                name,
                got,
                want,
            )
            provided[name] = provided[name].astype(want)

    return provided
