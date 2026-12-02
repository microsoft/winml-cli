# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Read an NPZ as one named ONNX feed, without casting or batching."""

from __future__ import annotations

from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import click
import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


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
