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
    from collections.abc import Sequence
    from pathlib import Path


def load_named_inputs(path: Path, expected_names: Sequence[str]) -> dict[str, np.ndarray]:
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
            if set(expected_names) != by_name.keys() or len(members) != len(by_name):
                raise click.UsageError(
                    "--input-data keys do not match the model inputs. "
                    f"Expected one array per input: {list(expected_names)}. Found: {list(by_name)}."
                )
            inputs = {}
            for name in expected_names:
                with archive.open(by_name[name]) as stream:
                    inputs[name] = np.lib.format.read_array(stream, allow_pickle=False)
            return inputs
    except (BadZipFile, OSError, EOFError, ValueError) as exc:
        raise click.UsageError(f"Could not read --input-data file {path}: {exc}") from exc
