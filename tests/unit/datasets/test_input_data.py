# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Unit tests for winml.modelkit.datasets.input_data.

Covers the shared ``.npz`` loader (also exercised via ``winml perf``) and the
multi-sample :class:`InputDataDataset` used by ``winml eval --mode compare``.
"""

from __future__ import annotations

import logging
from typing import ClassVar
from zipfile import ZipFile

import click
import numpy as np
import pytest
import torch

from winml.modelkit.datasets.input_data import (
    InputDataCalibrationReader,
    InputDataDataset,
    load_input_data,
)


class TestLoadInputData:
    _IO: ClassVar[dict] = {
        "input_names": ["pixel_values"],
        "input_shapes": [[None, 3, 8, 8]],
        "input_types": ["float32"],
    }

    def _write_npz(self, tmp_path, **arrays):
        path = tmp_path / "inputs.npz"
        np.savez(path, **arrays)
        return path

    def test_loads_matching_npz(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, pixel_values=np.zeros((2, 3, 8, 8), dtype=np.float32))
        inputs = load_input_data(path, self._IO)
        assert list(inputs) == ["pixel_values"]
        assert inputs["pixel_values"].shape == (2, 3, 8, 8)

    def test_key_mismatch_errors(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, wrong=np.zeros((1, 3, 8, 8), dtype=np.float32))
        with pytest.raises(click.UsageError, match="do not match"):
            load_input_data(path, self._IO)

    def test_reads_named_npy_member_without_suffix(self, tmp_path) -> None:
        path = tmp_path / "inputs.npz"
        expected = np.arange(4, dtype=np.float32)
        with ZipFile(path, "w") as archive, archive.open("pixel_values", "w") as member:
            np.lib.format.write_array(member, expected, allow_pickle=False)
        inputs = load_input_data(path, self._IO)
        np.testing.assert_array_equal(inputs["pixel_values"], expected, strict=True)

    def test_dtype_cast_with_warning(self, tmp_path, caplog) -> None:
        io = {"input_names": ["input_ids"], "input_shapes": [[None, 8]], "input_types": ["int32"]}
        path = self._write_npz(tmp_path, input_ids=np.zeros((1, 8), dtype=np.int64))
        with caplog.at_level(logging.WARNING, logger="winml.modelkit.datasets.input_data"):
            inputs = load_input_data(path, io)
        assert inputs["input_ids"].dtype == np.int32
        assert "casting" in caplog.text.lower()

    def test_npy_rejected(self, tmp_path) -> None:
        path = tmp_path / "inputs.npy"
        np.save(path, np.zeros((1, 3, 8, 8), dtype=np.float32))
        with pytest.raises(click.UsageError, match=r"does not support \.npy"):
            load_input_data(path, self._IO)


class TestInputDataDataset:
    _IO: ClassVar[dict] = {
        "input_names": ["x"],
        "input_shapes": [[None, 4]],
        "input_types": ["float32"],
    }

    _IO2: ClassVar[dict] = {
        "input_names": ["x", "y"],
        "input_shapes": [[None, 4], [None, 2]],
        "input_types": ["float32", "float32"],
    }

    def _write_npz(self, tmp_path, **arrays):
        path = tmp_path / "inputs.npz"
        np.savez(path, **arrays)
        return path

    def test_leading_axis_is_sample_axis(self, tmp_path) -> None:
        # (3, 4) -> 3 samples, each sliced to a batch of 1: (1, 4).
        path = self._write_npz(tmp_path, x=np.arange(12, dtype=np.float32).reshape(3, 4))
        ds = InputDataDataset(path, self._IO)

        assert len(ds) == 3
        for i in range(3):
            sample = ds[i]
            assert set(sample) == {"x"}
            assert isinstance(sample["x"], torch.Tensor)
            assert sample["x"].shape == (1, 4)
        # Rows are the original rows, in order.
        assert ds[0]["x"].tolist() == [[0.0, 1.0, 2.0, 3.0]]
        assert ds[2]["x"].tolist() == [[8.0, 9.0, 10.0, 11.0]]

    def test_single_row_is_one_sample(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, x=np.ones((1, 4), dtype=np.float32))
        ds = InputDataDataset(path, self._IO)
        assert len(ds) == 1
        assert ds[0]["x"].shape == (1, 4)

    def test_multiple_inputs_share_leading_dim(self, tmp_path) -> None:
        path = self._write_npz(
            tmp_path,
            x=np.zeros((2, 4), dtype=np.float32),
            y=np.ones((2, 2), dtype=np.float32),
        )
        ds = InputDataDataset(path, self._IO2)
        assert len(ds) == 2
        assert ds[1]["x"].shape == (1, 4)
        assert ds[1]["y"].shape == (1, 2)

    def test_mismatched_leading_dims_error(self, tmp_path) -> None:
        path = self._write_npz(
            tmp_path,
            x=np.zeros((3, 4), dtype=np.float32),
            y=np.ones((2, 2), dtype=np.float32),
        )
        with pytest.raises(click.UsageError, match="same leading"):
            InputDataDataset(path, self._IO2)

    def test_index_out_of_range(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, x=np.ones((2, 4), dtype=np.float32))
        ds = InputDataDataset(path, self._IO)
        with pytest.raises(IndexError):
            _ = ds[2]

    def test_validates_keys_against_io_config(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, wrong=np.ones((1, 4), dtype=np.float32))
        with pytest.raises(click.UsageError, match="do not match"):
            InputDataDataset(path, self._IO)


class TestInputDataCalibrationReader:
    _IO: ClassVar[dict] = {
        "input_names": ["x"],
        "input_shapes": [[1, 4]],
        "input_types": ["float32"],
    }

    def test_reads_limited_samples_and_rewinds(self, tmp_path) -> None:
        path = tmp_path / "inputs.npz"
        np.savez(path, x=np.arange(12, dtype=np.float32).reshape(3, 4))
        reader = InputDataCalibrationReader(path, self._IO, max_samples=2)

        assert reader.get_next()["x"].tolist() == [[0.0, 1.0, 2.0, 3.0]]
        assert reader.get_next()["x"].tolist() == [[4.0, 5.0, 6.0, 7.0]]
        assert reader.get_next() is None

        reader.rewind()
        assert reader.get_next()["x"].tolist() == [[0.0, 1.0, 2.0, 3.0]]

    @pytest.mark.parametrize("max_samples", [0, -1])
    def test_rejects_non_positive_sample_limit(self, tmp_path, max_samples) -> None:
        path = tmp_path / "inputs.npz"
        np.savez(path, x=np.ones((1, 4), dtype=np.float32))

        with pytest.raises(ValueError, match="greater than zero"):
            InputDataCalibrationReader(path, self._IO, max_samples=max_samples)


class TestStaticBatchHonoring:
    """The dataset chunks the sample axis to the candidate's static batch dim."""

    _IO_STATIC4: ClassVar[dict] = {
        "input_names": ["x"],
        "input_shapes": [[4, 3]],
        "input_types": ["float32"],
    }

    def _write_npz(self, tmp_path, **arrays):
        path = tmp_path / "inputs.npz"
        np.savez(path, **arrays)
        return path

    def test_static_batch_chunks_leading_axis(self, tmp_path) -> None:
        # Model batch=4, 8 rows -> 2 samples, each a contiguous batch of 4.
        path = self._write_npz(tmp_path, x=np.arange(24, dtype=np.float32).reshape(8, 3))
        ds = InputDataDataset(path, self._IO_STATIC4)
        assert len(ds) == 2
        assert ds[0]["x"].shape == (4, 3)
        assert ds[1]["x"].shape == (4, 3)
        assert ds[0]["x"][0].tolist() == [0.0, 1.0, 2.0]
        assert ds[1]["x"][0].tolist() == [12.0, 13.0, 14.0]

    def test_static_batch_drops_remainder_with_warning(self, tmp_path, caplog) -> None:
        # 9 rows, batch 4 -> 2 full batches; the trailing row is dropped.
        path = self._write_npz(tmp_path, x=np.zeros((9, 3), dtype=np.float32))
        with caplog.at_level(logging.WARNING, logger="winml.modelkit.datasets.input_data"):
            ds = InputDataDataset(path, self._IO_STATIC4)
        assert len(ds) == 2
        assert "dropping" in caplog.text.lower()

    def test_fewer_rows_than_batch_errors(self, tmp_path) -> None:
        path = self._write_npz(tmp_path, x=np.zeros((2, 3), dtype=np.float32))
        with pytest.raises(click.UsageError, match="needs a batch of 4"):
            InputDataDataset(path, self._IO_STATIC4)

    def test_conflicting_static_batches_error(self, tmp_path) -> None:
        io = {
            "input_names": ["x", "y"],
            "input_shapes": [[4, 3], [2, 3]],
            "input_types": ["float32", "float32"],
        }
        path = self._write_npz(
            tmp_path,
            x=np.zeros((8, 3), dtype=np.float32),
            y=np.zeros((8, 3), dtype=np.float32),
        )
        with pytest.raises(click.UsageError, match="conflicting static batch"):
            InputDataDataset(path, io)

    def test_dynamic_batch_is_one_row_per_sample(self, tmp_path) -> None:
        io = {"input_names": ["x"], "input_shapes": [[None, 3]], "input_types": ["float32"]}
        path = self._write_npz(tmp_path, x=np.zeros((5, 3), dtype=np.float32))
        ds = InputDataDataset(path, io)
        assert len(ds) == 5
        assert ds[0]["x"].shape == (1, 3)

    def test_missing_input_shapes_defaults_to_batch_one(self, tmp_path) -> None:
        io = {"input_names": ["x"], "input_types": ["float32"]}
        path = self._write_npz(tmp_path, x=np.zeros((3, 3), dtype=np.float32))
        ds = InputDataDataset(path, io)
        assert len(ds) == 3
        assert ds[0]["x"].shape == (1, 3)
