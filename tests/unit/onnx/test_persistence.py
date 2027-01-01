# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Tests for modelkit.onnx.persistence module.

Covers load_onnx, save_onnx, and cleanup_onnx with inline and external-data
models, error paths, and edge cases.
"""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import numpy as np
import onnx
import pytest
from google.protobuf.message import EncodeError
from onnx import TensorProto, external_data_helper, helper, numpy_helper
from onnx.external_data_helper import _get_all_tensors, uses_external_data

from winml.modelkit.onnx import (
    EXTERNAL_DATA_THRESHOLD,
    ONNXSaveError,
    cleanup_onnx,
    copy_onnx_model,
    get_external_data_files,
    load_onnx,
    save_onnx,
)


if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_model() -> onnx.ModelProto:
    """Create a minimal valid ONNX model (Relu, no initializers)."""
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])
    node = helper.make_node("Relu", ["X"], ["Y"])
    graph = helper.make_graph([node], "test", [x_info], [y_info])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_model_with_initializer(
    weight_shape: tuple[int, ...] = (512,),
) -> onnx.ModelProto:
    """Create a model with an initializer (Add node with constant weights).

    Default shape (512,) = 2048 bytes, above ONNX's per-tensor
    size_threshold=1024 so it can be externalized when needed.
    """
    rng = np.random.RandomState(0)
    weights = rng.randn(*weight_shape).astype(np.float32)

    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, list(weight_shape))
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, list(weight_shape))
    w_tensor = numpy_helper.from_array(weights, name="W")
    node = helper.make_node("Add", ["X", "W"], ["Y"])
    graph = helper.make_graph([node], "test_init", [x_info], [y_info], initializer=[w_tensor])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_model_with_two_initializers() -> onnx.ModelProto:
    """Create a model with two initializers (Add + Mul with separate weights).

    Shapes (512,) = 2048 bytes each, above ONNX per-tensor size_threshold=1024.
    """
    rng = np.random.RandomState(42)
    w1 = rng.randn(512).astype(np.float32)
    w2 = rng.randn(512).astype(np.float32)

    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [512])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [512])
    w1_tensor = numpy_helper.from_array(w1, name="W1")
    w2_tensor = numpy_helper.from_array(w2, name="W2")
    add_node = helper.make_node("Add", ["X", "W1"], ["mid"])
    mul_node = helper.make_node("Mul", ["mid", "W2"], ["Y"])
    graph = helper.make_graph(
        [add_node, mul_node],
        "test_two_init",
        [x_info],
        [y_info],
        initializer=[w1_tensor, w2_tensor],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


# ============================================================================
# load_onnx tests
# ============================================================================


class TestLoadOnnx:
    """Tests for load_onnx."""

    def test_basic_load(self, tmp_path: Path) -> None:
        """Load a saved model and verify graph structure is intact."""
        model = _make_tiny_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))

        loaded = load_onnx(model_path)

        assert len(loaded.graph.node) == 1
        assert loaded.graph.node[0].op_type == "Relu"
        assert loaded.graph.input[0].name == "X"
        assert loaded.graph.output[0].name == "Y"

    def test_validates_by_default(self, tmp_path: Path) -> None:
        """Validation is on by default; a corrupt file should raise."""
        corrupt_path = tmp_path / "corrupt.onnx"
        corrupt_path.write_bytes(b"NOT_AN_ONNX_MODEL")

        with pytest.raises((onnx.checker.ValidationError, Exception)):
            load_onnx(corrupt_path)

    def test_validate_false_skips_validation(self, tmp_path: Path) -> None:
        """validate=False skips onnx.checker and loads whatever is there."""
        model = _make_tiny_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))

        loaded = load_onnx(model_path, validate=False)
        assert len(loaded.graph.node) == 1

    def test_load_weights_false(self, tmp_path: Path) -> None:
        """load_weights=False loads graph structure without weight data."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))

        loaded = load_onnx(model_path, load_weights=False, validate=False)

        # Graph structure is intact
        assert len(loaded.graph.node) == 1
        assert loaded.graph.node[0].op_type == "Add"

    def test_file_not_found(self) -> None:
        """FileNotFoundError for a path that does not exist."""
        with pytest.raises(FileNotFoundError, match="ONNX model not found"):
            load_onnx("/nonexistent/path/model.onnx")

    def test_accepts_path_object(self, tmp_path: Path) -> None:
        """Accepts pathlib.Path as well as str."""
        model = _make_tiny_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))

        loaded = load_onnx(model_path)
        assert isinstance(loaded, onnx.ModelProto)

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        """Accepts a plain string path."""
        model = _make_tiny_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))

        loaded = load_onnx(str(model_path))
        assert isinstance(loaded, onnx.ModelProto)

    def test_load_external_data_model(self, tmp_path: Path) -> None:
        """Loading a model saved with external data resolves the sidecar weights."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "ext_model.onnx"
        save_onnx(model, model_path, threshold_size=0)

        loaded = load_onnx(model_path, validate=False)

        # Weight data should be loaded (non-empty raw_data on initializer)
        assert len(loaded.graph.initializer) == 1
        w = numpy_helper.to_array(loaded.graph.initializer[0])
        assert w.shape == (512,)
        assert w.dtype == np.float32

    def test_validate_external_data_model(self, tmp_path: Path) -> None:
        """Path-based validation works for models with external data sidecar."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "val_ext.onnx"
        save_onnx(model, model_path, threshold_size=0)

        # validate=True (default) should succeed using path-based check
        loaded = load_onnx(model_path)
        assert len(loaded.graph.node) == 1


# ============================================================================
# save_onnx tests
# ============================================================================


class TestSaveOnnx:
    """Tests for save_onnx."""

    def test_small_model_saves_inline(self, tmp_path: Path) -> None:
        """A small model should save inline with no .data sidecar."""
        model = _make_tiny_model()
        model_path = tmp_path / "small.onnx"

        save_onnx(model, model_path)

        assert model_path.exists()
        data_path = tmp_path / "small.onnx.data"
        assert not data_path.exists()

    def test_threshold_zero_forces_external(self, tmp_path: Path) -> None:
        """threshold_size=0 forces external data regardless of model size."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "forced.onnx"

        save_onnx(model, model_path, threshold_size=0)

        assert model_path.exists()
        data_path = tmp_path / "forced.onnx.data"
        assert data_path.exists()

    def test_use_external_data_false_forces_inline(self, tmp_path: Path) -> None:
        """use_external_data=False forces inline, even with threshold_size=0."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "inline.onnx"

        save_onnx(model, model_path, use_external_data=False, threshold_size=0)

        assert model_path.exists()
        data_path = tmp_path / "inline.onnx.data"
        assert not data_path.exists()

    def test_large_model_exceeds_threshold(self, tmp_path: Path) -> None:
        """Model exceeding threshold_size saves with external data."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "large.onnx"

        # Use a tiny threshold so our small model triggers external data
        save_onnx(model, model_path, threshold_size=1)

        assert model_path.exists()
        data_path = tmp_path / "large.onnx.data"
        assert data_path.exists()

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        """Parent directories are created automatically."""
        model = _make_tiny_model()
        model_path = tmp_path / "a" / "b" / "c" / "model.onnx"

        save_onnx(model, model_path)

        assert model_path.exists()

    def test_custom_location(self, tmp_path: Path) -> None:
        """Custom location parameter controls the .data filename."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "custom.onnx"

        save_onnx(model, model_path, threshold_size=0, location="weights.bin")

        assert model_path.exists()
        custom_data = tmp_path / "weights.bin"
        assert custom_data.exists()
        # Default name should NOT exist
        default_data = tmp_path / "custom.onnx.data"
        assert not default_data.exists()

    def test_threshold_negative_forces_external(self, tmp_path: Path) -> None:
        """Negative threshold_size triggers external data (same as zero)."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "neg_thresh.onnx"

        save_onnx(model, model_path, threshold_size=-1)

        assert model_path.exists()
        data_path = tmp_path / "neg_thresh.onnx.data"
        assert data_path.exists()

    def test_model_below_threshold_saves_inline(self, tmp_path: Path) -> None:
        """A model with initializers but below threshold saves inline."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "below.onnx"

        # Default threshold is 100 MiB; our tiny model is well below
        save_onnx(model, model_path)

        assert model_path.exists()
        data_path = tmp_path / "below.onnx.data"
        assert not data_path.exists()

    def test_large_model_via_mocked_bytesize(self, tmp_path: Path) -> None:
        """Model with raw tensor data >= threshold triggers external data path.

        Uses a low threshold to simulate the large-model code path without
        allocating gigabytes of memory.
        """
        model = _make_model_with_initializer()
        model_path = tmp_path / "mocked_large.onnx"

        # Use threshold_size=1 so even tiny tensor data exceeds it
        save_onnx(model, model_path, threshold_size=1)

        assert model_path.exists()
        data_path = tmp_path / "mocked_large.onnx.data"
        assert data_path.exists()

    def test_respects_existing_external_data_markers(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Preserve unloaded external data markers even when inline saving is requested.

        When a model is loaded graph-only (load_external_data=False) it retains
        external data markers.  Re-saving with use_external_data=False should
        still preserve those markers in the new graph.
        """
        model = _make_model_with_initializer()

        # First save with external data to set markers
        step1_dir = tmp_path / "step1"
        step1_dir.mkdir()
        step1_path = step1_dir / "model.onnx"
        save_onnx(model, step1_path, threshold_size=0)

        # Reload WITHOUT weights to preserve external data markers
        marked_model = onnx.load(str(step1_path), load_external_data=False)

        # Verify it has external markers
        has_markers = any(uses_external_data(t) for t in _get_all_tensors(marked_model))
        assert has_markers, "Model should have external data markers after step1"

        # Save again with use_external_data=False; markers should override
        step2_dir = tmp_path / "step2"
        step2_dir.mkdir()
        step2_path = step2_dir / "model.onnx"
        save_onnx(marked_model, step2_path, use_external_data=False)

        assert step2_path.exists()
        assert f"{step1_path.name}.data" in caplog.text
        assert "copy_onnx_model" in caplog.text
        assert "sparse" in caplog.text and "function" in caplog.text

        # Verify that external data markers were preserved in the re-saved model
        resaved = onnx.load(str(step2_path), load_external_data=False)
        has_markers_after = any(uses_external_data(t) for t in _get_all_tensors(resaved))
        assert has_markers_after, (
            "External data markers should be preserved because the model "
            "already had them, overriding use_external_data=False"
        )

    @pytest.mark.parametrize("nested", [False, True], ids=["initializer", "nested-attribute"])
    @pytest.mark.parametrize("field", ["values", "indices"])
    def test_sparse_sidecar_survives_graph_only_save(
        self, tmp_path: Path, nested: bool, field: str
    ) -> None:
        model = _make_model_with_two_initializers()
        weight = model.graph.initializer.pop(0)
        data = numpy_helper.to_array(weight)
        indices = np.flatnonzero(data > 0).astype(np.int64)
        sparse = helper.make_sparse_tensor(
            numpy_helper.from_array(data[indices], name=weight.name),
            numpy_helper.from_array(indices),
            data.shape,
        )
        path = tmp_path / "sparse.onnx"
        sidecar = tmp_path / f"{path.name}.data"
        tensor = getattr(sparse, field)
        external_data_helper.set_external_data(tensor, location=sidecar.name)
        external_data_helper.save_external_data(tensor, str(tmp_path))
        tensor.ClearField("raw_data")
        original = sidecar.read_bytes()
        if nested:
            branch = helper.make_graph(
                [helper.make_node("Constant", [], ["result"], sparse_value=sparse)],
                "branch",
                [],
                [helper.make_tensor_value_info("result", weight.data_type, data.shape)],
            )
            model.graph.input.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
            model.graph.node.insert(
                0,
                helper.make_node(
                    "If", ["cond"], [weight.name], then_branch=branch, else_branch=branch
                ),
            )
        else:
            model.graph.sparse_initializer.append(sparse)
        onnx.save_model(model, path)

        # ONNX 1.20's checker cannot infer shapes with external sparse indices.
        graph_only = load_onnx(path, load_weights=False, validate=field != "indices")
        save_onnx(graph_only, path, threshold_size=0)

        assert sidecar.read_bytes() == original
        graph = load_onnx(path, validate=field != "indices").graph
        result = (
            graph.node[0].attribute[0].g.node[0].attribute[0].sparse_tensor
            if nested
            else graph.sparse_initializer[0]
        )
        np.testing.assert_array_equal(
            numpy_helper.to_array(result.values, base_dir=str(tmp_path)), data[indices]
        )
        np.testing.assert_array_equal(
            numpy_helper.to_array(result.indices, base_dir=str(tmp_path)), indices
        )

    def test_preserves_initializer_in_local_function_branch(self, tmp_path: Path) -> None:
        model = _make_model_with_initializer()
        source = tmp_path / "source.onnx"
        sidecar = tmp_path / f"{source.name}.data"
        save_onnx(model, source, threshold_size=0)
        original = sidecar.read_bytes()
        branch = model.graph
        inputs = [
            branch.input.pop(),
            helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
        ]
        function = helper.make_function(
            "local",
            "Choose",
            [value.name for value in inputs],
            [branch.output[0].name],
            [
                helper.make_node(
                    "If",
                    [inputs[1].name],
                    [branch.output[0].name],
                    then_branch=branch,
                    else_branch=branch,
                )
            ],
            opset_imports=model.opset_import,
        )
        call = helper.make_node(
            function.name, function.input, function.output, domain=function.domain
        )
        model = helper.make_model(
            helper.make_graph([call], "main", inputs, branch.output),
            opset_imports=[*model.opset_import, helper.make_opsetid(function.domain, 1)],
            functions=[function],
        )
        onnx.save_model(model, source)

        save_onnx(load_onnx(source, load_weights=False), source, threshold_size=0)

        assert sidecar.read_bytes() == original
        nested = load_onnx(source).functions[0].node[0].attribute[0].g
        assert uses_external_data(nested.initializer[0])

    @pytest.mark.parametrize("nested", [False, True])
    def test_function_default_preserves_sidecar(self, tmp_path: Path, nested: bool) -> None:
        model = _make_model_with_initializer()
        source = tmp_path / "source.onnx"
        sidecar = source.with_suffix(".onnx.data")
        tensor = _make_model_with_two_initializers().graph.initializer[0]
        expected = tensor.raw_data
        external_data_helper.set_external_data(tensor, location=sidecar.name)
        external_data_helper.save_external_data(tensor, str(tmp_path))
        tensor.ClearField("raw_data")
        default = helper.make_graph(
            [helper.make_node("Constant", [], [tensor.name], value=tensor)],
            "default",
            [],
            [helper.make_tensor_value_info(tensor.name, tensor.data_type, tensor.dims)],
        )
        model.functions.append(
            helper.make_function(
                "local",
                "Fallback",
                ["x"],
                ["y"],
                [helper.make_node("Identity", ["x"], ["y"])],
                model.opset_import,
                attribute_protos=[helper.make_attribute("fallback", default if nested else tensor)],
            )
        )
        onnx.save_model(model, source)
        save_onnx(load_onnx(source, load_weights=False), source, threshold_size=0)

        assert sidecar.read_bytes() == expected
        assert load_onnx(source, load_weights=False).functions == model.functions
        assert get_external_data_files(source) == [sidecar.name]

    @pytest.mark.parametrize("prefix", ["", "./"])
    def test_shared_sparse_sidecar_survives_dense_inlining(
        self, tmp_path: Path, prefix: str
    ) -> None:
        model = _make_model_with_two_initializers()
        source = tmp_path / "shared.onnx"
        sidecar = source.with_suffix(".onnx.data")
        weight = model.graph.initializer.pop()
        values = numpy_helper.to_array(weight).copy()
        indices = np.flatnonzero(values).astype(np.int64)
        sparse = helper.make_sparse_tensor(weight, numpy_helper.from_array(indices), values.shape)
        external_data_helper.set_external_data(sparse.values, location=prefix + sidecar.name)
        external_data_helper.save_external_data(sparse.values, str(tmp_path))
        sparse.values.ClearField("raw_data")
        model.graph.sparse_initializer.append(sparse)
        external_data_helper.set_external_data(model.graph.initializer[0], location=sidecar.name)
        onnx.save_model(model, source)
        original = sidecar.read_bytes()
        previous = get_external_data_files(source)
        assert previous == [sidecar.name]

        save_onnx(load_onnx(source), source, use_external_data=False)

        # Export cleanup removes every previously known file no longer discovered.
        assert get_external_data_files(source) == previous
        saved = load_onnx(source, load_weights=False).graph
        assert not uses_external_data(saved.initializer[0])
        assert sidecar.read_bytes() == original
        np.testing.assert_array_equal(
            numpy_helper.to_array(saved.sparse_initializer[0].values, base_dir=str(tmp_path)),
            values,
        )
        copied = tmp_path / "copy" / "renamed.onnx"
        copy_onnx_model(source, copied)
        assert get_external_data_files(copied) == [f"{copied.name}.data"]
        assert copied.with_suffix(".onnx.data").read_bytes() == original

    def test_discovery_without_repeated_descriptor_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        fields = onnx.GraphProto.ListFields

        def legacy_fields(graph):
            return [(SimpleNamespace(message_type=f.message_type), v) for f, v in fields(graph)]

        monkeypatch.setattr(onnx.GraphProto, "ListFields", legacy_fields)
        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        assert get_external_data_files(path) == [path.name + ".data"]

    def test_interrupted_inline_setup_restores_external_markers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _make_model_with_two_initializers()
        path = tmp_path / "model.onnx"
        weights = [tensor.raw_data for tensor in model.graph.initializer]
        save_onnx(model, path, threshold_size=0)
        sidecar = path.with_suffix(".onnx.data")
        original = sidecar.read_bytes()
        for tensor, data in zip(model.graph.initializer, weights, strict=True):
            tensor.raw_data = data
        before = model.SerializeToString()
        clear = TensorProto.ClearField

        def interrupt(tensor, field):
            clear(tensor, field)
            if field == "data_location":
                raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(TensorProto, "ClearField", interrupt)
            with pytest.raises(KeyboardInterrupt):
                save_onnx(model, path, use_external_data=False)

        assert model.SerializeToString() == before
        save_onnx(model, path, use_external_data=False)
        assert sidecar.read_bytes() == original

    def test_repeated_inline_saves_restore_function_metadata(self, tmp_path: Path) -> None:
        model = _make_model_with_initializer()
        tensor = model.graph.initializer[0]
        sidecar = tmp_path / "weights.bin"
        value = numpy_helper.to_array(tensor).copy()
        node = helper.make_node("Constant", [], [tensor.name], value=tensor)
        external_data_helper.set_external_data(node.attribute[0].t, location=sidecar.name)
        model.functions.append(
            helper.make_function("local", "Value", [], node.output, [node], model.opset_import)
        )
        onnx.save_model(model, tmp_path / "source.onnx")
        edited = model.functions[0].node[0].attribute[0].t
        edited.raw_data = (value * 2).tobytes()
        before = model.SerializeToString()
        for _ in range(2):
            save_onnx(model, tmp_path / "output.onnx", location=sidecar.name)
            assert model.SerializeToString() == before
            assert sidecar.read_bytes() == value.tobytes()

    @pytest.mark.parametrize("use_external_data", [True, False])
    def test_small_loaded_marker_is_relocated_without_old_offset(
        self, tmp_path: Path, use_external_data: bool
    ) -> None:
        model = _make_model_with_initializer((8,))
        tensor = model.graph.initializer[0]
        expected = numpy_helper.to_array(tensor).copy()
        source = tmp_path / "source.bin"
        external_data_helper.set_external_data(tensor, location=source.name, offset=expected.nbytes)
        onnx.save_model(model, tmp_path / "source.onnx")
        original = source.read_bytes()
        updated = expected * 2
        tensor.raw_data = updated.tobytes()
        output = tmp_path / "edited.onnx"
        edits = tmp_path / "edits.bin"

        save_onnx(
            model,
            output,
            threshold_size=0,
            location=edits.name,
            use_external_data=use_external_data,
        )

        assert source.read_bytes() == original
        assert edits.read_bytes() == updated.tobytes()
        np.testing.assert_array_equal(
            numpy_helper.to_array(load_onnx(output).graph.initializer[0]), updated
        )

    @pytest.mark.parametrize(
        ("edits", "location", "use_external_data"),
        [
            (("typed",), "weights.bin", True),
            (("raw",), "weights.bin", True),
            (("typed", "unloaded"), "fresh.bin", True),
            (("typed", "raw"), "weights.bin", False),
            (("typed", "raw"), "fresh.bin", False),
        ],
    )
    def test_inline_edits_preserve_source_sidecar(
        self, tmp_path: Path, edits: tuple[str, ...], location: str, use_external_data: bool
    ) -> None:
        model = (
            _make_model_with_two_initializers()
            if len(edits) == 2
            else _make_model_with_initializer()
        )
        expected = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        source = tmp_path / "source.onnx"
        weights = tmp_path / "weights.bin"
        save_onnx(model, source, threshold_size=0, location=weights.name)
        original = weights.read_bytes()
        for i, edit in enumerate(edits):
            if edit == "typed":
                expected[i] *= 2
                model.graph.initializer[i].float_data.extend(expected[i].tolist())
            elif edit == "raw":
                expected[i] *= 2
                model.graph.initializer[i].raw_data = expected[i].tobytes()
        output = tmp_path / "edited.onnx"

        for _ in range(2):
            save_onnx(
                model,
                output,
                threshold_size=0,
                location=location,
                use_external_data=use_external_data,
            )
            assert weights.read_bytes() == original
        assert not (tmp_path / "fresh.bin").exists()
        assert get_external_data_files(output) == ([weights.name] if "unloaded" in edits else [])
        for tensor, data in zip(load_onnx(output).graph.initializer, expected, strict=True):
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), data)

    def test_reuses_only_loaded_location_in_fresh_directory(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = _make_model_with_two_initializers()
        first, second = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        edits, weights = tmp_path / "edits.bin", tmp_path / "weights.bin"
        for tensor, path in zip(model.graph.initializer, (edits, weights), strict=True):
            external_data_helper.set_external_data(tensor, location=path.name)
        onnx.save_model(model, tmp_path / "source.onnx")
        output = tmp_path / "new" / "edited.onnx"
        output.parent.mkdir()
        (output.parent / weights.name).write_bytes(weights.read_bytes())
        updated = first * 2
        model.graph.initializer[0].raw_data = updated.tobytes()

        save_onnx(model, output, threshold_size=0, location=edits.name)

        assert "copy_onnx_model" not in caplog.text
        assert edits.read_bytes() == first.tobytes()
        assert (output.parent / edits.name).read_bytes() == updated.tobytes()
        reloaded = load_onnx(output)
        for tensor, expected in zip(reloaded.graph.initializer, (updated, second), strict=True):
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), expected)

    @pytest.mark.parametrize("use_external_data", [True, False])
    @pytest.mark.parametrize("replace_tensor", [True, False])
    def test_mixed_save_of_edited_tensor_attribute(
        self, tmp_path: Path, use_external_data: bool, replace_tensor: bool
    ) -> None:
        model = _make_model_with_two_initializers()
        first, second = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        weight = model.graph.initializer.pop(0)
        model.graph.node.insert(0, helper.make_node("Constant", [], [weight.name], value=weight))
        source = tmp_path / "source.bin"
        onnx.save_model(
            model,
            tmp_path / "source.onnx",
            save_as_external_data=True,
            location=source.name,
            convert_attribute=True,
            size_threshold=0,
        )
        original = source.read_bytes()
        updated = first * 2
        attribute = model.graph.node[0].attribute[0].t
        if replace_tensor:
            attribute.CopyFrom(numpy_helper.from_array(updated))
        else:
            attribute.raw_data = updated.tobytes()
        edits = tmp_path / "edits.bin"
        output = tmp_path / "edited.onnx"

        save_onnx(
            model,
            output,
            threshold_size=0,
            location=edits.name,
            use_external_data=use_external_data,
        )

        assert source.read_bytes() == original
        assert edits.exists() is use_external_data
        reloaded = load_onnx(output)
        np.testing.assert_array_equal(
            numpy_helper.to_array(reloaded.graph.node[0].attribute[0].t), updated
        )
        np.testing.assert_array_equal(numpy_helper.to_array(reloaded.graph.initializer[0]), second)

    def test_loaded_edit_cannot_replace_source_sidecar_in_subdirectory(self, tmp_path: Path):
        source = tmp_path / "source.onnx"
        weights = tmp_path / "data" / "weights.bin"
        weights.parent.mkdir()
        model = _make_model_with_initializer()
        values = numpy_helper.to_array(model.graph.initializer[0]).copy()
        save_onnx(
            model, source, threshold_size=0, location=weights.relative_to(tmp_path).as_posix()
        )
        updated = values * 2
        model.graph.initializer[0].raw_data = updated.tobytes()
        output = weights.parent / "edited.onnx"

        save_onnx(model, output, threshold_size=0, location=weights.name)

        assert weights.read_bytes() == values.tobytes()
        assert not get_external_data_files(output)
        np.testing.assert_array_equal(
            numpy_helper.to_array(load_onnx(source).graph.initializer[0]), values
        )
        np.testing.assert_array_equal(
            numpy_helper.to_array(load_onnx(output).graph.initializer[0]), updated
        )

    @pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink", "unprivileged"])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("edit", ["unloaded", "raw", "typed"])
    def test_graph_destination_cannot_overwrite_external_weights(
        self, tmp_path: Path, alias: str, nested: bool, edit: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "source.onnx"
        directory = tmp_path / "data" if nested else tmp_path
        directory.mkdir(exist_ok=True)
        weights = directory / "weights.onnx"
        location = weights.relative_to(tmp_path).as_posix()
        save_onnx(_make_model_with_initializer(), source, threshold_size=0, location=location)
        original = load_onnx(source)
        graph = load_onnx(source, load_weights=False)
        if edit != "unloaded":
            updated = numpy_helper.to_array(original.graph.initializer[0]) * 2
            if edit == "raw":
                graph.graph.initializer[0].raw_data = updated.tobytes()
            else:
                graph.graph.initializer[0].float_data.extend(updated.tolist())

        destination = weights if alias == "direct" else directory / "alias.onnx"
        if alias == "hardlink":
            destination.hardlink_to(weights)
        elif alias in {"symlink", "unprivileged"}:
            if alias == "unprivileged":

                def deny_symlink(*args):
                    error = OSError("Symlink privilege not held")
                    error.winerror = 1314
                    raise error

                monkeypatch.setattr(type(destination), "symlink_to", deny_symlink)
            try:
                destination.symlink_to(weights)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                destination.hardlink_to(weights)
        destination.with_suffix(".onnx.data").write_bytes(source.read_bytes())
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

        with pytest.raises(ONNXSaveError, match="external weights") as exc:
            save_onnx(graph, destination, threshold_size=0)

        assert exc.value.path == destination
        assert destination.samefile(weights)
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
        assert load_onnx(source) == original

    @pytest.mark.parametrize("dangling", [False, True])
    def test_external_save_rejects_sidecar_symlink(
        self, tmp_path: Path, dangling: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "model.onnx"
        target = tmp_path / "weights.bin"
        sidecar = path.with_suffix(".onnx.data")
        save_onnx(_make_model_with_initializer(), path, threshold_size=0, location=target.name)
        if dangling:
            target.unlink()
        try:
            sidecar.symlink_to(target)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            monkeypatch.setattr(type(sidecar), "is_symlink", lambda p: p == sidecar)
        before = {p: p.read_bytes() for p in tmp_path.iterdir() if p != sidecar}

        with pytest.raises(ONNXSaveError, match="symbolic link") as exc:
            save_onnx(_make_model_with_two_initializers(), path, threshold_size=0)

        assert exc.value.path == path
        assert sidecar.is_symlink()
        assert {p: p.read_bytes() for p in tmp_path.iterdir() if p != sidecar} == before

    @pytest.mark.parametrize("symlink", [False, True])
    def test_linked_graph_rejected_before_replacing_weights(
        self, tmp_path: Path, symlink: bool
    ) -> None:
        path = tmp_path / "model.onnx"
        alias = tmp_path / "alias.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        if symlink:
            try:
                alias.symlink_to(path)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                alias.hardlink_to(path)
        else:
            alias.hardlink_to(path)
        destination = alias if alias.is_symlink() else path
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        replacement = _make_model_with_two_initializers()
        with pytest.raises(ONNXSaveError, match="link") as exc:
            save_onnx(replacement, destination, threshold_size=0)

        assert exc.value.path == destination
        assert alias.samefile(path)
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
        if not alias.is_symlink():
            # A new sidecar leaves the old graph's weights intact.
            original = load_onnx(alias)
            save_onnx(replacement, path, threshold_size=0, location="fresh.bin")
            assert load_onnx(alias) == original

    @pytest.mark.parametrize("mixed", [False, True])
    @pytest.mark.parametrize("typed", [False, True])
    def test_oversized_inline_fallback_preserves_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool, typed: bool
    ) -> None:
        model = _make_model_with_two_initializers() if mixed else _make_model_with_initializer()
        updated = numpy_helper.to_array(model.graph.initializer[0]) * 2
        source = tmp_path / "source.onnx"
        save_onnx(model, source, threshold_size=0)
        edited = model.graph.initializer[0]
        if typed:
            edited.float_data.extend(updated.tolist())
        else:
            edited.raw_data = updated.tobytes()
        snapshot = model.SerializeToString()
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        # The tensor alone fits. The full inline model exceeds the reduced limit.
        monkeypatch.setattr(onnx.checker, "MAXIMUM_PROTOBUF", updated.nbytes + 1)
        with pytest.raises(ONNXSaveError, match="unused sidecar") as exc:
            save_onnx(model, source, threshold_size=0)
        assert exc.value.path == source
        assert model.SerializeToString() == snapshot
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("location", [None, "weights.bin"])
    def test_graph_only_resave_preserves_sidecar(
        self, tmp_path: Path, location: str | None
    ) -> None:
        model = _make_model_with_initializer()
        expected = numpy_helper.to_array(model.graph.initializer[0]).copy()
        path = tmp_path / "model.onnx"
        save_onnx(model, path, threshold_size=0, location=location)
        sidecar = tmp_path / (location or f"{path.name}.data")
        original = sidecar.read_bytes()

        graph_only = load_onnx(path, load_weights=False)
        graph_only.doc_string = "updated"
        save_onnx(graph_only, path, location=location)
        save_onnx(graph_only, path, location=location, use_external_data=False)

        assert sidecar.read_bytes() == original
        assert not graph_only.graph.initializer[0].HasField("raw_data")
        reloaded = load_onnx(path)
        assert reloaded.doc_string == graph_only.doc_string
        actual = numpy_helper.to_array(reloaded.graph.initializer[0])
        np.testing.assert_array_equal(actual, expected)

    def test_external_replacement_keeps_previous_generation_readable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pathlib import Path

        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        previous = load_onnx(path)
        old_graph = load_onnx(path, load_weights=False)
        old_weights = path.with_suffix(".onnx.data")
        original = old_weights.read_bytes()
        replacement = _make_model_with_two_initializers()
        replace = Path.replace

        def inspect_before_publish(sibling, destination):
            if destination == path:
                assert load_onnx(path) == previous
                assert old_weights.read_bytes() == original
            return replace(sibling, destination)

        monkeypatch.setattr(Path, "replace", inspect_before_publish)
        save_onnx(replacement, path, threshold_size=0)
        assert old_weights.read_bytes() == original
        external_data_helper.load_external_data_for_model(old_graph, str(tmp_path))
        assert old_graph == previous
        assert get_external_data_files(path) != [old_weights.name]
        assert load_onnx(path, load_weights=False) == replacement

    def test_explicit_location_collision_requires_an_unused_path(self, tmp_path: Path) -> None:
        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, location="weights.bin", threshold_size=0)
        previous = {p: p.read_bytes() for p in tmp_path.iterdir()}
        with pytest.raises(ONNXSaveError, match="unused sidecar"):
            save_onnx(
                _make_model_with_two_initializers(), path, location="weights.bin", threshold_size=0
            )
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == previous

    def test_small_external_request_does_not_reserve_an_occupied_location(self, tmp_path):
        path = tmp_path / "model.onnx"
        weights = tmp_path / "weights.bin"
        model = _make_model_with_initializer((2,))
        expected = model.SerializeToString()
        weights.write_bytes(expected)
        save_onnx(model, path, location=weights.name, threshold_size=0)
        assert path.read_bytes() == expected
        assert weights.read_bytes() == expected
        assert not get_external_data_files(path)

    def test_external_save_rechecks_the_open_weights_before_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pathlib import Path

        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        previous = load_onnx(path)
        model = _make_model_with_two_initializers()
        before = model.SerializeToString()
        save = onnx.save_model
        stats = Path.lstat

        def substitute(model, graph):
            save(model, graph)
            # Simulate a name pointing to a different file on platforms where
            # replacing an open file is disallowed by the operating system.
            monkeypatch.setattr(Path, "lstat", lambda p: stats(path if p.suffix == ".data" else p))

        def reopen(*args):
            pytest.fail("the sidecar must be written through its original handle")

        monkeypatch.setattr(external_data_helper, "save_external_data", reopen)
        monkeypatch.setattr(onnx, "save_model", substitute)
        with pytest.raises(ONNXSaveError, match="Staged weights changed"):
            save_onnx(model, path, threshold_size=0)
        assert load_onnx(path) == previous
        assert model.SerializeToString() == before
        assert len(list(tmp_path.glob("model.onnx.*.data"))) == 1

    @pytest.mark.parametrize("linked", [False, True])
    def test_external_location_cannot_escape_graph_directory(self, tmp_path, linked, monkeypatch):
        from pathlib import Path

        output = tmp_path / "output"
        output.mkdir()
        path = output / "model.onnx"
        if linked:
            parent = output / "alias"
            try:
                parent.symlink_to(tmp_path, target_is_directory=True)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                parent.mkdir()
                resolve = Path.resolve

                def resolve_parent(p, *args, **kwargs):
                    return tmp_path if p == parent else resolve(p, *args, **kwargs)

                monkeypatch.setattr(Path, "resolve", resolve_parent)
            location = "alias/weights.bin"
        else:
            location = "../weights.bin"
        with pytest.raises(ONNXSaveError, match="must stay inside"):
            save_onnx(_make_model_with_initializer(), path, threshold_size=0, location=location)
        assert not path.exists()
        assert not (tmp_path / "weights.bin").exists()

    @pytest.mark.parametrize("kind", ["sparse", "default"])
    def test_externalizes_large_raw_data_outside_dense_initializers(
        self, tmp_path, monkeypatch, kind
    ):
        model = _make_tiny_model()
        tensor = _make_model_with_initializer().graph.initializer[0]
        expected = tensor.raw_data
        if kind == "default":
            model.functions.append(
                helper.make_function(
                    "local",
                    "Fallback",
                    ["x"],
                    ["y"],
                    [helper.make_node("Identity", ["x"], ["y"])],
                    model.opset_import,
                    attribute_protos=[helper.make_attribute("fallback", tensor)],
                )
            )
        else:
            indices = numpy_helper.from_array(np.arange(tensor.dims[0], dtype=np.int64))
            model.graph.sparse_initializer.append(
                helper.make_sparse_tensor(tensor, indices, tensor.dims)
            )
        path = tmp_path / "out.onnx"
        monkeypatch.setattr(onnx.checker, "MAXIMUM_PROTOBUF", len(expected))
        save_onnx(model, path, threshold_size=len(expected))
        result = load_onnx(path, load_weights=False, validate=False)
        saved = (
            result.functions[0].attribute_proto[0].t
            if kind == "default"
            else result.graph.sparse_initializer[0].values
        )
        assert uses_external_data(saved)
        assert numpy_helper.to_array(saved, base_dir=str(tmp_path)).tobytes() == expected

    def test_regular_inline_save_does_not_measure_the_proto_twice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _make_model_with_initializer()
        path = tmp_path / "model.onnx"
        monkeypatch.setattr(onnx.ModelProto, "ByteSize", lambda _: pytest.fail("extra size pass"))
        save_onnx(model, path)
        assert load_onnx(path) == model

    def test_graph_size_limit_restores_existing_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_two_initializers(), path, threshold_size=0)
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        model = load_onnx(path)
        tensor = model.graph.initializer[1]
        tensor.raw_data = (numpy_helper.to_array(tensor) * 2).tobytes()
        snapshot = model.SerializeToString()
        monkeypatch.setattr(onnx.checker, "MAXIMUM_PROTOBUF", path.stat().st_size)
        with pytest.raises(ONNXSaveError, match="protobuf size limit"):
            save_onnx(model, path, threshold_size=0)
        assert model.SerializeToString() == snapshot
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("error_type", [ValueError, EncodeError])
    @pytest.mark.parametrize("external", [False, True])
    def test_serialization_error_preserves_graph_and_mixed_edits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type, external: bool
    ) -> None:
        model = _make_model_with_two_initializers()
        first, second = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        path = tmp_path / "model.onnx"
        save_onnx(model, path, threshold_size=0)
        model.graph.initializer[0].float_data.extend((first * 2).tolist())
        model.graph.initializer[1].raw_data = (second * 2).tobytes()
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        snapshot = model.SerializeToString()
        serialize = onnx.ModelProto.SerializeToString

        def limited(proto):
            data = serialize(proto)
            if len(data) > first.nbytes:
                raise error_type("inline data too large")
            return data

        with monkeypatch.context() as patch:
            patch.setattr(onnx.ModelProto, "SerializeToString", limited)
            with pytest.raises(ONNXSaveError) as failure:
                save_onnx(
                    model, path, threshold_size=0, location="fresh.bin", use_external_data=external
                )

        assert failure.value.path == path
        assert isinstance(failure.value.__cause__, error_type)
        assert model.SerializeToString() == snapshot
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("destination", ["model.onnx", "copy/model.onnx"])
    def test_graph_only_resave_with_one_loaded_weight(
        self, tmp_path: Path, destination: str
    ) -> None:
        model = _make_model_with_two_initializers()
        first, second = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        path = tmp_path / "model.onnx"
        save_onnx(model, path, threshold_size=0)
        sidecar = tmp_path / f"{path.name}.data"
        original = sidecar.read_bytes()

        # ONNX externalization leaves the same object with unresolved references.
        # A single edited tensor can carry raw bytes alongside its old location.
        updated = first * 2
        model.graph.initializer[0].raw_data = updated.tobytes()
        output = tmp_path / destination
        save_onnx(model, output, threshold_size=0)

        assert sidecar.read_bytes() == original
        if output != path:
            # The caller can copy the original sidecar after saving the graph.
            copied = output.parent / sidecar.name
            assert not copied.exists()
            copied.write_bytes(original)
        reloaded = load_onnx(output)
        np.testing.assert_array_equal(numpy_helper.to_array(reloaded.graph.initializer[0]), updated)
        np.testing.assert_array_equal(numpy_helper.to_array(reloaded.graph.initializer[1]), second)

    @pytest.mark.parametrize(
        ("location", "threshold_size"),
        [(None, 0), ("edits.bin", 0), (None, EXTERNAL_DATA_THRESHOLD)],
    )
    def test_mixed_save_applies_threshold_to_fresh_sidecar(
        self, tmp_path: Path, location: str | None, threshold_size: int
    ) -> None:
        model = _make_model_with_two_initializers()
        first, second = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]
        source = tmp_path / "source.onnx"
        save_onnx(model, source, threshold_size=0)
        sidecar = tmp_path / f"{source.name}.data"
        original = sidecar.read_bytes()

        updated = first * 2
        model.graph.initializer[0].raw_data = updated.tobytes()
        output = tmp_path / "output.onnx"
        save_onnx(model, output, threshold_size=threshold_size, location=location)
        save_onnx(model, output, threshold_size=threshold_size, location=location)

        assert sidecar.read_bytes() == original
        edits = tmp_path / (location or f"{output.name}.data")
        if threshold_size == 0:
            assert edits.read_bytes() == updated.tobytes()
            assert set(get_external_data_files(output)) == {sidecar.name, edits.name}
        else:
            assert not edits.exists()
        reloaded = load_onnx(output)
        for tensor, expected in zip(reloaded.graph.initializer, (updated, second), strict=True):
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), expected, strict=True)

    def test_save_external_with_stale_data_in_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """save_onnx succeeds when a stale .data file exists in the CWD.

        Regression test for the CWD vs output-directory path mismatch:
        the ONNX library's existence check used to resolve the external data
        location relative to CWD rather than the output directory.  When a
        stale ``export.onnx.data`` file existed in CWD from a previous build,
        it triggered a false-positive ``FileExistsError`` even though the
        target output directory was clean.
        """
        # Simulate a previous build leaving stale sidecar in CWD
        stale_data = tmp_path / "export.onnx.data"
        stale_data.write_bytes(b"stale")

        # Output goes to a clean subdirectory, CWD is tmp_path (has stale file)
        output_dir = tmp_path / "subdir"
        output_dir.mkdir()
        monkeypatch.chdir(tmp_path)

        model = _make_model_with_initializer()
        model_path = output_dir / "export.onnx"

        # Must not raise FileExistsError despite stale file in CWD.
        # _make_model_with_initializer() is used because an initializer tensor
        # is required to trigger the external-data code path with threshold_size=0.
        with monkeypatch.context() as guard:
            guard.setattr(
                "os.chdir", lambda _: pytest.fail("saving must not change the process CWD")
            )
            save_onnx(model, model_path, threshold_size=0)

        assert model_path.exists()
        assert (output_dir / "export.onnx.data").exists()
        # Stale file in CWD must be untouched
        assert stale_data.exists()

    def test_alias_parent_and_sidecar_rollback_use_one_directory(self, tmp_path, monkeypatch):
        actual = tmp_path / "actual"
        child = actual / "child"
        child.mkdir(parents=True)
        link = tmp_path / "alias"
        try:
            link.symlink_to(child, target_is_directory=True)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            link = child
        destination = link / ".." / "model.onnx"
        parent = destination.parent.resolve()
        before = set(tmp_path.rglob("*"))
        model = _make_model_with_initializer()
        original = model.SerializeToString()
        serialize = onnx.ModelProto.SerializeToString

        def fail_after_external_write(proto):
            assert (parent / (destination.name + ".data")).is_file()
            raise EncodeError("interrupted after external write")

        monkeypatch.setattr(onnx.ModelProto, "SerializeToString", fail_after_external_write)
        with pytest.raises(ONNXSaveError):
            save_onnx(model, destination, threshold_size=0)
        assert serialize(model) == original
        assert set(tmp_path.rglob("*")) == before


# ============================================================================
# cleanup_onnx tests
# ============================================================================


class TestCleanupOnnx:
    """Tests for cleanup_onnx."""

    @pytest.mark.parametrize("suffix", [".onnx", ".pb"])
    def test_retire_only_weights_exclusive_to_previous_graph(self, tmp_path, suffix):
        live = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), live, threshold_size=0)
        first = live.read_bytes()
        retired = tmp_path / "previous.onnx"
        retired.write_bytes(first)
        neighbor = tmp_path / f"neighbor{suffix}"
        neighbor.write_bytes(first)
        expected = load_onnx(neighbor)
        (initial,) = get_external_data_files(live)
        save_onnx(_make_model_with_two_initializers(), live, threshold_size=0)
        replacement = load_onnx(live)
        (current,) = get_external_data_files(live)
        assert current != initial

        assert cleanup_onnx(retired) == [retired]
        assert load_onnx(neighbor) == expected
        assert tmp_path / initial in cleanup_onnx(neighbor)
        assert not (tmp_path / initial).exists()
        assert load_onnx(live) == replacement
        assert (tmp_path / current).is_file()

    def test_cleanup_inline_model(self, tmp_path: Path) -> None:
        """Cleaning up an inline model deletes just the .onnx file."""
        model = _make_tiny_model()
        model_path = tmp_path / "inline.onnx"
        onnx.save(model, str(model_path))

        deleted = cleanup_onnx(model_path)

        assert not model_path.exists()
        assert model_path in deleted
        assert len(deleted) == 1

    def test_cleanup_external_data(self, tmp_path: Path) -> None:
        """Cleaning up a model with external data deletes both files."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "ext.onnx"
        save_onnx(model, model_path, threshold_size=0)

        data_path = tmp_path / "ext.onnx.data"
        assert data_path.exists(), "Precondition: data file should exist"

        deleted = cleanup_onnx(model_path)

        assert not model_path.exists()
        assert not data_path.exists()
        assert model_path in deleted
        assert data_path in deleted
        assert len(deleted) == 2

    def test_file_not_found(self) -> None:
        """FileNotFoundError for a path that does not exist."""
        with pytest.raises(FileNotFoundError, match="ONNX model not found"):
            cleanup_onnx("/nonexistent/path/model.onnx")

    def test_cleanup_custom_location(self, tmp_path: Path) -> None:
        """Cleanup discovers and deletes custom-named external data files."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "custom_loc.onnx"
        save_onnx(model, model_path, threshold_size=0, location="weights.bin")

        custom_data = tmp_path / "weights.bin"
        assert custom_data.exists(), "Precondition: custom data file should exist"

        deleted = cleanup_onnx(model_path)

        assert not model_path.exists()
        assert not custom_data.exists()
        assert model_path in deleted
        assert custom_data in deleted
        assert len(deleted) == 2

    def test_cleanup_multiple_external_files(self, tmp_path: Path) -> None:
        """Cleanup handles models with tensors pointing to multiple data files.

        Manually crafts external_data entries pointing to separate files
        to simulate a model with scattered external data.
        """
        model = _make_model_with_two_initializers()
        model_path = tmp_path / "multi.onnx"

        # Save with external data first (all tensors in one file)
        save_onnx(model, model_path, threshold_size=0)

        # Now load graph-only and manually rewrite external_data locations
        # to simulate per-tensor files (scattered data)
        graph_only = onnx.load(str(model_path), load_external_data=False)

        # Read the original single data file content to split
        orig_data = (tmp_path / "multi.onnx.data").read_bytes()

        # Clear existing external data entries and reassign per-tensor
        offset = 0
        data_files = {}
        for tensor in _get_all_tensors(graph_only):
            if not uses_external_data(tensor):
                continue
            # Determine tensor byte length from external_data metadata
            tensor_len = 0
            for entry in tensor.external_data:
                if entry.key == "length":
                    tensor_len = int(entry.value)
            if tensor_len == 0:
                # fallback: compute from shape
                dims = [d.dim_value for d in tensor.type.tensor_type.shape.dim]
                tensor_len = int(np.prod(dims)) * 4

            fname = f"{tensor.name}.bin"
            data_files[fname] = orig_data[offset : offset + tensor_len]
            offset += tensor_len

            # Rewrite external_data entries
            del tensor.external_data[:]
            tensor.external_data.add(key="location", value=fname)
            tensor.external_data.add(key="offset", value="0")
            tensor.external_data.add(key="length", value=str(tensor_len))

        # Delete the original single-file data and .onnx, write new artifacts
        (tmp_path / "multi.onnx.data").unlink()
        model_path.unlink()

        # Save the modified graph (no external data save -- just the proto)
        onnx.save_model(graph_only, str(model_path))

        # Write per-tensor data files
        for fname, content in data_files.items():
            (tmp_path / fname).write_bytes(content)

        # Verify preconditions
        for fname in data_files:
            assert (tmp_path / fname).exists()

        # Cleanup should discover and delete all per-tensor files
        deleted = cleanup_onnx(model_path)

        assert not model_path.exists()
        for fname in data_files:
            assert not (tmp_path / fname).exists(), f"{fname} should be deleted"
        # Model + N data files
        assert len(deleted) == 1 + len(data_files)

    def test_missing_data_file_does_not_crash(self, tmp_path: Path) -> None:
        """If the .data file is already gone, cleanup still succeeds."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "partial.onnx"
        save_onnx(model, model_path, threshold_size=0)

        # Manually delete the .data file before cleanup
        data_path = tmp_path / "partial.onnx.data"
        assert data_path.exists()
        data_path.unlink()

        # Should not raise
        deleted = cleanup_onnx(model_path)

        assert not model_path.exists()
        # Only the .onnx file was deleted (data was already gone)
        assert model_path in deleted
        assert data_path not in deleted


# ============================================================================
# Integration / round-trip tests
# ============================================================================


class TestRoundTrip:
    """Integration tests: load -> modify -> save -> verify."""

    def test_load_modify_save_verify_inline(self, tmp_path: Path) -> None:
        """Round-trip: load inline model, add a node, save, reload, verify."""
        model = _make_model_with_initializer()
        orig_path = tmp_path / "original.onnx"
        save_onnx(model, orig_path)

        # Load
        loaded = load_onnx(orig_path, validate=False)
        assert len(loaded.graph.node) == 1

        # Modify: append a Relu after the Add
        relu_node = helper.make_node("Relu", ["Y"], ["Z"])
        loaded.graph.node.append(relu_node)
        z_info = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [512])
        # Replace output
        del loaded.graph.output[:]
        loaded.graph.output.append(z_info)

        # Save modified
        modified_path = tmp_path / "modified.onnx"
        save_onnx(loaded, modified_path)

        # Reload and verify
        reloaded = load_onnx(modified_path, validate=False)
        assert len(reloaded.graph.node) == 2
        assert reloaded.graph.node[0].op_type == "Add"
        assert reloaded.graph.node[1].op_type == "Relu"
        assert reloaded.graph.output[0].name == "Z"

        # Verify weights survived the round trip
        orig_w = numpy_helper.to_array(model.graph.initializer[0])
        reloaded_w = numpy_helper.to_array(reloaded.graph.initializer[0])
        np.testing.assert_array_equal(orig_w, reloaded_w)

    def test_load_modify_save_verify_external(self, tmp_path: Path) -> None:
        """Round-trip with external data: load, modify, save, reload, verify."""
        model = _make_model_with_initializer()
        orig_dir = tmp_path / "orig"
        orig_dir.mkdir()
        orig_path = orig_dir / "model.onnx"
        save_onnx(model, orig_path, threshold_size=0)

        # Load with weights
        loaded = load_onnx(orig_path, validate=False)
        original_weight = numpy_helper.to_array(loaded.graph.initializer[0]).copy()

        # Modify: scale the weights by 2
        w = numpy_helper.to_array(loaded.graph.initializer[0])
        scaled = w * 2.0
        new_tensor = numpy_helper.from_array(scaled, name="W")
        del loaded.graph.initializer[:]
        loaded.graph.initializer.append(new_tensor)

        # Save to new directory with external data
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        out_path = out_dir / "model.onnx"
        save_onnx(loaded, out_path, threshold_size=0)

        # Reload and verify
        reloaded = load_onnx(out_path, validate=False)
        reloaded_w = numpy_helper.to_array(reloaded.graph.initializer[0])
        np.testing.assert_allclose(reloaded_w, original_weight * 2.0)

    def test_save_cleanup_leaves_no_artifacts(self, tmp_path: Path) -> None:
        """Save then cleanup should leave the directory empty."""
        model = _make_model_with_initializer()
        model_path = tmp_path / "ephemeral.onnx"
        save_onnx(model, model_path, threshold_size=0)

        # Directory should have model + data
        files_before = set(tmp_path.iterdir())
        assert len(files_before) == 2

        cleanup_onnx(model_path)

        files_after = set(tmp_path.iterdir())
        assert len(files_after) == 0, f"Leftover files: {files_after}"


# ============================================================================
# Constant verification
# ============================================================================


class TestConstants:
    """Verify module-level constants."""

    def test_threshold_is_100mib(self) -> None:
        assert EXTERNAL_DATA_THRESHOLD == 100 * 1024 * 1024


# ---------------------------------------------------------------------------
# Disk-full / failed-write handling (issue #259)
# ---------------------------------------------------------------------------


def _make_failing_save_model(errno_code: int):
    """Build a fake ``onnx.save_model`` that simulates a failed disk write.

    Mirrors the OS behaviour: ``open(path, "wb")`` truncates/creates the target
    first, then the write fails — leaving a partial artifact behind that the
    real code must clean up.
    """

    def _fake_save_model(_proto: object, f: str, **kwargs: object) -> None:
        from pathlib import Path as _Path

        _Path(f).write_bytes(b"")  # 0-byte partial file, like a truncated write
        location = kwargs.get("location")
        if isinstance(location, str):
            _Path(location).write_bytes(b"")
        raise OSError(errno_code, "simulated write failure")

    return _fake_save_model


class TestSaveOnnxDiskFull:
    """save_onnx surfaces a clear error and removes partial files on failure."""

    @pytest.mark.parametrize("external", [False, True])
    def test_failed_write_keeps_previous_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool
    ) -> None:
        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        monkeypatch.setattr(onnx, "save_model", _make_failing_save_model(errno.ENOSPC))
        with pytest.raises(ONNXSaveError) as failure:
            save_onnx(
                _make_model_with_two_initializers(),
                path,
                use_external_data=external,
                threshold_size=0,
            )
        assert failure.value.disk_full
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("fail", [False, True])
    def test_late_destination_link_is_never_followed_or_cleaned_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
    ) -> None:
        other = tmp_path / "other.onnx"
        save_onnx(_make_tiny_model(), other)
        before = other.read_bytes()
        path = tmp_path / "model.onnx"
        save = onnx.save_model

        def publish_link(model, destination):
            try:
                path.symlink_to(other)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                path.hardlink_to(other)
            if fail:
                raise OSError(errno.ENOSPC, "write failed")
            save(model, destination)

        monkeypatch.setattr(onnx, "save_model", publish_link)
        model = _make_model_with_initializer()
        if fail:
            with pytest.raises(ONNXSaveError):
                save_onnx(model, path)
            assert path.samefile(other)
        else:
            save_onnx(model, path)
            assert load_onnx(path) == model
        assert other.read_bytes() == before

    def test_changed_graph_staging_name_is_neither_published_nor_deleted(
        self, tmp_path, monkeypatch
    ):
        from pathlib import Path

        path = tmp_path / "model.onnx"
        save_onnx(_make_tiny_model(), path)
        before = path.read_bytes()
        other = tmp_path / "other.onnx"
        save_onnx(_make_model_with_initializer(), other)
        foreign = other.read_bytes()
        staged = []
        lstat = Path.lstat

        def substitute(candidate):
            if candidate.parent.name.startswith(".winml-save-") and not staged:
                staged.append(candidate)
                candidate.replace(tmp_path / "moved.onnx")
                other.replace(candidate)
            return lstat(candidate)

        monkeypatch.setattr(Path, "lstat", substitute)
        with pytest.raises(ONNXSaveError, match="Staged graph changed"):
            save_onnx(_make_model_with_two_initializers(), path)
        assert path.read_bytes() == before
        assert staged[0].read_bytes() == foreign

    @pytest.mark.parametrize("fail", [False, True])
    def test_graph_rename_follows_weight_writer_close(self, tmp_path, monkeypatch, fail):
        import os
        from pathlib import Path

        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        model = _make_model_with_two_initializers()
        original = model.SerializeToString()
        expected = [tensor.raw_data for tensor in model.graph.initializer]
        fdopen, replace = os.fdopen, Path.replace
        writers = []

        def capture(fd, mode):
            stream = fdopen(fd, mode)
            if stream.readable():
                writers.append(stream)
            return stream

        def rename(staged, destination):
            assert destination == path
            assert len(writers) == 1 and writers[0].closed
            if fail:
                raise PermissionError("graph in use")
            result = replace(staged, destination)
            loaded = load_onnx(destination)
            assert [tensor.raw_data for tensor in loaded.graph.initializer] == expected
            return result

        monkeypatch.setattr(os, "fdopen", capture)
        monkeypatch.setattr(Path, "replace", rename)
        if fail:
            with pytest.raises(ONNXSaveError, match="graph in use"):
                save_onnx(model, path, threshold_size=0)
            assert model.SerializeToString() == original
            assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
        else:
            save_onnx(model, path, threshold_size=0)

    @pytest.mark.parametrize("during_replace", [False, True])
    def test_missing_file_ids_do_not_hide_failed_saves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_replace: bool
    ) -> None:
        import os
        from pathlib import Path

        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        replace = Path.replace
        original_stat = Path.stat

        def without_file_id(target, **kwargs):
            result = original_stat(target, **kwargs)
            if target.suffix == path.suffix:
                return os.stat_result((result.st_mode, 0, *result[2:]))
            return result

        def fail_publication(sibling, destination):
            if destination == path:
                raise PermissionError(errno.EACCES, "graph in use")
            return replace(sibling, destination)

        def fail_serialization(model):
            raise EncodeError("serialization interrupted")

        monkeypatch.setattr(Path, "stat", without_file_id)
        if during_replace:
            monkeypatch.setattr(Path, "replace", fail_publication)
        else:
            monkeypatch.setattr(onnx.ModelProto, "SerializeToString", fail_serialization)
        error = "graph in use" if during_replace else "serialization interrupted"
        with pytest.raises(ONNXSaveError, match=error):
            save_onnx(_make_model_with_two_initializers(), path, threshold_size=0)
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("existing", [False, True])
    def test_interrupt_after_publication_keeps_new_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
    ) -> None:
        from pathlib import Path

        path = tmp_path / "model.onnx"
        if existing:
            save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        model = _make_model_with_two_initializers()
        expected = [numpy_helper.to_array(t).copy() for t in model.graph.initializer]

        replace = Path.replace

        def publish_then_interrupt(sibling, destination):
            result = replace(sibling, destination)
            if destination == path:
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", publish_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            save_onnx(model, path, threshold_size=0)

        (published,) = get_external_data_files(path)
        assert set(tmp_path.iterdir()) == {
            path,
            path.with_suffix(".onnx.data"),
            tmp_path / published,
        }
        if existing:
            assert published != path.name + ".data"
        assert load_onnx(path, load_weights=False) == model
        saved = load_onnx(path)
        for tensor, values in zip(saved.graph.initializer, expected, strict=True):
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), values)

    @pytest.mark.parametrize("read_failure", [False, True])
    def test_interrupted_save_preserves_published_files_even_if_tensor_recovery_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_failure: bool
    ) -> None:
        import os

        path = tmp_path / "model.onnx"
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        model = _make_model_with_two_initializers()
        snapshot = model.SerializeToString()

        def interrupt(proto):
            assert all(not t.HasField("raw_data") for t in proto.graph.initializer)
            raise KeyboardInterrupt

        def fail_read(*args, **kwargs):
            raise PermissionError("cannot recover raw bytes")

        fdopen = os.fdopen

        def open_handle(fd, mode):
            stream = fdopen(fd, mode)
            if read_failure and stream.readable():
                patch.setattr(stream, "read", fail_read)
            return stream

        with monkeypatch.context() as patch:
            patch.setattr(os, "fdopen", open_handle)
            patch.setattr(onnx.ModelProto, "SerializeToString", interrupt)
            with pytest.raises(KeyboardInterrupt) as interrupted:
                save_onnx(model, path, threshold_size=0)
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
        if read_failure:
            assert "cannot recover raw bytes" in str(interrupted.value.__notes__)
        else:
            assert model.SerializeToString() == snapshot

    def test_inline_disk_full_raises_clear_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _make_tiny_model()
        model_path = tmp_path / "out.onnx"
        monkeypatch.setattr(onnx, "save_model", _make_failing_save_model(errno.ENOSPC))

        with pytest.raises(ONNXSaveError) as exc_info:
            save_onnx(model, model_path, use_external_data=False)

        err = exc_info.value
        assert err.disk_full is True
        assert isinstance(err, OSError)  # backward-compatible with except OSError
        assert err.errno == errno.ENOSPC  # preserved for callers inspecting e.errno
        assert "disk space" in str(err).lower()
        # The truncated 0-byte file must not be left behind for a later stage.
        assert not model_path.exists()

    def test_external_disk_full_raises_and_cleans_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _make_model_with_initializer()
        model_path = tmp_path / "out.onnx"
        sidecar = tmp_path / "out.onnx.data"
        monkeypatch.setattr(onnx, "save_model", _make_failing_save_model(errno.ENOSPC))

        with pytest.raises(ONNXSaveError) as exc_info:
            save_onnx(model, model_path, threshold_size=0)  # force external data

        assert exc_info.value.disk_full is True
        assert exc_info.value.errno == errno.ENOSPC
        assert "disk space" in str(exc_info.value).lower()
        assert not model_path.exists()
        assert not sidecar.exists()

    def test_non_enospc_oserror_raises_generic_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _make_tiny_model()
        model_path = tmp_path / "out.onnx"
        monkeypatch.setattr(onnx, "save_model", _make_failing_save_model(errno.EACCES))

        with pytest.raises(ONNXSaveError) as exc_info:
            save_onnx(model, model_path, use_external_data=False)

        err = exc_info.value
        assert err.disk_full is False
        assert err.errno == errno.EACCES  # non-disk-full errno is preserved too
        assert "Failed to write ONNX model" in str(err)
        assert not model_path.exists()


def _permissions(target: Path, *options: str) -> bytes | tuple[int, int, int]:
    import os
    import stat

    if os.name == "nt":
        import subprocess
        from pathlib import Path

        tool = Path(os.environ["SYSTEMROOT"]) / "System32" / "icacls.exe"
        acl = subprocess.check_output([tool, target, *options])  # noqa: S603
        return b" ".join(acl.replace(os.fsencode(target), b"").split())
    info = target.stat()
    return info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)


def _restrict_test_file(target: Path) -> None:
    # Some Windows runners already create private test directories without
    # inherited entries. Add an explicit deny for anonymous access to make
    # the two test policies distinct without granting anyone access.
    _permissions(target, "/inheritance:d")
    _permissions(target, "/deny", "*S-1-5-7:(R)")


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("private_source", [False, True])
def test_existing_copy_keeps_stricter_access(tmp_path, external, private_source):
    import os

    src, dst = tmp_path / "source.onnx", tmp_path / "destination.onnx"
    save_onnx(_make_model_with_initializer(), src, threshold_size=0)
    save_onnx(_make_model_with_two_initializers(), dst, threshold_size=0)
    protected, other = (src, dst) if private_source else (dst, src)
    if external:
        protected, other = protected.with_suffix(".onnx.data"), other.with_suffix(".onnx.data")
    if os.name == "nt":
        _restrict_test_file(protected)
    else:
        protected.chmod(0o600)
        other.chmod(0o644)
    expected = _permissions(protected)
    assert expected != _permissions(other)
    if os.name == "nt":
        # Differing Windows DACLs cannot be safely ordered by mode bits.
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        with pytest.raises(ONNXSaveError, match="Incompatible copy permissions"):
            copy_onnx_model(src, dst)
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
        return
    copy_onnx_model(src, dst)
    target = tmp_path / get_external_data_files(dst)[0] if external else dst
    assert _permissions(target) == expected
    assert load_onnx(dst) == load_onnx(src)


def test_inline_edits_cannot_discard_weight_permissions(tmp_path):
    import os

    path = tmp_path / "model.onnx"
    model = _make_model_with_initializer()
    data = model.graph.initializer[0].raw_data
    save_onnx(model, path, threshold_size=0)
    weights = path.with_suffix(".onnx.data")
    if os.name == "nt":
        _restrict_test_file(weights)
    else:
        path.chmod(0o644)
        weights.chmod(0o600)
    assert _permissions(path) != _permissions(weights)
    original = path.read_bytes(), weights.read_bytes()
    model.graph.initializer[0].raw_data = data
    with pytest.raises(ONNXSaveError, match="different access controls"):
        save_onnx(model, path)
    assert (path.read_bytes(), weights.read_bytes()) == original


def test_external_write_rejects_incompatible_weight_permissions(tmp_path):
    import os

    path = tmp_path / "model.onnx"
    onnx.save_model(
        _make_model_with_two_initializers(),
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=False,
        size_threshold=0,
    )
    first, second = (tmp_path / name for name in get_external_data_files(path))
    if os.name == "nt":
        _restrict_test_file(first)
    else:
        first.chmod(0o600)
        second.chmod(0o644)
    assert _permissions(first) != _permissions(second)
    original = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ONNXSaveError, match="Incompatible published weight permissions"):
        save_onnx(_make_model_with_initializer(), path, threshold_size=0)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("explicit", [False, True])
def test_new_sidecar_inherits_active_generation_permissions(tmp_path, explicit):
    import os

    path = tmp_path / "model.onnx"
    save_onnx(_make_model_with_initializer(), path, threshold_size=0)
    stale = path.with_suffix(".onnx.data")
    save_onnx(_make_model_with_two_initializers(), path, threshold_size=0)
    active = tmp_path / get_external_data_files(path)[0]
    assert active != stale

    if os.name == "nt":
        _restrict_test_file(active)
    else:
        stale.chmod(0o644)
        active.chmod(0o600)
    assert _permissions(active) != _permissions(stale)
    expected = _permissions(active)
    location = "custom.bin" if explicit else None
    save_onnx(_make_model_with_initializer(), path, threshold_size=0, location=location)
    current = tmp_path / get_external_data_files(path)[0]
    assert current not in {active, stale}
    assert _permissions(current) == expected


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_graph_publication_preserves_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom: bool, external: bool
) -> None:
    import os

    path = tmp_path / "model.onnx"
    sidecar = path.with_suffix(".onnx.data")
    save_onnx(_make_model_with_initializer(), path, use_external_data=external, threshold_size=0)

    reference = tmp_path / "reference"
    reference.touch()
    assert _permissions(path) == _permissions(reference)
    if os.name == "nt":
        # Graph and sidecar need independent access rules.
        if custom:
            _restrict_test_file(sidecar if external else path)
    else:
        if custom:
            path.chmod(0o640)
            if external:
                sidecar.chmod(0o600)

    original = _permissions(path)
    weights = _permissions(sidecar) if external else None
    save = onnx.save_model

    old_weights = sidecar.read_bytes() if external else None

    def inspect_staged(model, graph):
        assert graph.path != path
        assert _permissions(graph.path) == original
        if external:
            assert sidecar.read_bytes() == old_weights
            (candidate,) = tmp_path.glob("model.onnx.*.data")
            assert _permissions(candidate) == weights
        save(model, graph)

    monkeypatch.setattr(onnx, "save_model", inspect_staged)
    updated = _make_model_with_two_initializers()
    expected = [numpy_helper.to_array(t).copy() for t in updated.graph.initializer]
    save_onnx(updated, path, use_external_data=external, threshold_size=0)
    saved = load_onnx(path)
    for tensor, values in zip(saved.graph.initializer, expected, strict=True):
        np.testing.assert_array_equal(numpy_helper.to_array(tensor), values)
    assert _permissions(path) == original
    if external:
        (published,) = get_external_data_files(path)
        assert published != sidecar.name
        assert _permissions(tmp_path / published) == weights
        assert _permissions(sidecar) == weights
    else:
        assert saved == updated


def test_sidecar_permission_failure_restores_original(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    save_onnx(_make_model_with_initializer(), path, threshold_size=0)
    before = {entry: entry.read_bytes() for entry in tmp_path.iterdir()}

    def deny(previous, candidate, original):
        assert previous == path.with_suffix(".onnx.data")
        assert candidate != previous
        raise PermissionError("cannot preserve permissions")

    with monkeypatch.context() as patch:
        patch.setattr("winml.modelkit.onnx.persistence._create_replacement", deny)
        with pytest.raises(ONNXSaveError, match="cannot preserve permissions"):
            save_onnx(_make_model_with_two_initializers(), path, threshold_size=0)
    assert {entry: entry.read_bytes() for entry in tmp_path.iterdir()} == before

    # An inline retry must not leave an empty generation or remove the old one.
    save_onnx(_make_model_with_initializer((2,)), path, threshold_size=0)
    assert set(tmp_path.iterdir()) == set(before)
    assert not get_external_data_files(path)
