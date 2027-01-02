# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for FusionRMSNorm: decomposed RMSNorm -> LpNormalization fusion.

Validates that the fusion correctly detects the backward pattern:
    Mul(weight) <- Div(root, sqrt) <- Sqrt <- Add(eps) <- ReduceMean <- Pow(2) <- root

And replaces it with:
    root -> Pad -> LpNormalization(p=2, axis=-1) -> Slice -> Mul(weight * sqrt(N))
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers.onnx_model import OnnxModel

from winml.modelkit.optim.fusions import FusionRMSNorm
from winml.modelkit.optim.pipes import ORTFusionPipe, ORTFusionPipeConfig


# =============================================================================
# Helpers
# =============================================================================


def _make_rmsnorm_model(
    hidden_size: int = 64,
    weight_value: np.ndarray | None = None,
    seq_len: int = 8,
    batch_size: int = 1,
) -> onnx.ModelProto:
    """Create ONNX model with a single RMSNorm pattern.

    Graph: input -> Pow(2) -> ReduceMean -> Add(eps) -> Sqrt
                                                          -> Div(input, sqrt) -> Mul(weight)
    """
    if weight_value is None:
        rng = np.random.RandomState(42)
        weight_value = rng.randn(hidden_size).astype(np.float32)

    x_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [batch_size, seq_len, hidden_size]
    )
    y_info = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [batch_size, seq_len, hidden_size]
    )

    pow_exp = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "pow_exp")
    epsilon = numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "epsilon")
    weight = numpy_helper.from_array(weight_value, "weight")

    pow_node = helper.make_node("Pow", ["input", "pow_exp"], ["pow_out"])
    reduce_mean = helper.make_node("ReduceMean", ["pow_out"], ["mean_out"], axes=[-1], keepdims=1)
    add_eps = helper.make_node("Add", ["mean_out", "epsilon"], ["add_out"])
    sqrt_node = helper.make_node("Sqrt", ["add_out"], ["sqrt_out"])
    div_node = helper.make_node("Div", ["input", "sqrt_out"], ["div_out"])
    mul_weight = helper.make_node("Mul", ["div_out", "weight"], ["output"])

    graph = helper.make_graph(
        [pow_node, reduce_mean, add_eps, sqrt_node, div_node, mul_weight],
        "rmsnorm_test",
        [x_info],
        [y_info],
        initializer=[pow_exp, epsilon, weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_multi_rmsnorm_model(
    num_layers: int = 3,
    hidden_size: int = 64,
) -> onnx.ModelProto:
    """Create ONNX model with multiple sequential RMSNorm patterns.

    Each layer: prev_output -> Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul -> next
    """
    rng = np.random.RandomState(42)

    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, hidden_size])

    nodes = []
    initializers = []
    prev_output = "input"

    for i in range(num_layers):
        prefix = f"layer{i}_"
        weight_val = rng.randn(hidden_size).astype(np.float32)
        out_name = f"{prefix}output"

        pow_exp = numpy_helper.from_array(np.array(2.0, dtype=np.float32), f"{prefix}pow_exp")
        epsilon = numpy_helper.from_array(np.array(1e-6, dtype=np.float32), f"{prefix}epsilon")
        weight = numpy_helper.from_array(weight_val, f"{prefix}weight")
        initializers.extend([pow_exp, epsilon, weight])

        pow_node = helper.make_node("Pow", [prev_output, f"{prefix}pow_exp"], [f"{prefix}pow_out"])
        reduce_mean = helper.make_node(
            "ReduceMean",
            [f"{prefix}pow_out"],
            [f"{prefix}mean_out"],
            axes=[-1],
            keepdims=1,
        )
        add_eps = helper.make_node(
            "Add", [f"{prefix}mean_out", f"{prefix}epsilon"], [f"{prefix}add_out"]
        )
        sqrt_node = helper.make_node("Sqrt", [f"{prefix}add_out"], [f"{prefix}sqrt_out"])
        div_node = helper.make_node("Div", [prev_output, f"{prefix}sqrt_out"], [f"{prefix}div_out"])
        mul_weight = helper.make_node("Mul", [f"{prefix}div_out", f"{prefix}weight"], [out_name])
        nodes.extend([pow_node, reduce_mean, add_eps, sqrt_node, div_node, mul_weight])
        prev_output = out_name

    y_info = helper.make_tensor_value_info(prev_output, TensorProto.FLOAT, [1, 8, hidden_size])

    graph = helper.make_graph(
        nodes, "multi_rmsnorm_test", [x_info], [y_info], initializer=initializers
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _apply_fusion(model: onnx.ModelProto) -> onnx.ModelProto:
    """Apply FusionRMSNorm and return the resulting model."""
    onnx_model = OnnxModel(model)
    FusionRMSNorm(onnx_model).apply()
    return onnx_model.model


def _get_op_types(model: onnx.ModelProto) -> set[str]:
    """Get set of all op types in model graph."""
    return {node.op_type for node in model.graph.node}


def _count_op(model: onnx.ModelProto, op_type: str) -> int:
    """Count nodes of a specific op type."""
    return sum(1 for n in model.graph.node if n.op_type == op_type)


def _run_inference(model: onnx.ModelProto, inputs: dict[str, np.ndarray]):
    """Run ONNX inference and return outputs as dict."""
    model_bytes = model.SerializeToString()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
    )
    output_names = [o.name for o in sess.get_outputs()]
    results = sess.run(output_names, inputs)
    return dict(zip(output_names, results, strict=False))


def _apply_and_compare(
    model: onnx.ModelProto, overrides: dict[str, np.ndarray] | None = None
) -> onnx.ModelProto:
    """Compare the optimized graph with the original on the same nonzero input."""
    onnx.checker.check_model(model, full_check=True)
    feeds = {}
    if model.graph.input:
        x = model.graph.input[0]
        shape = tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
        feeds[x.name] = np.random.default_rng(42).uniform(0.25, 2, shape).astype(np.float32)
    feeds.update(overrides or {})
    expected = _run_inference(model, feeds)

    result = _apply_fusion(model)
    onnx.checker.check_model(result, full_check=True)
    actual = _run_inference(result, feeds)
    for name, reference in expected.items():
        np.testing.assert_allclose(actual[name], reference, rtol=1e-4, atol=1e-5)
    return result


def _assert_no_fusion(
    model: onnx.ModelProto, overrides: dict[str, np.ndarray] | None = None
) -> None:
    result = _apply_and_compare(model, overrides)
    assert not OnnxModel(result).get_nodes_by_op_type("LpNormalization")


# =============================================================================
# Tests
# =============================================================================


class TestFusionRMSNormBasic:
    """Basic fusion matching and replacement tests."""

    @pytest.mark.parametrize("upstream_sqrt", [False, True])
    def test_small_inputs_retain_epsilon(self, upstream_sqrt):
        model = _make_rmsnorm_model()
        graph = model.graph
        x, y = graph.input[0], graph.output[0]
        epsilon = numpy_helper.to_array(graph.initializer[1])
        if upstream_sqrt:
            root = f"{x.name}_root"
            graph.node[0].input[0] = graph.node[-2].input[0] = root
            graph.node.insert(0, helper.make_node("Sqrt", [x.name], [root]))
            graph.value_info.append(x)
            graph.value_info[-1].name = root
        shape = tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
        feeds = {x.name: np.full(shape, epsilon if upstream_sqrt else np.sqrt(epsilon), np.float32)}
        expected = _run_inference(model, feeds)[y.name]
        result = ORTFusionPipe().process(model, ORTFusionPipeConfig(fuse_rmsnorm=True))
        onnx.checker.check_model(result, full_check=True)
        assert _count_op(result, "LpNormalization") == 1
        np.testing.assert_allclose(
            _run_inference(result, feeds)[y.name], expected, rtol=1e-4, atol=1e-5
        )

    def test_pad_requires_opset_eleven(self):
        model = _make_rmsnorm_model()
        model.opset_import[0].version = 10
        _assert_no_fusion(model)

    def test_model_with_only_a_custom_opset(self):
        domain = "test.functions"
        function = helper.make_function(
            domain,
            "PassThrough",
            ["X"],
            ["Y"],
            [helper.make_node("Identity", ["X"], ["Y"])],
            [helper.make_opsetid("", 17)],
        )
        x, y = (helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ("x", "y"))
        op = helper.make_node(function.name, [x.name], [y.name], domain=domain)
        model = helper.make_model(
            helper.make_graph([op], function.name, [x], [y]),
            opset_imports=[helper.make_opsetid(domain, 1)],
            functions=[function],
        )
        _assert_no_fusion(model)

    def test_unrelated_sparse_initializer(self):
        model = _make_rmsnorm_model()
        graph = model.graph
        values = numpy_helper.from_array(np.arange(1, 3, dtype=np.float32), name="sparse")
        indices = numpy_helper.from_array(np.arange(0, 4, 2, dtype=np.int64))
        graph.sparse_initializer.append(helper.make_sparse_tensor(values, indices, [4]))
        graph.node.append(helper.make_node("Identity", [values.name], ["copy"]))
        graph.output.append(helper.make_tensor_value_info("copy", TensorProto.FLOAT, [4]))
        onnx.checker.check_model(model)
        original = model.SerializeToString()
        assert _apply_fusion(model).SerializeToString() == original

    @pytest.mark.parametrize("opset", [17, 18])
    def test_positive_last_axis_and_default_keepdims(self, opset):
        model = _make_rmsnorm_model()
        _, reduction, add, _, _, mul = model.graph.node
        del reduction.attribute[:]
        reduction.attribute.append(helper.make_attribute("axes", [2]))
        for node in (add, mul):
            node.input.reverse()

        result = _apply_and_compare(onnx.version_converter.convert_version(model, opset))

        assert "LpNormalization" in _get_op_types(result)

    def test_basic_rmsnorm_fusion(self):
        """Verify LpNormalization is created and old RMSNorm nodes removed."""
        model = _make_rmsnorm_model(hidden_size=64)
        original_ops = _get_op_types(model)
        assert "Pow" in original_ops
        assert "ReduceMean" in original_ops
        assert "Sqrt" in original_ops
        assert "Div" in original_ops

        result = _apply_fusion(model)
        result_ops = _get_op_types(result)

        # LpNormalization must exist
        assert "LpNormalization" in result_ops
        # New Mul for adjusted weight must exist
        assert "Mul" in result_ops

        # Old decomposed nodes must be gone
        assert "Pow" not in result_ops
        assert "ReduceMean" not in result_ops
        assert "Sqrt" not in result_ops
        assert "Div" not in result_ops

    def test_lpnorm_attributes(self):
        """Verify LpNormalization node has correct p=2, axis=-1 attributes."""
        model = _make_rmsnorm_model(hidden_size=32)
        result = _apply_fusion(model)

        lp_nodes = [n for n in result.graph.node if n.op_type == "LpNormalization"]
        assert len(lp_nodes) == 1

        lp_node = lp_nodes[0]
        attrs = {a.name: a for a in lp_node.attribute}
        assert attrs["p"].i == 2
        assert attrs["axis"].i == -1


class TestWeightAdjustment:
    """Tests for weight scaling by sqrt(hidden_size)."""

    @pytest.mark.parametrize(
        ("consumer", "index"), [("LpNormalization", 0), ("Slice", 0), ("Mul", 0), ("Mul", 1)]
    )
    def test_generated_value_name_already_in_use(self, consumer, index):
        def input_name(model):
            return next(n.input[index] for n in model.graph.node if n.op_type == consumer)

        occupied = input_name(_apply_fusion(_make_rmsnorm_model()))
        model = _make_rmsnorm_model()
        model.graph.node[-1].output[0] = occupied
        model.graph.output[0].name = occupied

        result = _apply_and_compare(model)

        assert _count_op(result, "LpNormalization") == 1
        assert input_name(result) == f"{occupied}_1"

    @pytest.mark.parametrize("other_consumer", [False, True])
    def test_fusion_preserves_exported_constant(self, other_consumer):
        model = _make_rmsnorm_model()
        graph = model.graph
        epsilon = graph.initializer.pop(1)
        graph.node.insert(0, helper.make_node("Constant", [], [epsilon.name], value=epsilon))
        graph.output.append(
            helper.make_tensor_value_info(epsilon.name, epsilon.data_type, epsilon.dims)
        )
        if other_consumer:
            copy = helper.make_tensor_value_info("copy", epsilon.data_type, epsilon.dims)
            graph.node.append(helper.make_node("Identity", [epsilon.name], [copy.name]))
            graph.output.append(copy)

        result = _apply_and_compare(model)

        assert _count_op(result, "LpNormalization") == 1
        assert _count_op(result, "Constant") == 1

    @pytest.mark.parametrize("near_one", [False, True])
    def test_weight_adjustment(self, near_one):
        """Verify weight is multiplied by sqrt(hidden_size)."""
        hidden_size = 16
        original_weight = np.arange(1, hidden_size + 1, dtype=np.float32)
        if near_one:
            original_weight = 1 + original_weight * np.finfo(original_weight.dtype).eps
        model = _make_rmsnorm_model(hidden_size=hidden_size, weight_value=original_weight)
        result = _apply_fusion(model)

        # Find the adjusted weight initializer
        adjusted_inits = [
            init for init in result.graph.initializer if "l2norm_adjusted" in init.name
        ]
        assert len(adjusted_inits) == 1

        adjusted_weight = numpy_helper.to_array(adjusted_inits[0])
        expected = original_weight * np.sqrt(hidden_size).astype(np.float32)
        np.testing.assert_array_equal(adjusted_weight, expected)

    def test_all_ones_weight_collapses(self):
        """When weight is all 1.0, verify collapse to scalar [sqrt(N)]."""
        hidden_size = 32
        ones_weight = np.ones(hidden_size, dtype=np.float32)
        model = _make_rmsnorm_model(hidden_size=hidden_size, weight_value=ones_weight)
        result = _apply_fusion(model)

        adjusted_inits = [
            init for init in result.graph.initializer if "l2norm_adjusted" in init.name
        ]
        assert len(adjusted_inits) == 1

        adjusted_weight = numpy_helper.to_array(adjusted_inits[0])
        # Should be scalar array [sqrt(N)]
        assert adjusted_weight.shape == (1,)
        expected_scalar = np.sqrt(hidden_size).astype(np.float32)
        np.testing.assert_allclose(adjusted_weight, [expected_scalar], rtol=1e-6)


class TestNoMatch:
    """Tests for patterns that should NOT trigger fusion."""

    @pytest.mark.parametrize(
        "epsilon", [np.finfo(np.float32).smallest_subnormal, np.finfo(np.float32).tiny]
    )
    def test_fp32_offset_boundary(self, epsilon):
        width = 2
        model = _make_rmsnorm_model(
            hidden_size=width, seq_len=1, weight_value=np.ones(width, dtype=np.float32)
        )
        offset = model.graph.initializer[1]
        offset.CopyFrom(numpy_helper.from_array(np.asarray(epsilon), offset.name))
        x = model.graph.input[0]
        data = np.zeros(tuple(d.dim_value for d in x.type.tensor_type.shape.dim), np.float32)
        data[..., 0] = np.sqrt(epsilon)
        result = _apply_and_compare(model, {x.name: data})
        assert _count_op(result, "LpNormalization") == int(epsilon >= np.finfo(np.float32).tiny)

    def test_fp16_rounding_with_finite_adjusted_scale(self):
        from onnx.reference import ReferenceEvaluator

        width = 4096
        weights = np.full(width, np.sqrt(width), np.float32)
        model = _make_rmsnorm_model(hidden_size=width, seq_len=1, weight_value=weights)
        graph = model.graph
        x = graph.input[0]
        for value in (x, graph.output[0]):
            value.type.tensor_type.elem_type = TensorProto.FLOAT16
        exponent, epsilon, scale = graph.initializer
        for tensor in (exponent, scale):
            tensor.CopyFrom(
                numpy_helper.from_array(
                    numpy_helper.to_array(tensor).astype(np.float16), tensor.name
                )
            )
        epsilon.CopyFrom(numpy_helper.from_array(np.asarray(8e-5, np.float16), epsilon.name))
        shape = tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
        feeds = {x.name: np.full(shape, np.finfo(np.float16).smallest_subnormal, np.float16)}
        # The CPU provider can promote intermediates. Compare per-operator FP16 rounding.
        expected = ReferenceEvaluator(model).run(None, feeds)[0]
        result = _apply_fusion(model)
        np.testing.assert_array_equal(ReferenceEvaluator(result).run(None, feeds)[0], expected)
        assert _count_op(result, "LpNormalization") == 0

    @pytest.mark.parametrize(
        "elem_type", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16]
    )
    def test_unsafe_scale_or_unsupported_type(self, elem_type):
        model = _make_rmsnorm_model()
        graph = model.graph
        x = graph.input[0]
        dtype = helper.tensor_dtype_to_np_dtype(elem_type)
        for value in (x, graph.output[0]):
            value.type.tensor_type.elem_type = elem_type
        for tensor in graph.initializer:
            data = numpy_helper.to_array(tensor).astype(dtype)
            if data.ndim and elem_type != TensorProto.BFLOAT16:
                data.fill(np.finfo(dtype).max / 2)
            tensor.CopyFrom(numpy_helper.from_array(data, tensor.name))
        if elem_type == TensorProto.BFLOAT16:
            # The CPU provider cannot execute this type. Check the ONNX schema instead.
            onnx.checker.check_model(model, full_check=True)
            onnx.checker.check_model(_apply_fusion(model), full_check=True)
        else:
            shape = tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
            _assert_no_fusion(model, {x.name: np.ones(shape, dtype)})

    @pytest.mark.parametrize("name", ["epsilon", "axes"])
    def test_unloaded_external_constant(self, name, tmp_path):
        model = _make_rmsnorm_model()
        if name == "axes":
            model.opset_import[0].version = 18
            reduction = model.graph.node[1]
            del reduction.attribute[:]
            reduction.input.append(name)
            model.graph.initializer.append(
                numpy_helper.from_array(np.asarray([-1], np.int64), name)
            )
        tensor = next(t for t in model.graph.initializer if t.name == name)
        onnx.external_data_helper.set_external_data(tensor, location=f"{name}.data")
        path = tmp_path / "model.onnx"
        onnx.save_model(model, path)
        onnx.checker.check_model(onnx.load(path), full_check=True)
        unloaded = onnx.load(path, load_external_data=False)
        original = unloaded.SerializeToString()
        assert _apply_fusion(unloaded).SerializeToString() == original

    def test_custom_constant_retains_its_initializer(self):
        model = _make_rmsnorm_model()
        graph = model.graph
        domain = "test.functions"
        model.opset_import.append(helper.make_opsetid(domain, 1))
        model.functions.append(
            helper.make_function(
                domain,
                "Constant",
                ["X"],
                ["Y"],
                [helper.make_node("Identity", ["X"], ["Y"])],
                [model.opset_import[0]],
                attributes=["value"],
            )
        )
        seed = numpy_helper.from_array(np.arange(8, dtype=np.float32), "seed")
        graph.initializer.append(seed)
        graph.node.append(
            helper.make_node("Constant", [seed.name], ["copy"], domain=domain, value=seed)
        )
        graph.output.append(helper.make_tensor_value_info("copy", seed.data_type, seed.dims))
        _apply_and_compare(model)

    @pytest.mark.parametrize("as_default", [False, True])
    def test_constant_or_initializer_root(self, as_default):
        model = _make_rmsnorm_model()
        graph = model.graph
        x = graph.input[0]
        shape = tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
        epsilon = numpy_helper.to_array(graph.initializer[1])
        values = np.random.default_rng(73).normal(0, np.sqrt(epsilon), shape).astype(np.float32)
        tensor = numpy_helper.from_array(values, x.name)
        if as_default:
            graph.initializer.append(tensor)
            _assert_no_fusion(model, {x.name: values})
        else:
            graph.node.insert(0, helper.make_node("Constant", [], [x.name], value=tensor))
            graph.value_info.append(x)
            del graph.input[:]
            _assert_no_fusion(model)

    def test_custom_domain_pow_has_its_own_signature(self):
        model = _make_rmsnorm_model()
        power = model.graph.node[0]
        power.domain = "test.functions"
        del power.input[1]
        model.opset_import.append(helper.make_opsetid(power.domain, 1))
        model.functions.append(
            helper.make_function(
                power.domain,
                power.op_type,
                ["X"],
                ["Y"],
                [helper.make_node("Mul", ["X", "X"], ["Y"])],
                [model.opset_import[0]],
            )
        )
        _assert_no_fusion(model)

    def test_custom_domain_constant_is_not_a_known_epsilon(self):
        model = _make_rmsnorm_model()
        graph = model.graph
        epsilon = graph.initializer[1]
        domain = "test.functions"
        graph.node.insert(
            0, helper.make_node("Constant", [], [epsilon.name], domain=domain, value=epsilon)
        )
        model.opset_import.append(helper.make_opsetid(domain, 1))
        model.functions.append(
            helper.make_function(
                domain,
                "Constant",
                [],
                ["Y"],
                [helper.make_node("Constant", [], ["Y"], value=graph.initializer[0])],
                [model.opset_import[0]],
                attributes=["value"],
            )
        )
        del graph.initializer[1]
        _assert_no_fusion(model)

    @pytest.mark.parametrize("layers", [1, 2])
    def test_intermediate_graph_output(self, layers):
        model = _make_multi_rmsnorm_model(num_layers=layers)
        graph = model.graph
        graph.output.append(graph.input[0])
        graph.output[-1].name = graph.node[-2].output[0]
        assert _count_op(_apply_and_compare(model), "LpNormalization") == layers - 1

    @pytest.mark.parametrize("shadow", [False, True])
    def test_outer_pattern_with_nested_constant(self, shadow):
        model = _make_rmsnorm_model()
        graph = model.graph
        epsilon = graph.initializer[1]
        name = epsilon.name if shadow else "local"
        constant = helper.make_node("Constant", [], [name], value=epsilon)
        if shadow:
            epsilon.CopyFrom(numpy_helper.from_array(np.asarray(1, np.float32), epsilon.name))
        value = helper.make_tensor_value_info("value", TensorProto.FLOAT, [])
        identity = helper.make_node("Identity", [name], [value.name])
        branch = helper.make_graph([constant, identity], "branch", [], [value])
        graph.initializer.append(numpy_helper.from_array(np.asarray(True), "condition"))
        graph.node.append(
            helper.make_node(
                "If", ["condition"], ["choice"], then_branch=branch, else_branch=branch
            )
        )
        if shadow:
            # Conflicting definitions violate ONNX SSA. Leave unchecked graphs untouched.
            original = model.SerializeToString()
            assert _apply_fusion(model).SerializeToString() == original
        else:
            _assert_no_fusion(model)

    def test_loop_input_shadows_outer_initializer(self):
        body = _make_rmsnorm_model(hidden_size=2, seq_len=2).graph
        # Axis 2 is last for the outer initializer but not the Loop state.
        reduction = body.node[1]
        next(a for a in reduction.attribute if a.name == "axes").ints[0] = 2
        state_shape = [1, 1, 2, 2]
        for value in (body.input[0], body.output[0]):
            value.CopyFrom(
                helper.make_tensor_value_info(value.name, TensorProto.FLOAT, state_shape)
            )
        shadowed = numpy_helper.from_array(np.ones(state_shape[1:], np.float32), body.input[0].name)
        body.input.insert(0, helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
        body.input.insert(0, helper.make_tensor_value_info("iteration", TensorProto.INT64, []))
        body.output.insert(0, helper.make_tensor_value_info("next_cond", TensorProto.BOOL, []))
        body.node.append(helper.make_node("Identity", ["cond"], ["next_cond"]))
        loop = helper.make_node("Loop", ["count", "run", "state"], ["result"], body=body)
        graph = helper.make_graph(
            [loop],
            "outer",
            [helper.make_tensor_value_info("state", TensorProto.FLOAT, state_shape)],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, state_shape)],
            initializer=[
                shadowed,
                numpy_helper.from_array(np.asarray(1, np.int64), "count"),
                numpy_helper.from_array(np.asarray(True), "run"),
            ],
        )
        _assert_no_fusion(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]))

    @pytest.mark.parametrize(
        ("name", "override"), [("axes", 1), ("pow_exp", 3), ("epsilon", 1), ("weight", 0)]
    )
    def test_overridable_initializer(self, name, override):
        model = _make_rmsnorm_model()
        graph = model.graph
        if name == "axes":
            model.opset_import[0].version = 18
            reduction = graph.node[1]
            del reduction.attribute[:]
            reduction.input.append(name)
            graph.initializer.append(numpy_helper.from_array(np.asarray([-1], np.int64), name))
        default = next(tensor for tensor in graph.initializer if tensor.name == name)
        graph.input.append(helper.make_tensor_value_info(name, default.data_type, default.dims))
        _assert_no_fusion(model, {name: np.full_like(numpy_helper.to_array(default), override)})

    @pytest.mark.parametrize(
        ("name", "value", "shape"),
        [
            ("pow_exp", 2, (2,)),
            ("epsilon", 1e-6, (2,)),
            ("epsilon", 0, ()),
            ("epsilon", -1e-6, ()),
            ("pow_exp", 2, (1, 1, 1, 1)),
            ("epsilon", 1e-6, (1, 1, 1, 1)),
        ],
    )
    def test_invalid_normalization_constant(self, name, value, shape):
        model = _make_rmsnorm_model(hidden_size=2)
        tensor = next(t for t in model.graph.initializer if t.name == name)
        tensor.CopyFrom(numpy_helper.from_array(np.full(shape, value, np.float32), name))
        if len(shape) == 4:
            model.graph.output[0].type.tensor_type.shape.dim.insert(
                0, onnx.TensorShapeProto.Dimension(dim_value=1)
            )
        _assert_no_fusion(model)

    def test_reversed_division(self):
        model = _make_rmsnorm_model()
        div = next(n for n in model.graph.node if n.op_type == "Div")
        div.input.reverse()
        _assert_no_fusion(model)

    def test_constant_power_base_with_variable_exponent(self):
        model = _make_rmsnorm_model(hidden_size=1)
        power, _, _, _, div, _ = model.graph.node
        power.input.reverse()
        div.input[0] = power.input[0]
        model.graph.initializer[0].dims.extend([1, 1, 1])
        _assert_no_fusion(model)

    @pytest.mark.parametrize(
        ("axes", "keepdims", "opset"),
        [([1], 1, 17), ([-2], 1, 18), ([1, 2], 1, 18), (None, 1, 17), ([-1], 0, 17)],
    )
    def test_incompatible_reduction(self, axes, keepdims, opset):
        # Equal dimensions keep the graph broadcastable even without keepdims.
        model = _make_rmsnorm_model(hidden_size=8, seq_len=8)
        reduction = next(n for n in model.graph.node if n.op_type == "ReduceMean")
        del reduction.attribute[:]
        if axes is not None:
            reduction.attribute.append(helper.make_attribute("axes", axes))
        reduction.attribute.append(helper.make_attribute("keepdims", keepdims))
        _assert_no_fusion(onnx.version_converter.convert_version(model, opset))

    @pytest.mark.parametrize("shape", [(), (1,), (8, 1)])
    def test_broadcast_weight_does_not_define_normalization_width(self, shape):
        model = _make_rmsnorm_model(weight_value=np.ones(shape, dtype=np.float32))
        _assert_no_fusion(model)

    def test_weight_expands_input_width(self):
        model = _make_rmsnorm_model()
        model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value = 1
        _assert_no_fusion(model)

    @pytest.mark.parametrize("operand", [0, 1])
    def test_add_runtime_input_or_large_constant(self, operand):
        model = _make_rmsnorm_model()
        power, _, add, *_ = model.graph.node
        add.input[1] = power.input[operand]
        _assert_no_fusion(model)

    def test_no_match_without_weight_initializer(self):
        """Mul without initializer input should NOT trigger fusion."""
        hidden_size = 64
        x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, hidden_size])
        # A second runtime input instead of an initializer
        w_info = helper.make_tensor_value_info("weight_runtime", TensorProto.FLOAT, [hidden_size])
        y_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, hidden_size])

        pow_exp = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "pow_exp")
        epsilon = numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "epsilon")

        pow_node = helper.make_node("Pow", ["input", "pow_exp"], ["pow_out"])
        reduce_mean = helper.make_node(
            "ReduceMean", ["pow_out"], ["mean_out"], axes=[-1], keepdims=1
        )
        add_eps = helper.make_node("Add", ["mean_out", "epsilon"], ["add_out"])
        sqrt_node = helper.make_node("Sqrt", ["add_out"], ["sqrt_out"])
        div_node = helper.make_node("Div", ["input", "sqrt_out"], ["div_out"])
        # Mul uses runtime input, not initializer
        mul_weight = helper.make_node("Mul", ["div_out", "weight_runtime"], ["output"])

        graph = helper.make_graph(
            [pow_node, reduce_mean, add_eps, sqrt_node, div_node, mul_weight],
            "rmsnorm_no_init",
            [x_info, w_info],
            [y_info],
            initializer=[pow_exp, epsilon],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        original_node_count = len(model.graph.node)
        result = _apply_fusion(model)

        # Should remain unchanged
        assert len(result.graph.node) == original_node_count
        assert "LpNormalization" not in _get_op_types(result)

    def test_no_match_wrong_pow_exponent(self):
        """Pow with exponent != 2.0 should NOT match."""
        hidden_size = 64
        rng = np.random.RandomState(42)
        weight_value = rng.randn(hidden_size).astype(np.float32)

        x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, hidden_size])
        y_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, hidden_size])

        # Exponent is 3.0, not 2.0
        pow_exp = numpy_helper.from_array(np.array(3.0, dtype=np.float32), "pow_exp")
        epsilon = numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "epsilon")
        weight = numpy_helper.from_array(weight_value, "weight")

        pow_node = helper.make_node("Pow", ["input", "pow_exp"], ["pow_out"])
        reduce_mean = helper.make_node(
            "ReduceMean", ["pow_out"], ["mean_out"], axes=[-1], keepdims=1
        )
        add_eps = helper.make_node("Add", ["mean_out", "epsilon"], ["add_out"])
        sqrt_node = helper.make_node("Sqrt", ["add_out"], ["sqrt_out"])
        div_node = helper.make_node("Div", ["input", "sqrt_out"], ["div_out"])
        mul_weight = helper.make_node("Mul", ["div_out", "weight"], ["output"])

        graph = helper.make_graph(
            [pow_node, reduce_mean, add_eps, sqrt_node, div_node, mul_weight],
            "rmsnorm_wrong_exp",
            [x_info],
            [y_info],
            initializer=[pow_exp, epsilon, weight],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        original_node_count = len(model.graph.node)
        result = _apply_fusion(model)

        assert len(result.graph.node) == original_node_count
        assert "LpNormalization" not in _get_op_types(result)

    def test_no_match_incomplete_chain(self):
        """Partial pattern (Pow -> ReduceMean -> Add, no Sqrt/Div) should NOT match."""
        hidden_size = 64
        rng = np.random.RandomState(42)
        weight_value = rng.randn(hidden_size).astype(np.float32)

        x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, hidden_size])
        y_info = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, hidden_size])

        pow_exp = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "pow_exp")
        epsilon = numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "epsilon")
        weight = numpy_helper.from_array(weight_value, "weight")

        pow_node = helper.make_node("Pow", ["input", "pow_exp"], ["pow_out"])
        reduce_mean = helper.make_node(
            "ReduceMean", ["pow_out"], ["mean_out"], axes=[-1], keepdims=1
        )
        add_eps = helper.make_node("Add", ["mean_out", "epsilon"], ["add_out"])
        # No Sqrt, no Div -- directly Mul the add output with weight
        mul_weight = helper.make_node("Mul", ["add_out", "weight"], ["output"])

        graph = helper.make_graph(
            [pow_node, reduce_mean, add_eps, mul_weight],
            "rmsnorm_incomplete",
            [x_info],
            [y_info],
            initializer=[pow_exp, epsilon, weight],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        original_node_count = len(model.graph.node)
        result = _apply_fusion(model)

        assert len(result.graph.node) == original_node_count
        assert "LpNormalization" not in _get_op_types(result)


class TestMultipleInstances:
    """Tests for models with multiple RMSNorm patterns."""

    def test_shared_weight(self):
        model = _make_multi_rmsnorm_model(num_layers=2)
        first, second = (n for n in model.graph.node if n.op_type == "Mul")
        second.input[1] = first.input[1]
        result = _apply_and_compare(model)
        assert _count_op(result, "LpNormalization") == 2
        assert len({n.input[1] for n in result.graph.node if n.op_type == "Mul"}) == 1

    def test_symbolic_intermediate_uses_preserved_shape(self):
        model = _make_multi_rmsnorm_model()
        first_output = model.graph.node[5].output[0]
        model.graph.value_info.append(
            helper.make_tensor_value_info(first_output, TensorProto.FLOAT, [1, 8, "hidden"])
        )
        assert _count_op(_apply_and_compare(model), "LpNormalization") == 3

    @pytest.mark.parametrize("shape", [[1, 8, 32], [1, 1, 8, 64], [1, 4, 64]])
    def test_contradictory_intermediate_shape(self, shape):
        model = _make_multi_rmsnorm_model(num_layers=2)
        first_output = model.graph.node[5].output[0]
        model.graph.value_info.append(
            helper.make_tensor_value_info(first_output, TensorProto.FLOAT, shape)
        )
        assert _count_op(_apply_fusion(model), "LpNormalization") == 1

    def test_multiple_rmsnorm_instances(self):
        """Model with multiple RMSNorm patterns should all be fused."""
        num_layers = 3
        model = _make_multi_rmsnorm_model(num_layers=num_layers, hidden_size=64)

        # Before: 6 nodes per layer
        assert len(model.graph.node) == 6 * num_layers

        result = _apply_fusion(model)
        result_ops = _get_op_types(result)

        # All should be fused
        assert _count_op(result, "LpNormalization") == num_layers
        assert "Pow" not in result_ops
        assert "ReduceMean" not in result_ops
        assert "Sqrt" not in result_ops
        assert "Div" not in result_ops


class TestNodeCountReduction:
    """Tests for expected node count changes after fusion."""

    def test_node_count_reduction_single(self):
        """Replace six nodes with padded normalization, slicing and scaling."""
        model = _make_rmsnorm_model(hidden_size=64)
        original_count = len(model.graph.node)
        assert original_count == 6

        result = _apply_fusion(model)
        result_count = len(result.graph.node)

        assert result_count == original_count - 2
        assert [node.op_type for node in result.graph.node] == [
            "Pad",
            "LpNormalization",
            "Slice",
            "Mul",
        ]

    def test_node_count_reduction_multiple(self):
        """Each fusion saves two nodes."""
        num_layers = 4
        model = _make_multi_rmsnorm_model(num_layers=num_layers, hidden_size=64)
        original_count = len(model.graph.node)

        result = _apply_fusion(model)
        result_count = len(result.graph.node)

        expected = original_count - (2 * num_layers)
        assert result_count == expected


class TestNumericEquivalence:
    """Tests for numerical correctness of the fusion transformation."""

    def test_numeric_equivalence(self):
        """Verify outputs match within tolerance before and after fusion.

        Padding by sqrt(N * epsilon) includes the offset in the L2 norm.
        """
        hidden_size = 32
        rng = np.random.RandomState(123)
        weight_value = rng.randn(hidden_size).astype(np.float32)

        model = _make_rmsnorm_model(
            hidden_size=hidden_size,
            weight_value=weight_value,
            seq_len=4,
            batch_size=2,
        )

        # Generate input
        test_input = rng.randn(2, 4, hidden_size).astype(np.float32)
        feeds = {"input": test_input}

        # Run original
        original_out = _run_inference(model, feeds)

        # Apply fusion and run
        fused_model = _apply_fusion(model)
        fused_out = _run_inference(fused_model, feeds)

        # Compare outputs
        for key in original_out:
            np.testing.assert_allclose(
                original_out[key],
                fused_out[key],
                rtol=1e-4,
                atol=1e-5,
                err_msg=f"Numeric mismatch for output '{key}'",
            )

    def test_numeric_equivalence_ones_weight(self):
        """Numeric equivalence when weight is all-ones (scalar collapse path)."""
        hidden_size = 16
        ones_weight = np.ones(hidden_size, dtype=np.float32)

        model = _make_rmsnorm_model(
            hidden_size=hidden_size,
            weight_value=ones_weight,
            seq_len=4,
            batch_size=1,
        )

        rng = np.random.RandomState(99)
        test_input = rng.randn(1, 4, hidden_size).astype(np.float32)
        feeds = {"input": test_input}

        original_out = _run_inference(model, feeds)
        fused_model = _apply_fusion(model)
        fused_out = _run_inference(fused_model, feeds)

        for key in original_out:
            np.testing.assert_allclose(
                original_out[key],
                fused_out[key],
                rtol=1e-4,
                atol=1e-5,
                err_msg=f"Numeric mismatch (ones weight) for output '{key}'",
            )

    def test_numeric_equivalence_large_hidden_size(self):
        """Numeric equivalence with larger hidden_size to stress sqrt(N) scaling."""
        hidden_size = 768
        rng = np.random.RandomState(7)
        weight_value = rng.randn(hidden_size).astype(np.float32)

        model = _make_rmsnorm_model(
            hidden_size=hidden_size,
            weight_value=weight_value,
            seq_len=2,
            batch_size=1,
        )

        test_input = rng.randn(1, 2, hidden_size).astype(np.float32)
        feeds = {"input": test_input}

        original_out = _run_inference(model, feeds)
        fused_model = _apply_fusion(model)
        fused_out = _run_inference(fused_model, feeds)

        for key in original_out:
            np.testing.assert_allclose(
                original_out[key],
                fused_out[key],
                rtol=1e-3,
                atol=1e-4,
                err_msg=f"Numeric mismatch (large hidden) for output '{key}'",
            )
