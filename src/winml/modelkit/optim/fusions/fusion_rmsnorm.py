# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Fuse last-axis FP32 RMSNorm into the standard ONNX operator from opset 23.

Earlier opsets keep the original division and scaling order. A separate L2
normalization followed by a rescaled weight can lose small intermediate values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers.fusion_base import Fusion


if TYPE_CHECKING:
    from onnx import ModelProto, NodeProto
    from onnxruntime.transformers.onnx_model import OnnxModel


class FusionRMSNorm(Fusion):  # type: ignore[misc]  # ORT Fusion base ships no stubs (Any)
    """Replace compatible decompositions with RMSNormalization.

    Searches backward from Mul nodes (the final weight scaling) to find
    the full RMSNorm pattern. Uses ORT's match_parent_path for graph
    traversal.
    """

    def __init__(self, model: OnnxModel) -> None:
        super().__init__(model, "RMSNormalization", "Mul", "FuseRMSNorm")
        graph = model.graph()
        self._graph_outputs = {value.name for value in graph.output}
        self._initializers = {tensor.name for tensor in graph.initializer}
        self._unloaded = {
            t.name for t in graph.initializer if t.data_location == TensorProto.EXTERNAL
        }
        self._fused_shapes: dict[str, list[int | str]] = {}

    @staticmethod
    def _supports_model(model: ModelProto) -> bool:
        # The replacement uses the empty domain. A different import must not
        # enable the rewrite or force an opset upgrade.
        if not any(op.domain == "" and op.version >= 23 for op in model.opset_import):
            return False
        # ORT cleanup may remove an unused default and turn an optional input
        # into a required one, even when it is unrelated to this pattern.
        inputs = {value.name for value in model.graph.input}
        return not any(tensor.name in inputs for tensor in model.graph.initializer)

    def apply(self) -> None:
        """Preserve exported constants and the order of unfused consumers."""
        if not self._supports_model(self.model.model):
            return
        graph = self.model.graph()
        # ORT's constant lookup crosses scopes and its sort ignores sparse inputs.
        if len(self.model.graphs()) > 1 or graph.sparse_initializer:
            return

        exported = []
        for node in graph.node:
            if node.op_type != "Constant":
                continue
            # ORT cleanup ignores all Constant inputs, including those of custom
            # functions. Their dependencies can disappear during any fusion.
            if node.domain:
                return
            if self._graph_outputs.intersection(node.output):
                exported.append(node)
            if any(attr.t.data_location == TensorProto.EXTERNAL for attr in node.attribute):
                self._unloaded.update(node.output)

        super().apply()
        if self.nodes_to_add:
            if exported:
                producers = self.model.output_name_to_node()
                graph.node.extend(node for node in exported if node.output[0] not in producers)
            self.model.topological_sort()

    def fuse(
        self,
        node: NodeProto,
        input_name_to_nodes: dict[str, list[NodeProto]],
        output_name_to_node: dict[str, NodeProto],
    ) -> None:
        """Match a bounded FP32 pattern and emit standard RMSNormalization."""
        # ORT matches op_type alone. Custom functions can have different signatures.
        if node.domain or len(node.input) != 2:
            return

        # The weight Mul: Mul(weight_initializer, normalized_output)
        weight_index = self._find_weight_input(node)
        if weight_index is None:
            return

        # Walk backward: Mul <- Div <- Sqrt <- Add <- ReduceMean <- Pow
        path = self.model.match_parent_path(
            node,
            ["Div", "Sqrt", "Add", "ReduceMean", "Pow"],
            [1 - weight_index, 1, 0, None, 0],
            output_name_to_node,
        )
        if path is None or any(parent.domain for parent in path):
            return

        div_node, _, add_node, reduce_mean, pow_node = path
        if len(pow_node.input) != 2:
            return

        # ORT's consumer check does not cover intermediate values exported by the graph.
        if any(name in self._graph_outputs for parent in path for name in parent.output):
            return

        # Do not ask ORT to read external constants relative to the working
        # directory.
        weight_name = node.input[weight_index]
        for name in (weight_name, pow_node.input[1], *add_node.input, *reduce_mean.input[1:]):
            if name in self._unloaded:
                return

        # The numerator must be the base of the square.
        root_input = pow_node.input[0]
        if div_node.input[0] != root_input:
            return
        # Different sum-of-squares reduction orders can disagree at FP32
        # overflow. Accept known bounded producers or a previously checked layer.
        cached = self._fused_shapes.get(root_input)
        if cached is None:
            producer = output_name_to_node.get(root_input)
            if producer is None or producer.domain:
                return
            from_half = (
                producer.op_type == "Cast"
                and self.model.get_dtype(producer.input[0]) == TensorProto.FLOAT16
            )
            if not from_half and producer.op_type not in ("Tanh", "Sigmoid"):
                return

        shape = self.model.get_shape(root_input)
        if cached is not None:
            if shape is not None and (
                len(shape) != len(cached)
                or any(
                    isinstance(a, int) and isinstance(b, int) and a != b
                    for a, b in zip(shape, cached, strict=True)
                )
            ):
                return
            shape = cached
        if not shape or not isinstance(shape[-1], int) or shape[-1] <= 0:
            return
        hidden_size = shape[-1]
        # Conservatively budget one FP32 rounding step per reduction element.
        if hidden_size * np.finfo(np.float32).eps > 1e-4:
            return

        exponent = self.model.get_constant_value(pow_node.input[1])
        if exponent is None or exponent.size != 1 or exponent.item() != 2:
            return

        # Preserve the original expression for subnormal or broadcast-expanding offsets.
        _, epsilon = self.model.get_constant_input(add_node)
        if (
            epsilon is None
            or epsilon.size != 1
            or not np.finfo(np.float32).tiny <= epsilon.item() <= 1e-4
        ):
            return
        if max(exponent.ndim, epsilon.ndim) > len(shape):
            return

        # In eligible opsets ReduceMean takes its axes as a tensor input.
        if len(reduce_mean.input) != 2 or self.model.get_node_attribute(
            reduce_mean, "keepdims"
        ) not in (None, 1):
            return
        axes = self.model.get_constant_value(reduce_mean.input[1])
        if np.shape(axes) != (1,) or axes[0] not in (-1, len(shape) - 1):
            return

        # Restrict the rewrite to the original FP32 arithmetic precision.
        weight_init = self.model.get_initializer(weight_name)
        if (
            weight_init is None
            or weight_init.data_type != TensorProto.FLOAT
            or tuple(weight_init.dims) != (hidden_size,)
        ):
            return

        # The normalized row has squared norm at most width. Leave one
        # exponent of headroom even if another layer squares the scaled row.
        weights = numpy_helper.to_array(weight_init)
        limit = np.sqrt(np.finfo(np.float32).max / (2 * hidden_size))
        if not np.max(np.abs(weights)) < limit:
            return

        matched = [node, *path]
        if not self.model.is_safe_to_fuse_nodes(
            matched, [node.output[0]], input_name_to_nodes, output_name_to_node
        ):
            return

        name = self.model.create_node_name("RMSNormalization")
        replacement = helper.make_node(
            "RMSNormalization",
            [root_input, weight_name],
            [node.output[0]],
            name=name,
            axis=-1,
            epsilon=float(epsilon.item()),
            stash_type=TensorProto.FLOAT,
        )
        self.nodes_to_remove.extend(matched)
        self.nodes_to_add.append(replacement)
        self.node_name_to_graph_name[name] = self.this_graph_name
        self._fused_shapes[node.output[0]] = shape
        self.increase_counter("RMSNorm")

    def _find_weight_input(self, mul_node: NodeProto) -> int | None:
        """Find which Mul input is an initializer weight. Returns index or None."""
        for i, inp in enumerate(mul_node.input):
            if inp in self._initializers:
                return i
        return None
