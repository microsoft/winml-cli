# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RMSNorm to LpNormalization fusion.

Detects decomposed RMSNorm subgraphs and replaces them with
LpNormalization(p=2) + weight-adjusted Mul. This produces a standard
ONNX op (LpNormalization) instead of a Microsoft-specific op
(SimplifiedLayerNormalization), making it compatible with QNN EP.

The RMSNorm pattern (after ORT graph optimization):

    root --------------------------------------+
     |                                         |
     v                                         v
    Pow(2) -> ReduceMean -> Add(e) -> Sqrt -> Div(root, sqrt) -> Mul(weight)

Replacement:

    root -> LpNormalization(p=2, axis=-1) -> Mul(weight * sqrt(N))

The weight is multiplied by sqrt(N) (hidden_size) to compensate for the
difference between L2 norm and RMS norm: RMS(x) = L2(x) / sqrt(N).

Reference: Olive RMSNormToL2Norm in olive/passes/onnx/graph_surgeries.py
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from onnx import helper, numpy_helper
from onnxruntime.transformers.fusion_base import Fusion


if TYPE_CHECKING:
    from onnx import NodeProto
    from onnxruntime.transformers.onnx_model import OnnxModel


logger = logging.getLogger(__name__)
_STANDARD_DOMAINS = ("", "ai.onnx")


class FusionRMSNorm(Fusion):  # type: ignore[misc]  # ORT Fusion base ships no stubs (Any)
    """Replace decomposed RMSNorm with LpNormalization(p=2).

    Searches backward from Mul nodes (the final weight scaling) to find
    the full RMSNorm pattern. Uses ORT's match_parent_path for graph
    traversal.
    """

    def __init__(self, model: OnnxModel) -> None:
        super().__init__(model, "LpNormalization", "Mul", "FuseRMSNorm")
        graph = model.graph()
        self._graph_inputs = {value.name for value in graph.input}
        self._graph_outputs = {value.name for value in graph.output}
        self._initializers = {tensor.name for tensor in graph.initializer}
        self._value_names = self._graph_inputs | self._graph_outputs | self._initializers
        self._value_names.update(name for node in graph.node for name in node.output)
        self._adjusted_weights: dict[str, str] = {}
        self._unsupported_graph = len(model.graphs()) > 1 or bool(graph.sparse_initializer)
        self._fused_shapes: dict[str, list[int | str]] = {}

    def apply(self) -> None:
        """Preserve exported constants and the order of unfused consumers."""
        # ORT removes Constant nodes with no remaining node consumers, even
        # when their values are still requested as graph outputs.
        graph = self.model.graph()
        exported = [
            node
            for node in graph.node
            if node.op_type == "Constant" and self._graph_outputs.intersection(node.output)
        ]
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
        """Match RMSNorm pattern and replace with LpNormalization."""
        # ORT's constant lookup can pick up shadowed names from subgraphs, and
        # its topological sort does not account for sparse initializers.
        if self._unsupported_graph:
            return

        # ORT matches op_type alone. Custom functions can have different signatures.
        if node.domain not in _STANDARD_DOMAINS or len(node.input) != 2:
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
        if path is None or any(parent.domain not in _STANDARD_DOMAINS for parent in path):
            return

        div_node, sqrt_node, add_node, reduce_mean, pow_node = path
        if len(pow_node.input) != 2:
            return

        # ORT's consumer check does not cover intermediate values exported by the graph.
        if any(name in self._graph_outputs for parent in path for name in parent.output):
            return

        # ORT's constant lookup also accepts overridable defaults and custom-domain
        # functions named Constant. Neither guarantees the value at runtime.
        weight_name = node.input[weight_index]
        for name in (weight_name, pow_node.input[1], *add_node.input, *reduce_mean.input[1:]):
            source = output_name_to_node.get(name)
            if name in self._graph_inputs or (
                source is not None and source.domain not in _STANDARD_DOMAINS
            ):
                return

        # The numerator must be the base of the square.
        root_input = pow_node.input[0]
        if div_node.input[0] != root_input:
            return
        # Keep constant bases, including overridable defaults, out of this approximation.
        producer = output_name_to_node.get(root_input)
        if root_input in self._initializers or (
            producer is not None and producer.op_type == "Constant"
        ):
            return

        # A prior fusion preserves shape even if value_info leaves a dimension symbolic.
        shape = self.model.get_shape(root_input)
        cached = self._fused_shapes.get(root_input)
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

        exponent = self.model.get_constant_value(pow_node.input[1])
        if exponent is None or exponent.size != 1 or exponent.item() != 2:
            return

        # LpNormalization drops the offset. Use ORT FusionSimplifiedLayerNormalization's
        # epsilon range and reject constants that would expand the input rank.
        _, epsilon = self.model.get_constant_input(add_node)
        if epsilon is None or epsilon.size != 1 or not 0 < epsilon.item() <= 1e-4:
            return
        if max(exponent.ndim, epsilon.ndim) > len(shape):
            return

        # ReduceMean defaults to keepdims=1. Opset 18 moved axes to the second input.
        if self.model.get_node_attribute(reduce_mean, "keepdims") not in (None, 1):
            return
        axes = self.model.get_node_attribute(reduce_mean, "axes")
        if len(reduce_mean.input) > 1:
            axes = self.model.get_constant_value(reduce_mean.input[1])
        if np.shape(axes) != (1,) or axes[0] not in (-1, len(shape) - 1):
            return

        weight_init = self.model.get_initializer(weight_name)
        if weight_init is None or tuple(weight_init.dims) != (hidden_size,):
            return

        # Collect all nodes to remove
        all_nodes = [node, div_node, sqrt_node, add_node, reduce_mean, pow_node]

        # Safety check
        if not self.model.is_safe_to_fuse_nodes(
            all_nodes,
            [node.output[0]],
            input_name_to_nodes,
            output_name_to_node,
        ):
            return

        # -- Create replacement --

        # 1. LpNormalization node
        l2norm_name = self.model.create_node_name("LpNormalization", "RMSNorm_")
        l2norm_output = self._unique_value_name(f"{l2norm_name}_output_0")

        # LpNormalization omits epsilon. This opt-in approximation can produce
        # large relative errors when the mean square is close to or below epsilon.
        l2norm_node = helper.make_node(
            "LpNormalization",
            inputs=[root_input],
            outputs=[l2norm_output],
            name=l2norm_name,
            axis=-1,
            p=2,
        )

        # 2. A shared weight always has the same validated width, so scale it once.
        if weight_name not in self._adjusted_weights:
            weight_array = numpy_helper.to_array(weight_init)
            sqrt_n = np.sqrt(hidden_size).astype(weight_array.dtype)
            adjusted_weight = weight_array * sqrt_n
            if np.all(weight_array == 1):
                adjusted_weight = np.array([sqrt_n], dtype=weight_array.dtype)

            name = self._unique_value_name(f"{weight_name}_l2norm_adjusted")
            self.model.add_initializer(numpy_helper.from_array(adjusted_weight, name=name))
            self._adjusted_weights[weight_name] = name

        # 3. New Mul with adjusted weight
        new_mul_name = self.model.create_node_name("Mul", "RMSNorm_Scale_")
        new_mul = helper.make_node(
            "Mul",
            inputs=[l2norm_output, self._adjusted_weights[weight_name]],
            outputs=[node.output[0]],
            name=new_mul_name,
        )

        # -- Apply --
        self.nodes_to_remove.extend(all_nodes)
        self.nodes_to_add.extend([l2norm_node, new_mul])
        self.node_name_to_graph_name[l2norm_name] = self.this_graph_name
        self.node_name_to_graph_name[new_mul_name] = self.this_graph_name
        self._fused_shapes[node.output[0]] = shape

        self.increase_counter("RMSNorm")

    def _unique_value_name(self, base: str) -> str:
        """Reserve a tensor name, including values from pending fusions."""
        name = base
        suffix = 0
        while name in self._value_names:
            suffix += 1
            name = f"{base}_{suffix}"
        self._value_names.add(name)
        return name

    def _find_weight_input(self, mul_node: NodeProto) -> int | None:
        """Find which Mul input is an initializer weight. Returns index or None."""
        for i, inp in enumerate(mul_node.input):
            if self.model.get_initializer(inp) is not None:
                return i
        return None
