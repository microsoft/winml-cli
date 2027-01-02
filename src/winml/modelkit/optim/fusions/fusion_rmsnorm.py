# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""RMSNorm to LpNormalization fusion.

Use standard ONNX operators for a last-axis RMSNorm of width N:

    root -> Pad -> LpNormalization(p=2) -> Slice -> Mul(weight * sqrt(N))

Padding each row by sqrt(N * epsilon) gives it a squared L2 norm of
sum(x**2) + N * epsilon. Slicing off the extra element after normalization
and scaling by sqrt(N) preserves the original RMSNorm denominator.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from onnx import TensorProto, helper, numpy_helper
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
        self._parameters: dict[tuple[str, bytes], str] = {}
        self._unloaded = {
            t.name for t in graph.initializer if t.data_location == TensorProto.EXTERNAL
        }
        self._fused_shapes: dict[str, list[int | str]] = {}

    def apply(self) -> None:
        """Preserve exported constants and the order of unfused consumers."""
        graph = self.model.graph()
        # Pad takes tensor inputs from opset 11. ORT's constant lookup crosses
        # subgraph scopes and its topological sort ignores sparse initializers.
        if (
            len(self.model.graphs()) > 1
            or graph.sparse_initializer
            or not any(
                op.domain in _STANDARD_DOMAINS and op.version >= 11
                for op in self.model.model.opset_import
            )
        ):
            return

        exported = []
        for node in graph.node:
            if node.op_type != "Constant":
                continue
            # ORT cleanup ignores all Constant inputs, including those of custom
            # functions. Their dependencies can disappear during any fusion.
            if node.domain not in _STANDARD_DOMAINS:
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
        """Match RMSNorm pattern and replace with LpNormalization."""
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

        # Do not ask ORT to read external constants relative to the working
        # directory or to fold input defaults that callers can override.
        weight_name = node.input[weight_index]
        for name in (weight_name, pow_node.input[1], *add_node.input, *reduce_mean.input[1:]):
            if name in self._graph_inputs or name in self._unloaded:
                return

        # The numerator must be the base of the square.
        root_input = pow_node.input[0]
        if div_node.input[0] != root_input:
            return
        # Keep constant bases, including overridable defaults, out of the rewrite.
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

        # Folding a subnormal offset into the L2 sum changes rounding near zero.
        _, epsilon = self.model.get_constant_input(add_node)
        if (
            epsilon is None
            or epsilon.size != 1
            or not np.finfo(np.float32).tiny <= epsilon.item() <= 1e-4
        ):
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

        # Native FP16 rounds the normalized value before applying the folded scale.
        weight_init = self.model.get_initializer(weight_name)
        if (
            weight_init is None
            or weight_init.data_type != TensorProto.FLOAT
            or tuple(weight_init.dims) != (hidden_size,)
        ):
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

        # Validate the scale before changing the graph. A finite original
        # weight may no longer fit the tensor's dtype after multiplying by sqrt(N).
        if weight_name not in self._adjusted_weights:
            weights = numpy_helper.to_array(weight_init)
            sqrt_n = np.sqrt(hidden_size).astype(weights.dtype)
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = weights * sqrt_n
            if not np.isfinite(scaled).all():
                return
            if np.all(weights == 1):
                scaled = np.asarray([sqrt_n], dtype=weights.dtype)
            name = self._unique_value_name(f"{weight_name}_l2norm_adjusted")
            self.model.add_initializer(numpy_helper.from_array(scaled, name=name))
            self._adjusted_weights[weight_name] = name

        # Pad the last dimension only, even when the leading dimensions are dynamic.
        fill = np.asarray(np.sqrt(hidden_size * epsilon.item()), dtype=epsilon.dtype)
        pads = np.zeros(2 * len(shape), dtype=np.int64)
        pads[-1] = 1
        pad_inputs = [root_input, self._parameter("pads", pads), self._parameter("fill", fill)]
        pad_name = self.model.create_node_name("Pad", "RMSNorm_Pad_")
        padded = self._unique_value_name(f"{pad_name}_output_0")
        norm_name = self.model.create_node_name("LpNormalization", "RMSNorm_")
        normalized = self._unique_value_name(f"{norm_name}_output_0")
        slice_name = self.model.create_node_name("Slice", "RMSNorm_Slice_")
        trimmed = self._unique_value_name(f"{slice_name}_output_0")
        slice_inputs = [
            normalized,
            self._parameter("starts", np.array([0], dtype=np.int64)),
            self._parameter("ends", np.array([hidden_size], dtype=np.int64)),
            self._parameter("axes", np.array([len(shape) - 1], dtype=np.int64)),
        ]
        mul_name = self.model.create_node_name("Mul", "RMSNorm_Scale_")
        replacements = [
            helper.make_node("Pad", pad_inputs, [padded], name=pad_name),
            helper.make_node(
                "LpNormalization", [padded], [normalized], name=norm_name, axis=-1, p=2
            ),
            helper.make_node("Slice", slice_inputs, [trimmed], name=slice_name),
            helper.make_node(
                "Mul",
                [trimmed, self._adjusted_weights[weight_name]],
                [node.output[0]],
                name=mul_name,
            ),
        ]
        self.nodes_to_remove.extend(all_nodes)
        self.nodes_to_add.extend(replacements)
        for replacement in replacements:
            self.node_name_to_graph_name[replacement.name] = self.this_graph_name
        self._fused_shapes[node.output[0]] = shape
        self.increase_counter("RMSNorm")

    def _parameter(self, kind: str, value: np.ndarray) -> str:
        """Reuse the small Pad and Slice inputs across layers."""
        key = (kind, value.tobytes())
        if key not in self._parameters:
            name = self._unique_value_name(f"RMSNorm_{kind}")
            self.model.add_initializer(numpy_helper.from_array(value, name=name))
            self._parameters[key] = name
        return self._parameters[key]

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
            if inp in self._initializers:
                return i
        return None
