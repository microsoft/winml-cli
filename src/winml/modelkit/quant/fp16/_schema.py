# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""ONNX operator schema, TypeProto, and precision-coupling analysis for FP16 conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._graph import (
    _descendant_has_free_consumer_in_any_graph,
    _graph_defines_name,
    _iter_all_child_graphs_from_node,
    _ort_skips_node_attributes,
    _ort_traversed_attributes,
    _ort_traversed_graphs,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from onnx import (
        AttributeProto,
        GraphProto,
        ModelProto,
        NodeProto,
        TensorProto,
        TypeProto,
        ValueInfoProto,
    )
    from onnx.defs import OpSchema


def _all_node_names(model: ModelProto, op_block_list: list[str] | None) -> set[str]:
    """Collect generated-name collisions whose skipped nodes need conversion."""
    return {
        node.name
        for graph in _ort_traversed_graphs(model, op_block_list)
        for node in getattr(graph, "node", [])
        if node.name and not _node_is_conversion_neutral(model, graph, node)
    }


def _node_is_conversion_neutral(model: ModelProto, graph: GraphProto, node: NodeProto) -> bool:
    """Whether ORT can skip a colliding node without changing its precision."""
    if node.attribute or any(
        input_name and not _node_input_is_proven_non_float(model, graph, node, input_index)
        for input_index, input_name in enumerate(node.input)
    ):
        return False
    for output_name in node.output:
        if not output_name:
            continue
        output_types = _graph_declared_types(graph, output_name)
        if not output_types or any(
            not _type_proto_is_concrete(value_type) or _type_proto_contains_float_tensor(value_type)
            for value_type in output_types
        ):
            return False
    return True


def _graph_processed_node_references_name(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    io_casts: set[str],
) -> bool:
    """Whether ORT processes a node reference subject to global mapping."""
    return any(
        value_name == name
        for node in graph.node
        if node.name not in io_casts or not _node_is_conversion_neutral(model, graph, node)
        for value_name in (*node.input, *node.output)
    )


def _node_expects_fp32_input(node: NodeProto, input_index: int, blocked_ops: set[str]) -> bool:
    """Whether ORT leaves this node input in FP32 during FP16 conversion."""
    from onnxruntime.transformers.float16 import ALWAYS_FLOAT_INPUTS

    return node.op_type in blocked_ops or input_index in ALWAYS_FLOAT_INPUTS.get(node.op_type, [])


def _schema_parameter_at_index(
    parameters: Sequence[OpSchema.FormalParameter], index: int
) -> OpSchema.FormalParameter | None:
    """Resolve a fixed or trailing variadic ONNX schema parameter."""
    from onnx import defs

    if index < len(parameters):
        return parameters[index]
    if parameters and parameters[-1].option == defs.OpSchema.FormalParameterOption.Variadic:
        return parameters[-1]
    return None


def _node_schema(model: ModelProto, node: NodeProto) -> OpSchema | None:
    """Resolve a node's schema at the model's imported opset version."""
    from onnx import defs

    version = next(
        (
            opset.version
            for opset in getattr(model, "opset_import", [])
            if opset.domain == node.domain
        ),
        None,
    )
    if version is None:
        return None
    try:
        return defs.get_schema(node.op_type, version, node.domain)
    except defs.SchemaError:
        return None


def _schema_parameters_share_concrete_type(
    first: OpSchema.FormalParameter,
    second: OpSchema.FormalParameter,
) -> bool:
    """Whether schema parameters require one concrete runtime type."""
    from onnx import defs

    if first.type_str != second.type_str:
        return False
    return all(
        parameter.option != defs.OpSchema.FormalParameterOption.Variadic or parameter.is_homogeneous
        for parameter in (first, second)
    )


def _schema_parameter_allowed_types(
    schema: OpSchema,
    parameter: OpSchema.FormalParameter,
) -> set[str] | None:
    """Resolve a schema parameter's allowed type strings."""
    constraint = next(
        (
            constraint
            for constraint in schema.type_constraints
            if constraint.type_param_str == parameter.type_str
        ),
        None,
    )
    if constraint is not None:
        return set(constraint.allowed_type_strs)
    return {parameter.type_str} if "(" in parameter.type_str else None


def _schema_payload_type(type_str: str) -> str:
    """Strip ONNX container wrappers to their payload type."""
    value = type_str
    while True:
        if value.startswith(("seq(", "optional(")) and value.endswith(")"):
            value = value[value.index("(") + 1 : -1]
            continue
        if value.startswith("map(") and value.endswith(")"):
            depth = 0
            for index, character in enumerate(value[4:-1], start=4):
                if character == "(":
                    depth += 1
                elif character == ")":
                    depth -= 1
                elif character == "," and depth == 0:
                    value = value[index + 1 : -1]
                    break
            else:
                return value
            continue
        return value


def _schema_parameters_share_payload_domain(
    schema: OpSchema,
    first: OpSchema.FormalParameter,
    second: OpSchema.FormalParameter,
) -> bool:
    """Whether two parameters allow the same normalized payload types."""
    first_types = _schema_parameter_allowed_types(schema, first)
    second_types = _schema_parameter_allowed_types(schema, second)
    if first_types is None or second_types is None:
        return False
    return {_schema_payload_type(type_str) for type_str in first_types} == {
        _schema_payload_type(type_str) for type_str in second_types
    }


def _graph_declared_types(graph: GraphProto, name: str) -> list[TypeProto]:
    """Return graph metadata types declared for a binding."""
    return [
        value.type
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
        )
        for value in values
        if value.name == name
    ]


def _child_graph_input_index(
    schema: OpSchema | None,
    node: NodeProto,
    child: GraphProto,
    input_index: int,
) -> int | None:
    """Map a node input to an aligned child formal input."""
    from onnx import defs

    if (
        schema is None
        or not schema.inputs
        or schema.inputs[-1].option != defs.OpSchema.FormalParameterOption.Variadic
    ):
        return None
    if len(child.input) == len(node.input):
        return input_index
    fixed_prefix = len(schema.inputs) - 1
    if len(child.input) == len(node.input) - fixed_prefix and input_index >= fixed_prefix:
        return input_index - fixed_prefix
    return None


def _child_graph_feedback_output_index(
    model: ModelProto,
    node: NodeProto,
    child: GraphProto,
    input_index: int,
) -> int | None:
    """Map a variadic node input to its positional child feedback output."""
    from onnx import defs

    schema = _node_schema(model, node)
    if (
        schema is None
        or not schema.inputs
        or schema.inputs[-1].option != defs.OpSchema.FormalParameterOption.Variadic
    ):
        return None
    input_prefix = len(schema.inputs) - 1
    output_prefix = len(child.output) - len(node.output)
    if output_prefix <= 0 or input_prefix != output_prefix + 1 or input_index < input_prefix:
        return None
    state_index = input_index - input_prefix
    candidate = output_prefix + state_index
    input_parameter = _schema_parameter_at_index(schema.inputs, input_index)
    output_parameter = _schema_parameter_at_index(schema.outputs, state_index)
    if (
        state_index >= len(node.output)
        or candidate >= len(child.output)
        or input_parameter is None
        or output_parameter is None
        or input_parameter.type_str != output_parameter.type_str
    ):
        return None
    return candidate


def _node_input_actual_types(
    model: ModelProto,
    graph: GraphProto,
    node: NodeProto,
    input_index: int,
) -> list[TypeProto]:
    """Return concrete type sources aligned to a node input."""
    schema = _node_schema(model, node)
    value_types = _graph_declared_types(graph, node.input[input_index])
    value_types.extend(
        child.input[child_index].type
        for child in _iter_all_child_graphs_from_node(node)
        if (child_index := _child_graph_input_index(schema, node, child, input_index)) is not None
    )
    return value_types


def _node_input_is_proven_non_float(
    model: ModelProto,
    graph: GraphProto,
    node: NodeProto,
    input_index: int,
) -> bool:
    """Whether concrete schema-aligned evidence proves a non-FLOAT input."""
    schema = _node_schema(model, node)
    evidence = _node_input_actual_types(model, graph, node, input_index)
    parameter = (
        _schema_parameter_at_index(schema.inputs, input_index) if schema is not None else None
    )
    if schema is not None and parameter is not None and parameter.type_str:
        for other_index, input_name in enumerate(node.input):
            if other_index == input_index or not input_name:
                continue
            other = _schema_parameter_at_index(schema.inputs, other_index)
            if other is not None and _schema_parameters_share_concrete_type(parameter, other):
                evidence.extend(_node_input_actual_types(model, graph, node, other_index))
        for output_index, output_name in enumerate(node.output):
            if not output_name:
                continue
            other = _schema_parameter_at_index(schema.outputs, output_index)
            if other is not None and _schema_parameters_share_concrete_type(parameter, other):
                evidence.extend(_graph_declared_types(graph, output_name))
    concrete_types = [value_type for value_type in evidence if _type_proto_is_concrete(value_type)]
    return bool(concrete_types) and all(
        not _type_proto_contains_float_tensor(value_type) for value_type in concrete_types
    )


def _node_input_is_precision_coupled(
    model: ModelProto,
    graph: GraphProto,
    node: NodeProto,
    input_index: int,
    blocked_ops: set[str],
) -> bool:
    """Whether schema relationships can propagate an input's precision."""
    if _node_input_is_proven_non_float(model, graph, node, input_index):
        return False
    if any(
        _type_proto_enters_ort_global_list(value_type)
        for value_type in _node_input_actual_types(model, graph, node, input_index)
    ):
        return True
    schema = _node_schema(model, node)
    if any(
        child.input[child_index].name
        and _binding_has_precision_coupled_consumer(
            model,
            child,
            child.input[child_index].name,
            blocked_ops,
        )
        for child in _iter_all_child_graphs_from_node(node)
        if (child_index := _child_graph_input_index(schema, node, child, input_index)) is not None
    ):
        return True
    if schema is None:
        return True
    parameter = _schema_parameter_at_index(schema.inputs, input_index)
    if parameter is None or not parameter.type_str:
        return True
    related_parameters: list[tuple[OpSchema.FormalParameter, list[TypeProto]]] = []
    for other_index, input_name in enumerate(node.input):
        if other_index == input_index or not input_name:
            continue
        other = _schema_parameter_at_index(schema.inputs, other_index)
        if other is not None:
            related_parameters.append(
                (
                    other,
                    _node_input_actual_types(model, graph, node, other_index),
                )
            )
    for output_index, output_name in enumerate(node.output):
        if not output_name:
            continue
        other = _schema_parameter_at_index(schema.outputs, output_index)
        if other is not None:
            related_parameters.append(
                (
                    other,
                    _graph_declared_types(graph, output_name),
                )
            )
    if any(
        _schema_parameters_share_concrete_type(parameter, other) for other, _ in related_parameters
    ):
        return True

    input_types = _schema_parameter_allowed_types(schema, parameter)
    if input_types is None:
        return True
    for other, actual_types in related_parameters:
        other_types = _schema_parameter_allowed_types(schema, other)
        if other_types is None:
            return True
        if any(
            input_type != other_type
            and _schema_payload_type(input_type) == _schema_payload_type(other_type)
            for input_type in input_types
            for other_type in other_types
        ) and any(_type_proto_enters_ort_global_list(value_type) for value_type in actual_types):
            return True
    return False


def _binding_has_precision_coupled_consumer(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    blocked_ops: set[str],
) -> bool:
    """Whether a traversed consumer propagates the binding's precision."""
    for node in getattr(graph, "node", []):
        if any(
            input_name == name
            and not _node_expects_fp32_input(node, input_index, blocked_ops)
            and _node_input_is_precision_coupled(
                model,
                graph,
                node,
                input_index,
                blocked_ops,
            )
            for input_index, input_name in enumerate(node.input)
        ):
            return True
        children = _iter_all_child_graphs_from_node(node)
        if _ort_skips_node_attributes(node, blocked_ops):
            continue
        if any(
            not _graph_defines_name(child, name)
            and _binding_has_precision_coupled_consumer(model, child, name, blocked_ops)
            for child in children
        ):
            return True
    return False


def _binding_has_unconverted_payload_consumer(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    blocked_ops: set[str],
) -> bool:
    """Whether an FP16 boundary would conflict with container metadata."""
    for node in getattr(graph, "node", []):
        schema = _node_schema(model, node)
        for input_index, input_name in enumerate(node.input):
            if (
                input_name != name
                or _node_expects_fp32_input(node, input_index, blocked_ops)
                or schema is None
            ):
                continue
            parameter = _schema_parameter_at_index(schema.inputs, input_index)
            if parameter is None:
                continue
            for output_index, output_name in enumerate(node.output):
                if not output_name:
                    continue
                output_parameter = _schema_parameter_at_index(schema.outputs, output_index)
                if output_parameter is None or not _schema_parameters_share_payload_domain(
                    schema, parameter, output_parameter
                ):
                    continue
                if any(
                    _type_proto_contains_float_tensor(value_type)
                    and not _type_proto_enters_ort_global_list(value_type)
                    for value_type in _graph_declared_types(graph, output_name)
                ):
                    return True
        if _ort_skips_node_attributes(node, blocked_ops):
            continue
        if any(
            not _graph_defines_name(child, name)
            and _binding_has_unconverted_payload_consumer(model, child, name, blocked_ops)
            for child in _iter_all_child_graphs_from_node(node)
        ):
            return True
    return False


def _binding_is_proven_non_float(model: ModelProto, graph: GraphProto, name: str) -> bool:
    """Whether a binding's consumers prove that its type is non-FLOAT."""
    declared = [
        value_type
        for value_type in _graph_declared_types(graph, name)
        if _type_proto_is_concrete(value_type)
    ]
    if declared:
        return all(not _type_proto_contains_float_tensor(value_type) for value_type in declared)
    for node in getattr(graph, "node", []):
        if any(
            input_name == name and _node_input_is_proven_non_float(model, graph, node, input_index)
            for input_index, input_name in enumerate(node.input)
        ):
            return True
    return False


def _sparse_initializer_consumer_types(
    graph: GraphProto, name: str, blocked_ops: set[str]
) -> tuple[bool, bool]:
    """Return whether a sparse initializer has FP16 and/or FP32 consumers."""
    has_fp16_consumer = False
    has_fp32_consumer = False
    for node in getattr(graph, "node", []):
        for input_index, input_name in enumerate(node.input):
            if input_name != name:
                continue
            if _node_expects_fp32_input(node, input_index, blocked_ops):
                has_fp32_consumer = True
            else:
                has_fp16_consumer = True

        children = _iter_all_child_graphs_from_node(node)
        if _ort_skips_node_attributes(node, blocked_ops):
            if any(_descendant_has_free_consumer_in_any_graph(child, name) for child in children):
                has_fp32_consumer = True
            continue
        for child in children:
            if _graph_defines_name(child, name):
                continue
            child_has_fp16, child_has_fp32 = _sparse_initializer_consumer_types(
                child, name, blocked_ops
            )
            has_fp16_consumer = has_fp16_consumer or child_has_fp16
            has_fp32_consumer = has_fp32_consumer or child_has_fp32
    return has_fp16_consumer, has_fp32_consumer


def _attribute_requires_type_validation(
    attribute: AttributeProto,
) -> bool:
    """Whether ORT leaves potentially tensor-defining FLOAT data unchanged."""
    from onnx import AttributeProto as ONNXAttributeProto
    from onnx import TensorProto

    if attribute.type in {
        ONNXAttributeProto.FLOAT,
        ONNXAttributeProto.FLOATS,
    }:
        return True
    if attribute.type == ONNXAttributeProto.SPARSE_TENSOR:
        return attribute.sparse_tensor.values.data_type == TensorProto.FLOAT
    if attribute.type == ONNXAttributeProto.SPARSE_TENSORS:
        return any(
            sparse.values.data_type == TensorProto.FLOAT for sparse in attribute.sparse_tensors
        )
    if attribute.type == ONNXAttributeProto.TYPE_PROTO:
        return _type_proto_contains_float_tensor(attribute.tp)
    if attribute.type == ONNXAttributeProto.TYPE_PROTOS:
        return any(
            _type_proto_contains_float_tensor(value_type) for value_type in attribute.type_protos
        )
    return False


def _external_float_attribute_tensors(
    model: ModelProto, blocked_ops: set[str]
) -> list[TensorProto]:
    """Return traversed FLOAT tensor attributes backed by external data."""
    from onnx import AttributeProto as ONNXAttributeProto
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    tensors = []
    for attribute in _ort_traversed_attributes(model, blocked_ops):
        if attribute.type == ONNXAttributeProto.TENSOR:
            tensors.append(attribute.t)
        elif attribute.type == ONNXAttributeProto.TENSORS:
            tensors.extend(attribute.tensors)
    return [
        tensor
        for tensor in tensors
        if tensor.data_type == TensorProto.FLOAT and uses_external_data(tensor)
    ]


def _internalize_external_float_attribute_tensors(model: ModelProto, blocked_ops: set[str]) -> None:
    """Drop stale external metadata before ORT converts tensor attributes."""
    from onnx import TensorProto

    for tensor in _external_float_attribute_tensors(model, blocked_ops):
        del tensor.external_data[:]
        tensor.data_location = TensorProto.DEFAULT


def _value_info_enters_ort_global_list(value_info: ValueInfoProto) -> bool:
    """Whether ORT records this value metadata for late blocked-node processing."""
    return _type_proto_enters_ort_global_list(value_info.type)


def _type_proto_enters_ort_global_list(value_type: TypeProto) -> bool:
    """Whether ORT converts and records this declared FLOAT type."""
    from onnx import TensorProto

    if value_type.HasField("tensor_type") and value_type.tensor_type.elem_type == TensorProto.FLOAT:
        return True
    return (
        value_type.HasField("sequence_type")
        and value_type.sequence_type.elem_type.HasField("tensor_type")
        and value_type.sequence_type.elem_type.tensor_type.elem_type == TensorProto.FLOAT
    )


def _type_proto_is_concrete(value_type: TypeProto) -> bool:
    """Whether ONNX metadata declares a concrete value type."""
    from onnx import TensorProto

    type_kind = value_type.WhichOneof("value")
    if type_kind == "tensor_type":
        return value_type.tensor_type.elem_type != TensorProto.UNDEFINED
    if type_kind == "sparse_tensor_type":
        return value_type.sparse_tensor_type.elem_type != TensorProto.UNDEFINED
    if type_kind == "sequence_type":
        return _type_proto_is_concrete(value_type.sequence_type.elem_type)
    if type_kind == "optional_type":
        return _type_proto_is_concrete(value_type.optional_type.elem_type)
    if type_kind == "map_type":
        return value_type.map_type.key_type != TensorProto.UNDEFINED and _type_proto_is_concrete(
            value_type.map_type.value_type
        )
    if type_kind == "opaque_type":
        return bool(value_type.opaque_type.domain or value_type.opaque_type.name)
    return False


def _type_proto_contains_float_tensor(value_type: TypeProto) -> bool:
    """Whether a declared type contains a FLOAT tensor payload."""
    from onnx import TensorProto

    type_kind = value_type.WhichOneof("value")
    if type_kind == "tensor_type":
        return value_type.tensor_type.elem_type == TensorProto.FLOAT
    if type_kind == "sparse_tensor_type":
        return value_type.sparse_tensor_type.elem_type == TensorProto.FLOAT
    if type_kind == "sequence_type":
        return _type_proto_contains_float_tensor(value_type.sequence_type.elem_type)
    if type_kind == "optional_type":
        return _type_proto_contains_float_tensor(value_type.optional_type.elem_type)
    if type_kind == "map_type":
        return _type_proto_contains_float_tensor(value_type.map_type.value_type)
    return False


def _type_proto_has_unconverted_float_container(
    value_type: TypeProto,
) -> bool:
    """Whether ORT leaves a FLOAT-bearing container declaration unchanged."""
    type_kind = value_type.WhichOneof("value")
    if type_kind in {"optional_type", "map_type"}:
        return _type_proto_contains_float_tensor(value_type)
    if type_kind == "sequence_type":
        return not _type_proto_enters_ort_global_list(
            value_type
        ) and _type_proto_contains_float_tensor(value_type)
    return False


def _has_unconverted_float_container_declarations(
    model: ModelProto, op_block_list: list[str] | None
) -> bool:
    """Whether a traversed graph declares a FLOAT-bearing container."""
    return any(
        _type_proto_has_unconverted_float_container(value.type)
        for graph in _ort_traversed_graphs(model, op_block_list)
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
        )
        for value in values
    )
