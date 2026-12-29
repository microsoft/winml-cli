# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Precision propagation analysis and local-function / subgraph FP16 validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._graph import (
    _all_graphs,
    _effective_blocked_ops,
    _graph_free_references,
    _iter_all_child_graphs_from_node,
    _iter_graphs_from_attribute,
    _lexical_binding_owner,
    _lexical_binding_owner_id,
    _ort_graphs_with_parents,
    _ort_keep_io_name_mapping,
    _ort_skips_node_attributes,
    _ort_traversed_graphs,
)
from ._initializers import (
    _has_sparse_graph_output,
    _initializer_tracking_analysis,
)
from ._schema import (
    _binding_is_proven_non_float,
    _child_graph_feedback_output_index,
    _child_graph_input_index,
    _graph_declared_types,
    _node_input_actual_types,
    _node_schema,
    _schema_parameter_at_index,
    _schema_parameters_share_concrete_type,
    _schema_parameters_share_payload_domain,
    _sparse_initializer_consumer_types,
    _type_proto_contains_float_tensor,
    _type_proto_enters_ort_global_list,
    _type_proto_is_concrete,
    _value_info_enters_ort_global_list,
)


if TYPE_CHECKING:
    from onnx import (
        AttributeProto,
        FunctionProto,
        GraphProto,
        ModelProto,
        NodeProto,
    )


def _nested_graph_input_source(
    model: ModelProto, graph: GraphProto, name: str
) -> tuple[GraphProto, str, int | None] | None:
    """Resolve a nested formal input through a structurally aligned parent node."""
    input_index = next(
        (index for index, value in enumerate(getattr(graph, "input", [])) if value.name == name),
        None,
    )
    if input_index is None:
        return None
    for parent_graph in _all_graphs(model):
        for node in getattr(parent_graph, "node", []):
            if not any(child is graph for child in _iter_all_child_graphs_from_node(node)):
                continue
            if len(node.input) != len(graph.input) or input_index >= len(node.input):
                return None
            source_name = node.input[input_index]
            if not source_name:
                return None
            feedback_index = _child_graph_feedback_output_index(model, node, graph, input_index)
            return parent_graph, source_name, feedback_index
    return None


def _node_output_precision_sources(
    model: ModelProto,
    node: NodeProto,
    output_index: int,
    blocked_ops: set[str],
) -> list[str] | None:
    """Return direct inputs proven to carry an output's precision payload."""
    schema = _node_schema(model, node)
    if schema is None:
        return None
    children = _iter_all_child_graphs_from_node(node)
    if children:
        sources = []
        for input_index, input_name in enumerate(node.input):
            if not input_name:
                continue
            input_prefix = len(schema.inputs) - 1
            if input_index - input_prefix != output_index:
                continue
            aligned = [
                (child, child_input_index, feedback_index)
                for child in children
                if (child_input_index := _child_graph_input_index(schema, node, child, input_index))
                is not None
                and (
                    feedback_index := _child_graph_feedback_output_index(
                        model, node, child, input_index
                    )
                )
                is not None
            ]
            if len(aligned) == len(children) and all(
                _binding_preserves_precision_from(
                    model,
                    child,
                    child.output[feedback_index].name,
                    child.input[child_input_index].name,
                    blocked_ops,
                    {},
                )
                for child, child_input_index, feedback_index in aligned
            ):
                sources.append(input_name)
        return sources or None
    output_parameter = _schema_parameter_at_index(schema.outputs, output_index)
    if output_parameter is None or not output_parameter.type_str:
        return None
    return [
        input_name
        for input_index, input_name in enumerate(node.input)
        if input_name
        and (input_parameter := _schema_parameter_at_index(schema.inputs, input_index)) is not None
        and (
            _schema_parameters_share_concrete_type(input_parameter, output_parameter)
            or _schema_parameters_share_payload_domain(schema, input_parameter, output_parameter)
        )
    ]


def _binding_preserves_precision_from(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    source_name: str,
    blocked_ops: set[str],
    name_mapping: dict[str, str],
) -> bool:
    """Whether a single-source producer chain preserves a binding's precision."""
    current_name = name
    visited: set[str] = set()
    while current_name != source_name:
        if current_name in name_mapping or any(
            _type_proto_enters_ort_global_list(value_type)
            for value_type in _graph_declared_types(graph, current_name)
        ):
            return False
        if current_name in visited:
            return False
        visited.add(current_name)
        producers = [
            (node, output_index)
            for node in getattr(graph, "node", [])
            if node.op_type not in blocked_ops
            for output_index, output_name in enumerate(node.output)
            if output_name == current_name
        ]
        if len(producers) != 1:
            return False
        node, output_index = producers[0]
        sources = _node_output_precision_sources(model, node, output_index, blocked_ops)
        if sources is None or len(sources) != 1:
            return False
        current_name = sources[0]
    return True


def _producer_chain_converts_to_fp16(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
    name_mapping: dict[str, str],
    fp16_initializers: set[str],
    parents: dict[int, GraphProto | None],
) -> bool:
    """Trace single-source producer chains without consuming Python stack."""
    from onnx import TensorProto

    current_graph = graph
    current_name = name
    through_producer = False
    visited: set[tuple[int, str]] = set()
    while True:
        owner = _lexical_binding_owner(current_graph, current_name, parents)
        if owner is None:
            return True
        current_graph = owner
        binding = (id(current_graph), current_name)
        if binding in visited:
            return True
        visited.add(binding)
        if _binding_is_proven_non_float(model, current_graph, current_name):
            return False
        if any(
            initializer.name == current_name
            for initializer in getattr(current_graph, "initializer", [])
            if initializer.data_type == TensorProto.FLOAT
        ):
            return current_name in fp16_initializers
        if any(
            sparse.values.name == current_name
            for sparse in getattr(current_graph, "sparse_initializer", [])
            if sparse.values.data_type == TensorProto.FLOAT
        ):
            has_fp16_consumer, _ = _sparse_initializer_consumer_types(
                current_graph,
                current_name,
                blocked_ops,
            )
            has_fp16_output = (
                not keep_io_types or current_graph is not model.graph
            ) and _has_sparse_graph_output(current_graph, current_name)
            return has_fp16_consumer or has_fp16_output
        if current_name in name_mapping:
            return through_producer
        value_types = _graph_declared_types(current_graph, current_name)
        if any(_type_proto_enters_ort_global_list(value_type) for value_type in value_types):
            return True
        if any(_type_proto_contains_float_tensor(value_type) for value_type in value_types):
            if current_graph is not model.graph and any(
                value.name == current_name for value in getattr(current_graph, "input", [])
            ):
                return _binding_converts_to_fp16(
                    model,
                    current_graph,
                    current_name,
                    keep_io_types=keep_io_types,
                    blocked_ops=blocked_ops,
                    name_mapping=name_mapping,
                    fp16_initializers=fp16_initializers,
                    parents=parents,
                )
            producers = [
                (node, output_index)
                for node in getattr(current_graph, "node", [])
                if node.op_type not in blocked_ops
                for output_index, output_name in enumerate(node.output)
                if output_name == current_name
            ]
            if not producers:
                return False
            if len(producers) != 1:
                return True
            node, output_index = producers[0]
            sources = _node_output_precision_sources(model, node, output_index, blocked_ops)
            if sources is None:
                return True
            if not sources:
                return False
            if len(sources) != 1:
                return True
            current_name = sources[0]
            through_producer = True
            continue
        if any(_type_proto_is_concrete(value_type) for value_type in value_types):
            return False
        return any(
            current_name in node.output and node.op_type not in blocked_ops
            for node in getattr(current_graph, "node", [])
        )


def _binding_converts_to_fp16(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
    name_mapping: dict[str, str],
    fp16_initializers: set[str],
    parents: dict[int, GraphProto | None],
) -> bool:
    """Whether ORT or wrapper repair changes an outer FLOAT binding to FP16."""
    from onnx import TensorProto

    owner = _lexical_binding_owner(graph, name, parents)
    if owner is None:
        return True
    graph = owner
    if _binding_is_proven_non_float(model, graph, name):
        return False
    if any(
        initializer.name == name
        for initializer in getattr(graph, "initializer", [])
        if initializer.data_type == TensorProto.FLOAT
    ):
        return name in fp16_initializers
    if any(
        sparse.values.name == name
        for sparse in getattr(graph, "sparse_initializer", [])
        if sparse.values.data_type == TensorProto.FLOAT
    ):
        has_fp16_consumer, _ = _sparse_initializer_consumer_types(graph, name, blocked_ops)
        has_fp16_output = (
            not keep_io_types or graph is not model.graph
        ) and _has_sparse_graph_output(graph, name)
        return has_fp16_consumer or has_fp16_output
    if name in name_mapping:
        return False
    metadata = [
        value_info
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
        )
        for value_info in values
        if value_info.name == name
    ]
    if any(_value_info_enters_ort_global_list(value_info) for value_info in metadata):
        return True
    if any(_type_proto_contains_float_tensor(value_info.type) for value_info in metadata):
        if graph is not model.graph and any(
            value.name == name for value in getattr(graph, "input", [])
        ):
            source = _nested_graph_input_source(model, graph, name)
            if source is None:
                return True
            parent_graph, source_name, feedback_index = source
            if _binding_converts_to_fp16(
                model,
                parent_graph,
                source_name,
                keep_io_types=keep_io_types,
                blocked_ops=blocked_ops,
                name_mapping=name_mapping,
                fp16_initializers=fp16_initializers,
                parents=parents,
            ):
                return True
            if feedback_index is None:
                return True
            feedback = graph.output[feedback_index]
            return not _type_proto_contains_float_tensor(
                feedback.type
            ) or not _binding_preserves_precision_from(
                model,
                graph,
                feedback.name,
                name,
                blocked_ops,
                name_mapping,
            )
        return _producer_chain_converts_to_fp16(
            model,
            graph,
            name,
            keep_io_types=keep_io_types,
            blocked_ops=blocked_ops,
            name_mapping=name_mapping,
            fp16_initializers=fp16_initializers,
            parents=parents,
        )
    if any(_type_proto_is_concrete(value_info.type) for value_info in metadata):
        return False
    return any(
        name in node.output and node.op_type not in blocked_ops
        for node in getattr(graph, "node", [])
    )


def _local_function_validated_attributes(
    model: ModelProto, node: NodeProto
) -> list[AttributeProto]:
    """Resolve supplied and default attributes that ORT validates."""
    function = next(
        (
            candidate
            for candidate in getattr(model, "functions", [])
            if candidate.domain == node.domain
            and candidate.name == node.op_type
            and getattr(candidate, "overload", "") == getattr(node, "overload", "")
        ),
        None,
    )
    if function is None:
        return list(node.attribute)

    attributes = {attribute.name: attribute for attribute in function.attribute_proto}
    attributes.update({attribute.name: attribute for attribute in node.attribute})
    return list(attributes.values())


def _function_contains_concrete_float(function: FunctionProto) -> bool:
    """Whether an unvisited function body stores a concrete FLOAT value."""
    from onnx import AttributeProto as ONNXAttributeProto
    from onnx import TensorProto

    if any(
        not any(node.input)
        and any(
            attribute.type
            in {
                ONNXAttributeProto.FLOAT,
                ONNXAttributeProto.FLOATS,
            }
            for attribute in node.attribute
        )
        for node in function.node
    ):
        return True
    if any(_type_proto_contains_float_tensor(value.type) for value in function.value_info):
        return True

    pending_attributes = [
        attribute
        for node in function.node
        for attribute in node.attribute
        if not attribute.ref_attr_name
    ]
    pending_graphs: list[GraphProto] = []
    while pending_attributes or pending_graphs:
        while pending_attributes:
            attribute = pending_attributes.pop()
            if (
                attribute.type == ONNXAttributeProto.TENSOR
                and attribute.t.data_type == TensorProto.FLOAT
            ):
                return True
            if attribute.type == ONNXAttributeProto.TENSORS and any(
                tensor.data_type == TensorProto.FLOAT for tensor in attribute.tensors
            ):
                return True
            if (
                attribute.type == ONNXAttributeProto.SPARSE_TENSOR
                and attribute.sparse_tensor.values.data_type == TensorProto.FLOAT
            ):
                return True
            if attribute.type == ONNXAttributeProto.SPARSE_TENSORS and any(
                sparse.values.data_type == TensorProto.FLOAT for sparse in attribute.sparse_tensors
            ):
                return True
            if (
                attribute.type == ONNXAttributeProto.TYPE_PROTO
                and _type_proto_contains_float_tensor(attribute.tp)
            ):
                return True
            if attribute.type == ONNXAttributeProto.TYPE_PROTOS and any(
                _type_proto_contains_float_tensor(value_type)
                for value_type in attribute.type_protos
            ):
                return True
            pending_graphs.extend(_iter_graphs_from_attribute(attribute))
        while pending_graphs:
            graph = pending_graphs.pop()
            if any(
                not any(node.input)
                and any(
                    attribute.type
                    in {
                        ONNXAttributeProto.FLOAT,
                        ONNXAttributeProto.FLOATS,
                    }
                    for attribute in node.attribute
                )
                for node in graph.node
            ):
                return True
            if any(
                initializer.data_type == TensorProto.FLOAT for initializer in graph.initializer
            ) or any(
                sparse.values.data_type == TensorProto.FLOAT for sparse in graph.sparse_initializer
            ):
                return True
            if any(
                _type_proto_contains_float_tensor(value.type)
                for values in (
                    graph.input,
                    graph.output,
                    graph.value_info,
                )
                for value in values
            ):
                return True
            pending_attributes.extend(
                attribute
                for node in graph.node
                for attribute in node.attribute
                if not attribute.ref_attr_name
            )
    return False


def _reject_unconverted_local_function_float_data(model: ModelProto, blocked_ops: set[str]) -> None:
    """Reject concrete FLOAT data in function bodies ORT never traverses."""
    functions = {
        (
            function.domain,
            function.name,
            getattr(function, "overload", ""),
        ): function
        for function in getattr(model, "functions", [])
    }
    pending = [
        function
        for graph in _ort_traversed_graphs(model, list(blocked_ops))
        for node in graph.node
        if node.op_type not in blocked_ops
        and (
            function := functions.get(
                (
                    node.domain,
                    node.op_type,
                    getattr(node, "overload", ""),
                )
            )
        )
        is not None
        and (
            any(
                _type_proto_contains_float_tensor(value_type)
                for input_index in range(len(node.input))
                for value_type in _node_input_actual_types(model, graph, node, input_index)
            )
            or any(
                _type_proto_contains_float_tensor(value_type)
                for output_name in node.output
                if output_name
                for value_type in _graph_declared_types(graph, output_name)
            )
        )
    ]
    visited: set[tuple[str, str, str]] = set()
    while pending:
        function = pending.pop()
        key = (
            function.domain,
            function.name,
            getattr(function, "overload", ""),
        )
        if key in visited:
            continue
        visited.add(key)
        if _function_contains_concrete_float(function):
            msg = (
                f"ORT does not convert concrete FLOAT data in local function "
                f"'{function.domain}::{function.name}'."
            )
            raise RuntimeError(msg)
        pending.extend(
            nested
            for node in function.node
            if (
                nested := functions.get(
                    (
                        node.domain,
                        node.op_type,
                        getattr(node, "overload", ""),
                    )
                )
            )
            is not None
        )


def _reject_blocked_subgraph_converted_captures(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> None:
    """Reject free captures whose FLOAT binding changes while ORT skips the child."""
    blocked_ops = _effective_blocked_ops(op_block_list)
    graphs, parents = _ort_graphs_with_parents(model, blocked_ops)
    _, _, fp16_initializers, _, _ = _initializer_tracking_analysis(
        model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
        graphs=graphs,
        parents=parents,
    )
    name_mapping, _ = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    owners_by_id = {id(graph): graph for graph in graphs}
    for graph in graphs:
        for node in getattr(graph, "node", []):
            if not _ort_skips_node_attributes(node, blocked_ops):
                continue
            children = (
                child
                for attribute in _local_function_validated_attributes(model, node)
                for child in _iter_graphs_from_attribute(attribute)
            )
            for child in children:
                for name in _graph_free_references(child):
                    owner_id = _lexical_binding_owner_id(graph, name, parents, set())
                    owner = owners_by_id.get(owner_id) if owner_id is not None else None
                    if owner is None or not _binding_converts_to_fp16(
                        model,
                        owner,
                        name,
                        keep_io_types=keep_io_types,
                        blocked_ops=blocked_ops,
                        name_mapping=name_mapping,
                        fp16_initializers=fp16_initializers,
                        parents=parents,
                    ):
                        continue
                    msg = (
                        f"A blocked subgraph under node '{node.name}' captures FLOAT "
                        f"value '{name}' that converts to FP16 while ORT skips the "
                        "subgraph."
                    )
                    raise RuntimeError(msg)


def _validate_local_function_conversion(model: ModelProto) -> None:
    """Validate converted local functions through their expanded call sites."""
    if not getattr(model, "functions", []):
        return

    from onnx import checker, shape_inference
    from onnx.inliner import inline_local_functions

    inlined = inline_local_functions(model)
    try:
        checker.check_model(inlined)
        inferred = shape_inference.infer_shapes(inlined, check_type=True, strict_mode=True)
        checker.check_model(inferred)
    except (
        checker.ValidationError,
        shape_inference.InferenceError,
    ) as error:
        msg = (
            "ORT leaves local function bodies unconverted, producing "
            "incompatible FP16 call-site types."
        )
        raise RuntimeError(msg) from error


def _validate_converted_types(model: ModelProto) -> None:
    """Reject converted graphs whose concrete types no longer agree."""
    from onnx import checker, shape_inference

    try:
        checker.check_model(model)
        inferred = shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        checker.check_model(inferred)
    except (
        checker.ValidationError,
        shape_inference.InferenceError,
    ) as error:
        msg = "FP16 conversion produced incompatible FP16 types."
        raise RuntimeError(msg) from error
