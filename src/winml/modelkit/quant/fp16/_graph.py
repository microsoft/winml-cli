# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Graph traversal, lexical scoping, and topological ordering helpers for FP16 conversion."""

from __future__ import annotations

from copy import deepcopy
from math import prod
from typing import TYPE_CHECKING

from google.protobuf.message import EncodeError


if TYPE_CHECKING:
    from onnx import (
        AttributeProto,
        GraphProto,
        ModelProto,
        NodeProto,
        TensorProto,
    )


def _tensor_data_is_loaded(initializer: TensorProto) -> bool:
    """Whether a FLOAT tensor carries resident data rather than only a sidecar ref."""
    if initializer.raw_data or initializer.float_data:
        return True
    return prod(initializer.dims) == 0


def _effective_blocked_ops(op_block_list: list[str] | None) -> set[str]:
    """Return the op types ORT skips for this wrapper's exposed block-list option."""
    from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST

    return set(DEFAULT_OP_BLOCK_LIST if op_block_list is None else op_block_list)


def _ort_inference_preflight_model(model: ModelProto) -> ModelProto:
    """Run ORT's normal shape-inference preflight on an isolated clone."""
    from onnx import ModelProto as ONNXModelProto
    from onnx import shape_inference

    candidate: object = model
    if not isinstance(candidate, ONNXModelProto):
        return model
    try:
        return shape_inference.infer_shapes(deepcopy(model))
    except EncodeError:
        return model


def _graph_tensor_names(graph: GraphProto) -> set[str]:
    """Collect tensor names in one ONNX lexical scope."""
    names = {
        value.name
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
        )
        for value in values
    }
    names.update(initializer.name for initializer in getattr(graph, "initializer", []))
    names.update(sparse.values.name for sparse in getattr(graph, "sparse_initializer", []))
    names.update(
        name for node in getattr(graph, "node", []) for name in (*node.input, *node.output) if name
    )
    return names


def _all_graphs(model: ModelProto) -> list[GraphProto]:
    """Return the top-level graph and all nested attribute graphs."""
    return [model.graph, *_iter_nested_graphs(model)]


def _iter_nested_graphs(model: ModelProto) -> list[GraphProto]:
    """Return nested attribute graphs without relying on tensor-name scope."""
    from onnx import AttributeProto

    nested: list[GraphProto] = []
    pending = [model.graph]
    while pending:
        graph = pending.pop()
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.type == AttributeProto.GRAPH:
                    nested.append(attribute.g)
                    pending.append(attribute.g)
                elif attribute.type == AttributeProto.GRAPHS:
                    nested.extend(attribute.graphs)
                    pending.extend(attribute.graphs)
    return nested


def _ort_traversed_graphs(model: ModelProto, op_block_list: list[str] | None) -> list[GraphProto]:
    """Return graphs ORT's FP16 converter visits for the given op block list."""
    blocked_ops = _effective_blocked_ops(op_block_list)
    traversed: list[GraphProto] = []
    pending = [model.graph]
    while pending:
        graph = pending.pop()
        traversed.append(graph)
        pending.extend(_iter_ort_child_graphs(graph, blocked_ops))
    return traversed


def _ort_graphs_with_parents(
    model: ModelProto, blocked_ops: set[str]
) -> tuple[list[GraphProto], dict[int, GraphProto | None]]:
    """Return ORT's graph BFS registration order and lexical parents."""
    graphs = [model.graph]
    parents: dict[int, GraphProto | None] = {id(model.graph): None}
    for graph in graphs:
        for child in _iter_ort_child_graphs(graph, blocked_ops):
            parents[id(child)] = graph
            graphs.append(child)
    return graphs, parents


def _graph_node_consumes_name(graph: GraphProto, name: str) -> bool:
    """Whether a node in this graph directly consumes the requested name."""
    return any(
        input_name == name
        for node in getattr(graph, "node", [])
        for input_name in node.input
        if input_name
    )


def _graph_defines_name(graph: GraphProto, name: str) -> bool:
    """Whether a nested graph shadows an outer-scope name."""
    return (
        any(value.name == name for value in getattr(graph, "input", []))
        or any(initializer.name == name for initializer in getattr(graph, "initializer", []))
        or any(sparse.values.name == name for sparse in getattr(graph, "sparse_initializer", []))
        or any(
            output_name == name
            for node in getattr(graph, "node", [])
            for output_name in node.output
            if output_name
        )
    )


def _graph_node_references_name(graph: GraphProto, name: str) -> bool:
    """Whether any node input or output in this graph mentions the requested name."""
    return any(
        value_name == name
        for node in getattr(graph, "node", [])
        for value_name in (*node.input, *node.output)
    )


def _graph_keep_io_mapping_declares_name(graph: GraphProto, name: str) -> bool:
    """Whether a graph formal can be hit by ORT's global keep-I/O map."""
    return any(value.name == name for value in getattr(graph, "input", []))


def _graph_keep_io_mapping_references_name(graph: GraphProto, name: str) -> bool:
    """Whether ORT's global keep-I/O map may rewrite this graph's local name."""
    return _graph_node_references_name(graph, name) or _graph_keep_io_mapping_declares_name(
        graph, name
    )


def _ort_skips_node_attributes(node: NodeProto, blocked_ops: set[str]) -> bool:
    """Whether ORT skips a node's graph-valued attributes."""
    from onnxruntime.transformers.float16 import ALWAYS_FLOAT_INPUTS

    return node.op_type in blocked_ops or node.op_type in ALWAYS_FLOAT_INPUTS


def _iter_ort_child_graphs(graph: GraphProto, blocked_ops: set[str]) -> list[GraphProto]:
    """Return child graphs ORT traverses from this graph."""
    from onnx import AttributeProto

    children: list[GraphProto] = []
    for node in getattr(graph, "node", []):
        if _ort_skips_node_attributes(node, blocked_ops):
            continue
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                children.append(attribute.g)
            elif attribute.type == AttributeProto.GRAPHS:
                children.extend(attribute.graphs)
    return children


def _iter_all_child_graphs(graph: GraphProto) -> list[GraphProto]:
    """Return all direct child graphs, including those ORT skips under blocked nodes."""
    from onnx import AttributeProto

    children: list[GraphProto] = []
    for node in getattr(graph, "node", []):
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                children.append(attribute.g)
            elif attribute.type == AttributeProto.GRAPHS:
                children.extend(attribute.graphs)
    return children


def _iter_all_child_graphs_from_node(node: NodeProto) -> list[GraphProto]:
    """Return all child graphs attached to a node."""
    return [
        child for attribute in node.attribute for child in _iter_graphs_from_attribute(attribute)
    ]


def _iter_graphs_from_attribute(attribute: AttributeProto) -> list[GraphProto]:
    """Return graphs carried by one node attribute."""
    from onnx import AttributeProto as ONNXAttributeProto

    if attribute.type == ONNXAttributeProto.GRAPH:
        return [attribute.g]
    if attribute.type == ONNXAttributeProto.GRAPHS:
        return list(attribute.graphs)
    return []


def _ort_traversed_attributes(model: ModelProto, blocked_ops: set[str]) -> list[AttributeProto]:
    """Return attributes ORT's FP16 BFS processes."""
    return [
        attribute
        for graph in _ort_traversed_graphs(model, list(blocked_ops))
        for node in graph.node
        if not _ort_skips_node_attributes(node, blocked_ops)
        for attribute in node.attribute
    ]


def _descendant_has_free_consumer(graph: GraphProto, name: str, blocked_ops: set[str]) -> bool:
    """Whether a traversed descendant consumes an outer name without shadowing it."""
    if _graph_defines_name(graph, name):
        return False
    if _graph_node_consumes_name(graph, name):
        return True
    return any(
        _descendant_has_free_consumer(child, name, blocked_ops)
        for child in _iter_ort_child_graphs(graph, blocked_ops)
    )


def _descendant_has_node_reference(graph: GraphProto, name: str, blocked_ops: set[str]) -> bool:
    """Whether any ORT-traversed descendant mentions a name globally mapped by ORT."""
    if _graph_keep_io_mapping_references_name(graph, name):
        return True
    return any(
        _descendant_has_node_reference(child, name, blocked_ops)
        for child in _iter_ort_child_graphs(graph, blocked_ops)
    )


def _descendant_has_free_consumer_in_any_graph(graph: GraphProto, name: str) -> bool:
    """Whether any descendant consumes an outer name without shadowing it."""
    if _graph_defines_name(graph, name):
        return False
    if _graph_node_consumes_name(graph, name):
        return True
    return any(
        _descendant_has_free_consumer_in_any_graph(child, name)
        for child in _iter_all_child_graphs(graph)
    )


def _has_blocked_free_consumer(graph: GraphProto, name: str, blocked_ops: set[str]) -> bool:
    """Whether an ORT-skipped child graph can still capture an outer initializer."""
    for node in getattr(graph, "node", []):
        children = _iter_all_child_graphs_from_node(node)
        if _ort_skips_node_attributes(node, blocked_ops):
            if any(_descendant_has_free_consumer_in_any_graph(child, name) for child in children):
                return True
            continue
        if any(
            not _graph_defines_name(child, name)
            and _has_blocked_free_consumer(child, name, blocked_ops)
            for child in children
        ):
            return True
    return False


def _lexical_binding_owner_id(
    graph: GraphProto,
    name: str,
    parents: dict[int, GraphProto | None],
    generated_top_names: set[str],
) -> int | None:
    """Resolve a tensor name to its defining graph, including virtual ORT I/O aliases."""
    current: GraphProto | None = graph
    while current is not None:
        parent = parents.get(id(current))
        if _graph_defines_name(current, name) or (parent is None and name in generated_top_names):
            return id(current)
        current = parent
    return None


def _lexical_binding_owner(
    graph: GraphProto,
    name: str,
    parents: dict[int, GraphProto | None],
) -> GraphProto | None:
    """Resolve a name to its defining graph."""
    current: GraphProto | None = graph
    while current is not None:
        if _graph_defines_name(current, name):
            return current
        current = parents.get(id(current))
    return None


def _graph_free_references(graph: GraphProto) -> set[str]:
    """Return values referenced by a nested graph but defined in an outer scope."""
    local_names = {value.name for value in getattr(graph, "input", []) if value.name}
    local_names.update(
        initializer.name for initializer in getattr(graph, "initializer", []) if initializer.name
    )
    local_names.update(
        sparse.values.name
        for sparse in getattr(graph, "sparse_initializer", [])
        if sparse.values.name
    )
    local_names.update(
        output_name
        for node in getattr(graph, "node", [])
        for output_name in node.output
        if output_name
    )

    references = {
        input_name for node in getattr(graph, "node", []) for input_name in node.input if input_name
    }
    references.update(output.name for output in getattr(graph, "output", []) if output.name)
    for node in getattr(graph, "node", []):
        for child in _iter_all_child_graphs_from_node(node):
            references.update(_graph_free_references(child))
    return references - local_names


def _ort_keep_io_name_mapping(
    model: ModelProto, *, keep_io_types: bool
) -> tuple[dict[str, str], set[str]]:
    """Return ORT's global top-level I/O tensor mapping and generated Cast names."""
    from onnx import TensorProto

    if not keep_io_types:
        return {}, set()

    name_mapping: dict[str, str] = {}
    io_casts: set[str] = set()
    for io_kind, values in (
        ("input", getattr(model.graph, "input", [])),
        ("output", getattr(model.graph, "output", [])),
    ):
        for value_index, value in enumerate(values):
            if (
                not value.type.HasField("tensor_type")
                or value.type.tensor_type.elem_type != TensorProto.FLOAT
            ):
                continue
            name_mapping[value.name] = f"graph_{io_kind}_cast_{value_index}"
            io_casts.add(f"graph_{io_kind}_cast{value_index}")
    return name_mapping, io_casts


def _format_data_type(data_type: int) -> str:
    """Format ONNX tensor data type values for diagnostics."""
    from onnx import TensorProto

    try:
        return TensorProto.DataType.Name(data_type)
    except ValueError:
        return str(data_type)


def _node_dependencies(node: NodeProto) -> set[str]:
    """Return explicit inputs and outer values captured by the node's subgraphs."""
    dependencies = {input_name for input_name in node.input if input_name}
    for child in _iter_all_child_graphs_from_node(node):
        dependencies.update(_graph_free_references(child))
    return dependencies


def _graph_topological_sort(graph: GraphProto) -> None:
    """Topologically sort nodes while treating dense and sparse initializers as inputs."""
    deps = {initializer.name for initializer in getattr(graph, "initializer", [])}
    deps.update(sparse.values.name for sparse in getattr(graph, "sparse_initializer", []))
    deps.update(value.name for value in getattr(graph, "input", []))
    node_dependencies = [_node_dependencies(node) for node in graph.node]

    sorted_indices: set[int] = set()
    sorted_nodes = []
    last_blocked_node = None
    previous_count = -1
    while len(sorted_indices) != len(graph.node):
        if len(sorted_indices) == previous_count:
            break
        previous_count = len(sorted_indices)
        for node_index, node in enumerate(graph.node):
            if node_index in sorted_indices:
                continue
            if node_dependencies[node_index] <= deps:
                sorted_nodes.append(node)
                sorted_indices.add(node_index)
                deps.update(output for output in node.output if output)
            else:
                last_blocked_node = node.name

    if len(sorted_indices) != len(graph.node):
        msg = (
            "Graph is not a DAG: "
            f"len(sorted_node_set)={len(sorted_indices)}, "
            f"len(graph.node)={len(graph.node)}, "
            f"failed at node {last_blocked_node}"
        )
        raise RuntimeError(msg)

    del graph.node[:]
    graph.node.extend(sorted_nodes)
