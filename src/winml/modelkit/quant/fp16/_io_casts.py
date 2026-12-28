# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Keep-IO name mapping, global ValueInfo scope checks, and IO cast collision handling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._graph import (
    _all_graphs,
    _effective_blocked_ops,
    _graph_defines_name,
    _graph_keep_io_mapping_declares_name,
    _graph_tensor_names,
    _iter_all_child_graphs,
    _iter_ort_child_graphs,
    _lexical_binding_owner_id,
    _ort_graphs_with_parents,
    _ort_inference_preflight_model,
    _ort_keep_io_name_mapping,
    _ort_traversed_graphs,
)
from ._initializers import _initializer_tracking_analysis
from ._precision import _binding_converts_to_fp16
from ._schema import (
    _all_node_names,
    _binding_has_precision_coupled_consumer,
    _binding_has_unconverted_payload_consumer,
    _graph_processed_node_references_name,
    _node_expects_fp32_input,
    _node_is_conversion_neutral,
    _type_proto_enters_ort_global_list,
    _value_info_enters_ort_global_list,
)


if TYPE_CHECKING:
    from onnx import (
        GraphProto,
        ModelProto,
        NodeProto,
    )


def _descendant_has_shadowed_node_reference(
    model: ModelProto,
    graph: GraphProto,
    name: str,
    blocked_ops: set[str],
    io_casts: set[str],
    *,
    shadowed: bool = False,
) -> bool:
    """Whether a traversed descendant uses a local name ORT would globally rewrite."""
    shadowed = (
        shadowed
        or _graph_defines_name(graph, name)
        or _graph_keep_io_mapping_declares_name(graph, name)
    )
    if shadowed and (
        any(
            value.name == name and _type_proto_enters_ort_global_list(value.type)
            for value in graph.input
        )
        or _graph_processed_node_references_name(model, graph, name, io_casts)
    ):
        return True
    return any(
        _descendant_has_shadowed_node_reference(
            model,
            child,
            name,
            blocked_ops,
            io_casts,
            shadowed=shadowed,
        )
        for child in _iter_ort_child_graphs(graph, blocked_ops)
    )


def _descendant_has_shadowed_mapped_alias(
    model: ModelProto,
    graph: GraphProto,
    source_name: str,
    mapped_name: str,
    blocked_ops: set[str],
    io_casts: set[str],
    *,
    mapped_name_shadowed: bool = False,
) -> bool:
    """Whether mapping a free capture would bind it to a nested target alias."""
    mapped_name_shadowed = mapped_name_shadowed or _graph_defines_name(graph, mapped_name)
    if mapped_name_shadowed and _graph_processed_node_references_name(
        model, graph, source_name, io_casts
    ):
        return True
    return any(
        _descendant_has_shadowed_mapped_alias(
            model,
            child,
            source_name,
            mapped_name,
            blocked_ops,
            io_casts,
            mapped_name_shadowed=mapped_name_shadowed,
        )
        for child in _iter_ort_child_graphs(graph, blocked_ops)
    )


def _reject_unpreserved_float_container_io(model: ModelProto, *, keep_io_types: bool) -> None:
    """Reject FLOAT container I/O that ORT cannot preserve."""
    if not keep_io_types:
        return
    names = sorted(
        value.name
        for values in (
            getattr(model.graph, "input", []),
            getattr(model.graph, "output", []),
        )
        for value in values
        if value.type.WhichOneof("value") != "tensor_type"
        and _type_proto_enters_ort_global_list(value.type)
    )
    if names:
        joined_names = ", ".join(names)
        msg = (
            f"keep_io_types cannot preserve FLOAT container graph I/O: {joined_names}; "
            "convert with keep_io_types=False or expose tensor I/O."
        )
        raise RuntimeError(msg)


def _reject_shared_keep_io_names(model: ModelProto, *, keep_io_types: bool) -> None:
    """Reject FLOAT input/output aliases that overwrite ORT's global I/O map."""
    from onnx import TensorProto

    if not keep_io_types:
        return
    float_inputs = {
        value.name
        for value in getattr(model.graph, "input", [])
        if value.type.HasField("tensor_type")
        and value.type.tensor_type.elem_type == TensorProto.FLOAT
    }
    float_output_names = [
        value.name
        for value in getattr(model.graph, "output", [])
        if value.type.HasField("tensor_type")
        and value.type.tensor_type.elem_type == TensorProto.FLOAT
    ]
    repeated_outputs = sorted(
        name for name in set(float_output_names) if float_output_names.count(name) > 1
    )
    if repeated_outputs:
        names = ", ".join(repeated_outputs)
        msg = (
            "Top-level repeated FLOAT output names cannot be safely converted with "
            f"keep_io_types=True; ORT overwrites their generated aliases: {names}."
        )
        raise RuntimeError(msg)
    float_outputs = set(float_output_names)
    shared_names = float_inputs & float_outputs
    if shared_names:
        names = ", ".join(sorted(shared_names))
        msg = (
            "Top-level FLOAT names used as both input and output cannot be "
            "safely converted with keep_io_types=True; ORT's global I/O "
            f"mapping overwrites entries: {names}."
        )
        raise RuntimeError(msg)


def _reject_scope_unsafe_keep_io_mappings(
    model: ModelProto,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
) -> None:
    """Reject nested shadowing that ORT's global keep-I/O name mapping corrupts."""
    name_mapping, io_casts = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    for name, mapped_name in name_mapping.items():
        if any(
            _descendant_has_shadowed_node_reference(model, child, name, blocked_ops, io_casts)
            for child in _iter_ort_child_graphs(model.graph, blocked_ops)
        ):
            msg = (
                f"Top-level keep_io_types name '{name}' is referenced by a "
                "traversed nested graph with the same local name; ORT's "
                "I/O name mapping is not scope-aware."
            )
            raise RuntimeError(msg)
        if any(
            _descendant_has_shadowed_mapped_alias(
                model,
                child,
                name,
                mapped_name,
                blocked_ops,
                io_casts,
            )
            for child in _iter_ort_child_graphs(model.graph, blocked_ops)
        ):
            msg = (
                f"Top-level keep_io_types name '{name}' maps to generated alias "
                f"'{mapped_name}', but a traversed nested graph binds that alias "
                "locally; ORT's I/O name mapping would change the captured value."
            )
            raise RuntimeError(msg)


def _ort_global_value_info_bindings(
    model: ModelProto,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
    graphs: list[GraphProto],
    parents: dict[int, GraphProto | None],
) -> tuple[dict[str, int | None], dict[str, str], set[str], dict[str, str]]:
    """Simulate the first lexical owner ORT registers for global value metadata."""
    from onnx import TensorProto

    first_owner: dict[str, int | None] = {}
    first_type_kind: dict[str, str] = {}
    generated_top_names: set[str] = set()
    name_mapping, io_casts = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    if keep_io_types:
        for io_kind, values in (
            ("input", getattr(model.graph, "input", [])),
            ("output", getattr(model.graph, "output", [])),
        ):
            for value_index, value in enumerate(values):
                if (
                    value.type.HasField("tensor_type")
                    and value.type.tensor_type.elem_type == TensorProto.FLOAT
                ):
                    generated_name = f"graph_{io_kind}_cast_{value_index}"
                    generated_top_names.add(generated_name)
                    first_owner.setdefault(generated_name, id(model.graph))
                    first_type_kind.setdefault(generated_name, "tensor_type")

    graph_io_to_skip = set(name_mapping)
    for graph in graphs:
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
        ):
            for value_info in values:
                if (
                    value_info.name not in graph_io_to_skip
                    and _value_info_enters_ort_global_list(value_info)
                    and value_info.name not in first_owner
                ):
                    first_owner[value_info.name] = _lexical_binding_owner_id(
                        graph,
                        value_info.name,
                        parents,
                        generated_top_names,
                    )
                    first_type_kind[value_info.name] = value_info.type.WhichOneof("value") or ""

    initializer_owners: dict[str, int] = {}
    fp16_initializers: set[str] = set()
    for graph in graphs:
        for initializer in getattr(graph, "initializer", []):
            if initializer.data_type == TensorProto.FLOAT:
                initializer_owners[initializer.name] = id(graph)
        for node in getattr(graph, "node", []):
            if node.name in io_casts:
                continue
            for input_index, original_name in enumerate(node.input):
                input_name = name_mapping.get(original_name, original_name)
                if input_name in initializer_owners and not _node_expects_fp32_input(
                    node, input_index, blocked_ops
                ):
                    fp16_initializers.add(input_name)

    for name, owner in initializer_owners.items():
        if name in fp16_initializers:
            first_owner.setdefault(name, owner)
            first_type_kind.setdefault(name, "tensor_type")
    return first_owner, name_mapping, generated_top_names, first_type_kind


def _reject_scope_unsafe_value_info_lookups(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> None:
    """Reject late Casts that ORT resolves through the wrong global metadata."""
    blocked_ops = _effective_blocked_ops(op_block_list)
    graphs, parents = _ort_graphs_with_parents(model, blocked_ops)
    first_owner, name_mapping, generated_top_names, first_type_kind = (
        _ort_global_value_info_bindings(
            model,
            keep_io_types=keep_io_types,
            blocked_ops=blocked_ops,
            graphs=graphs,
            parents=parents,
        )
    )
    _, _, fp16_initializers, _, _ = _initializer_tracking_analysis(
        model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
        graphs=graphs,
        parents=parents,
    )
    owners_by_id = {id(graph): graph for graph in graphs}

    def lookup_preserves_top_binding(graph: GraphProto, name: str) -> bool:
        intended_owner = _lexical_binding_owner_id(graph, name, parents, generated_top_names)
        top_owner = _lexical_binding_owner_id(model.graph, name, parents, generated_top_names)
        return (
            intended_owner is not None
            and intended_owner == top_owner
            and first_owner[name] == intended_owner
        )

    def binding_converts_to_fp16(graph: GraphProto, name: str) -> bool:
        owner_id = _lexical_binding_owner_id(graph, name, parents, generated_top_names)
        owner = owners_by_id.get(owner_id) if owner_id is not None else None
        if owner is None or any(
            sparse.values.name == name for sparse in getattr(owner, "sparse_initializer", [])
        ):
            return False
        return _binding_converts_to_fp16(
            model,
            owner,
            name,
            keep_io_types=keep_io_types,
            blocked_ops=blocked_ops,
            name_mapping=name_mapping,
            fp16_initializers=fp16_initializers,
            parents=parents,
        )

    reserved_late_tensors: set[str] = set()
    reserved_late_nodes: set[str] = set()
    existing_top_tensors = _graph_tensor_names(model.graph) | generated_top_names
    _, generated_io_nodes = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    existing_top_nodes = {
        node.name for node in getattr(model.graph, "node", []) if node.name
    } | generated_io_nodes

    def reserve_late_tensor(
        graph: GraphProto,
        node: NodeProto,
        io_kind: str,
        value_index: int,
    ) -> None:
        tensor_name = f"{node.name}_{io_kind}_cast_{value_index}"
        node_name = f"{node.name}_{io_kind}_cast{value_index}"
        shadowed = False
        current = graph
        while current is not model.graph:
            if _graph_defines_name(current, tensor_name):
                shadowed = True
                break
            parent = parents.get(id(current))
            if parent is None:
                break
            current = parent
        if tensor_name in existing_top_tensors or tensor_name in reserved_late_tensors or shadowed:
            msg = (
                f"ORT late Cast tensor '{tensor_name}' for node '{node.name}' "
                "collides with an existing or generated lexical binding."
            )
            raise RuntimeError(msg)
        if node_name in existing_top_nodes or node_name in reserved_late_nodes:
            msg = (
                f"ORT late Cast node '{node_name}' for node '{node.name}' "
                "collides with an existing or generated top-level node."
            )
            raise RuntimeError(msg)
        reserved_late_tensors.add(tensor_name)
        reserved_late_nodes.add(node_name)

    for graph in graphs:
        for node in getattr(graph, "node", []):
            for input_index, original_name in enumerate(node.input):
                if not _node_expects_fp32_input(node, input_index, blocked_ops):
                    continue
                input_name = name_mapping.get(original_name, original_name)
                if input_name not in first_owner:
                    if binding_converts_to_fp16(graph, input_name):
                        msg = (
                            "ORT cannot add a required precision-boundary Cast "
                            f"for blocked or mixed-type node '{node.name}' input "
                            f"'{input_name}' because of missing FLOAT metadata."
                        )
                        raise RuntimeError(msg)
                    continue
                if not lookup_preserves_top_binding(graph, input_name):
                    scope = "nested " if graph is not model.graph else ""
                    msg = (
                        "ORT's global value-info lookup for blocked or mixed-type "
                        f"{scope}node '{node.name}' cannot preserve the lexical input "
                        f"binding for '{input_name}'."
                    )
                    raise RuntimeError(msg)
                if first_type_kind[input_name] != "tensor_type":
                    msg = (
                        "ORT's late Cast path only supports tensor values; "
                        f"blocked or mixed-type node '{node.name}' resolves "
                        f"non-tensor input '{input_name}'."
                    )
                    raise RuntimeError(msg)
                reserve_late_tensor(graph, node, "input", input_index)

            if node.op_type not in blocked_ops:
                continue
            for output_index, original_name in enumerate(node.output):
                output_name = name_mapping.get(original_name, original_name)
                if not output_name:
                    continue
                if output_name not in first_owner:
                    if _binding_has_precision_coupled_consumer(
                        model, graph, output_name, blocked_ops
                    ):
                        msg = (
                            "ORT cannot add a required precision-boundary Cast "
                            f"for blocked node '{node.name}' output '{output_name}' "
                            "because of missing FLOAT metadata."
                        )
                        raise RuntimeError(msg)
                    continue
                if not lookup_preserves_top_binding(graph, output_name):
                    scope = "nested " if graph is not model.graph else ""
                    msg = (
                        "ORT's global value-info lookup for blocked or mixed-type "
                        f"{scope}node '{node.name}' cannot preserve the lexical output "
                        f"binding for '{output_name}'."
                    )
                    raise RuntimeError(msg)
                if first_type_kind[output_name] != "tensor_type":
                    msg = (
                        "ORT's late Cast path only supports tensor values; "
                        f"blocked node '{node.name}' resolves non-tensor output "
                        f"'{output_name}'."
                    )
                    raise RuntimeError(msg)
                if _binding_has_unconverted_payload_consumer(
                    model, graph, output_name, blocked_ops
                ):
                    msg = (
                        f"ORT's FP16 boundary for blocked node '{node.name}' "
                        f"output '{output_name}' conflicts with an unconverted "
                        "container payload declaration."
                    )
                    raise RuntimeError(msg)
                reserve_late_tensor(graph, node, "output", output_index)


def _rename_generated_io_cast_name_collisions(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> None:
    """Free ORT's I/O Cast names without changing public I/O or tensor bindings.

    Only top-level internal tensors are renamed. Captures are updated in all
    descendant graphs, including blocked graphs, but local definitions shadow
    the rename. Public I/O collisions are left to the existing rejection guard.
    Inferred types select reserved names and conversion-relevant nodes without
    copying inferred metadata back into the model.
    """
    if not keep_io_types:
        return

    inferred_model = _ort_inference_preflight_model(model)
    name_mapping, reserved_nodes = _ort_keep_io_name_mapping(
        inferred_model, keep_io_types=keep_io_types
    )
    reserved_tensors = set(name_mapping.values())
    public_names = {
        value.name
        for values in (getattr(model.graph, "input", []), getattr(model.graph, "output", []))
        for value in values
    }
    if reserved_tensors & public_names:
        return

    tensor_collisions = reserved_tensors & _graph_tensor_names(model.graph)
    nodes_to_rename = [
        node
        for graph, inferred_graph in zip(
            _ort_traversed_graphs(model, op_block_list),
            _ort_traversed_graphs(inferred_model, op_block_list),
            strict=True,
        )
        for node, inferred_node in zip(graph.node, inferred_graph.node, strict=True)
        if node.name in reserved_nodes
        and not _node_is_conversion_neutral(inferred_model, inferred_graph, inferred_node)
    ]
    if not tensor_collisions and not nodes_to_rename:
        return

    graphs = _all_graphs(model)
    occupied_names = reserved_nodes | reserved_tensors
    for graph in graphs:
        occupied_names.update(_graph_tensor_names(graph))
        occupied_names.update(node.name for node in getattr(graph, "node", []))
        for annotation in getattr(graph, "quantization_annotation", []):
            occupied_names.add(annotation.tensor_name)
            occupied_names.update(entry.value for entry in annotation.quant_parameter_tensor_names)

    def allocate_name(name: str) -> str:
        suffix = 1
        candidate = f"{name}__existing_{suffix}"
        while candidate in occupied_names:
            suffix += 1
            candidate = f"{name}__existing_{suffix}"
        occupied_names.add(candidate)
        return candidate

    tensor_renames = {name: allocate_name(name) for name in sorted(tensor_collisions)}
    node_renames = [(node, allocate_name(node.name)) for node in nodes_to_rename]
    graph_renames = [(model.graph, tensor_renames)]
    for graph, renames in graph_renames:
        for child in _iter_all_child_graphs(graph):
            child_renames = {
                name: replacement
                for name, replacement in renames.items()
                if not _graph_defines_name(child, name)
            }
            if child_renames:
                graph_renames.append((child, child_renames))

    for graph, renames in graph_renames:
        for node in getattr(graph, "node", []):
            for values in (node.input, node.output):
                for index, name in enumerate(values):
                    if name in renames:
                        values[index] = renames[name]
        for values in (
            getattr(graph, "input", []),
            getattr(graph, "output", []),
            getattr(graph, "value_info", []),
            getattr(graph, "initializer", []),
        ):
            for value in values:
                if value.name in renames:
                    value.name = renames[value.name]
        for sparse in getattr(graph, "sparse_initializer", []):
            if sparse.values.name in renames:
                sparse.values.name = renames[sparse.values.name]
        for annotation in getattr(graph, "quantization_annotation", []):
            if annotation.tensor_name in renames:
                annotation.tensor_name = renames[annotation.tensor_name]
            for entry in annotation.quant_parameter_tensor_names:
                if entry.value in renames:
                    entry.value = renames[entry.value]
    for node, replacement in node_renames:
        node.name = replacement


def _reject_generated_io_cast_name_collisions(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> None:
    """Reject names that collide with ORT's deterministic top-level I/O Casts."""
    from onnx import TensorProto

    if not keep_io_types:
        return

    tensor_names = _graph_tensor_names(model.graph)
    node_names = _all_node_names(model, op_block_list)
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
            generated_tensor = f"graph_{io_kind}_cast_{value_index}"
            generated_node = f"graph_{io_kind}_cast{value_index}"
            collisions = [
                name
                for name, existing_names in (
                    (generated_tensor, tensor_names),
                    (generated_node, node_names),
                )
                if name in existing_names
            ]
            if collisions:
                msg = (
                    "FP16 conversion cannot safely allocate ORT "
                    f"{io_kind} Cast names for '{value.name}'; existing names "
                    f"collide: {', '.join(collisions)}."
                )
                raise RuntimeError(msg)
