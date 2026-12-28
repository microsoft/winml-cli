# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Initializer output handling, external weight internalization, and sparse FP16 repair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from ._graph import (
    _all_graphs,
    _descendant_has_free_consumer,
    _descendant_has_node_reference,
    _effective_blocked_ops,
    _format_data_type,
    _graph_node_consumes_name,
    _has_blocked_free_consumer,
    _iter_all_child_graphs_from_node,
    _iter_ort_child_graphs,
    _ort_graphs_with_parents,
    _ort_keep_io_name_mapping,
    _ort_traversed_graphs,
    _tensor_data_is_loaded,
)
from ._schema import (
    _node_expects_fp32_input,
    _sparse_initializer_consumer_types,
    _value_info_enters_ort_global_list,
)


if TYPE_CHECKING:
    from onnx import (
        GraphProto,
        ModelProto,
        TensorProto,
    )


@dataclass(frozen=True)
class _InitializerOutput:
    """A graph output supplied directly by an initializer in an ORT-traversed graph."""

    graph_index: int
    name: str
    output_index: int
    has_consumers: bool


def _direct_initializer_outputs_in_graph(
    graph: GraphProto,
    *,
    data_types: set[int] | None = None,
) -> list[TensorProto]:
    """Return direct graph-output initializers, optionally filtered by data type."""
    if not hasattr(graph, "output") or not hasattr(graph, "initializer"):
        return []

    produced = {name for node in getattr(graph, "node", []) for name in node.output if name}
    output_names = {output.name for output in graph.output}
    return [
        initializer
        for initializer in graph.initializer
        if initializer.name in output_names
        and initializer.name not in produced
        and (data_types is None or initializer.data_type in data_types)
    ]


def _direct_initializer_outputs(
    model: ModelProto,
    *,
    data_types: set[int] | None = None,
    graphs: list[GraphProto] | None = None,
) -> list[TensorProto]:
    """Return direct initializer-backed outputs across the requested graph scopes."""
    return [
        initializer
        for graph in (graphs if graphs is not None else _all_graphs(model))
        for initializer in _direct_initializer_outputs_in_graph(graph, data_types=data_types)
    ]


def _has_nested_initializer_outputs(model: ModelProto, op_block_list: list[str] | None) -> bool:
    """Whether any traversed nested graph output is supplied directly by a FLOAT initializer."""
    from onnx import TensorProto

    return any(
        _direct_initializer_outputs_in_graph(graph, data_types={TensorProto.FLOAT})
        for graph in _ort_traversed_graphs(model, op_block_list)[1:]
    )


def _has_float_sparse_initializers(model: ModelProto, op_block_list: list[str] | None) -> bool:
    """Whether any ORT-traversed graph has sparse FLOAT initializer values."""
    from onnx import TensorProto

    return any(
        sparse.values.data_type == TensorProto.FLOAT
        for graph in _ort_traversed_graphs(model, op_block_list)
        for sparse in getattr(graph, "sparse_initializer", [])
    )


def _reject_sparse_initializer_tensor_metadata(
    model: ModelProto, op_block_list: list[str] | None
) -> None:
    """Reject sparse initializer metadata that conflicts with ONNX sparse typing."""
    for graph in _ort_traversed_graphs(model, op_block_list):
        sparse_names = {sparse.values.name for sparse in getattr(graph, "sparse_initializer", [])}
        if not sparse_names:
            continue
        for value_info in (
            *getattr(graph, "input", []),
            *getattr(graph, "output", []),
            *getattr(graph, "value_info", []),
        ):
            if value_info.name in sparse_names and value_info.type.HasField("tensor_type"):
                graph_name = graph.name or "<unnamed>"
                msg = (
                    f"Sparse initializer '{graph_name}.{value_info.name}' has "
                    "tensor_type metadata; sparse initializer metadata must use "
                    "sparse_tensor_type."
                )
                raise RuntimeError(msg)


def _reject_duplicate_float_initializer_names(
    model: ModelProto, op_block_list: list[str] | None
) -> None:
    """Reject FLOAT initializer names that ORT's global conversion map cannot scope."""
    from onnx import TensorProto

    seen: set[str] = set()
    duplicates: set[str] = set()
    for graph in _ort_traversed_graphs(model, op_block_list):
        if not hasattr(graph, "initializer"):
            continue
        for initializer in graph.initializer:
            if initializer.data_type != TensorProto.FLOAT:
                continue
            if initializer.name in seen:
                duplicates.add(initializer.name)
            else:
                seen.add(initializer.name)
    if duplicates:
        names = ", ".join(sorted(duplicates))
        msg = (
            "FP16 conversion cannot safely process duplicate FLOAT initializer "
            f"names across graph scopes: {names}."
        )
        raise RuntimeError(msg)


def _input_resolves_to_initializer(
    graph: GraphProto,
    name: str,
    owner: GraphProto,
    parents: dict[int, GraphProto | None],
) -> bool:
    """Whether a graph-local input name resolves to the requested initializer."""
    current: GraphProto | None = graph
    while current is not None:
        if any(initializer.name == name for initializer in getattr(current, "initializer", [])):
            return current is owner
        if (
            any(value.name == name for value in getattr(current, "input", []))
            or any(
                sparse.values.name == name for sparse in getattr(current, "sparse_initializer", [])
            )
            or any(
                output_name == name
                for node in getattr(current, "node", [])
                for output_name in node.output
                if output_name
            )
        ):
            return False
        current = parents.get(id(current))
    return False


def _initializer_tracking_analysis(
    model: ModelProto,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
    graphs: list[GraphProto],
    parents: dict[int, GraphProto | None],
) -> tuple[dict[str, GraphProto], set[str], set[str], set[str], set[str]]:
    """Model ORT and lexical FLOAT initializer conversion decisions."""
    from onnx import TensorProto

    name_mapping, io_casts = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    owners: dict[str, GraphProto] = {}
    ort_fp16_initializers: set[str] = set()
    lexical_fp16_initializers: set[str] = set()
    mismatched_names: set[str] = set()
    converted_initializer_inputs: set[str] = set()
    for graph in graphs:
        float_initializers = {
            initializer.name: initializer
            for initializer in getattr(graph, "initializer", [])
            if initializer.data_type == TensorProto.FLOAT
        }
        owners.update(dict.fromkeys(float_initializers, graph))
        converted_initializer_inputs.update(
            value.name
            for value in getattr(graph, "input", [])
            if value.name in float_initializers
            and value.name not in name_mapping
            and value.type.HasField("tensor_type")
            and value.type.tensor_type.elem_type == TensorProto.FLOAT
        )
        if not keep_io_types or graph is not model.graph:
            lexical_fp16_initializers.update(
                initializer.name
                for initializer in _direct_initializer_outputs_in_graph(
                    graph, data_types={TensorProto.FLOAT}
                )
                if not _initializer_output_has_consumers(graph, initializer.name, blocked_ops)
            )
        for node in getattr(graph, "node", []):
            if node.name in io_casts:
                continue
            for input_index, original_input_name in enumerate(node.input):
                input_name = name_mapping.get(original_input_name, original_input_name)
                owner = owners.get(input_name)
                if owner is None:
                    continue
                uses_fp16 = not _node_expects_fp32_input(node, input_index, blocked_ops)
                if uses_fp16:
                    ort_fp16_initializers.add(input_name)
                if _input_resolves_to_initializer(graph, input_name, owner, parents):
                    if uses_fp16:
                        lexical_fp16_initializers.add(input_name)
                else:
                    mismatched_names.add(input_name)
    return (
        owners,
        ort_fp16_initializers,
        lexical_fp16_initializers,
        mismatched_names,
        converted_initializer_inputs,
    )


def _reject_scope_unsafe_initializer_tracking(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> None:
    """Reject lexical conflation only when it changes initializer conversion."""
    from onnx import TensorProto

    blocked_ops = _effective_blocked_ops(op_block_list)
    graphs, parents = _ort_graphs_with_parents(model, blocked_ops)
    (
        owners,
        ort_fp16_initializers,
        lexical_fp16_initializers,
        mismatched_names,
        converted_initializer_inputs,
    ) = _initializer_tracking_analysis(
        model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
        graphs=graphs,
        parents=parents,
    )

    unsafe_names = sorted(
        name
        for name in mismatched_names
        if (name in ort_fp16_initializers) != (name in lexical_fp16_initializers)
        and (
            _initializer_output_has_consumers(owners[name], name, blocked_ops)
            or any(
                value.name == name
                for value in (
                    *getattr(owners[name], "input", []),
                    *getattr(owners[name], "output", []),
                )
            )
        )
    )
    if unsafe_names:
        names = ", ".join(unsafe_names)
        msg = (
            f"FLOAT initializer names are consumed through different lexical "
            f"bindings and change ORT's conversion decision: {names}; ORT's "
            "initializer tracking is not scope-aware."
        )
        raise RuntimeError(msg)
    divergent_inputs = sorted(
        converted_initializer_inputs - ort_fp16_initializers - lexical_fp16_initializers
    )
    if divergent_inputs:
        names = ", ".join(divergent_inputs)
        msg = (
            "FLOAT initializer-backed graph input declarations convert to FP16 "
            f"while their default initializers remain FLOAT: {names}."
        )
        raise RuntimeError(msg)

    name_mapping, _ = _ort_keep_io_name_mapping(model, keep_io_types=keep_io_types)
    repaired_outputs = {
        initializer.name
        for graph in graphs
        if not keep_io_types or graph is not model.graph
        for initializer in _direct_initializer_outputs_in_graph(
            graph, data_types={TensorProto.FLOAT}
        )
        if not _initializer_output_has_consumers(graph, initializer.name, blocked_ops)
    }
    incompatible_metadata = sorted(
        name
        for name, owner in owners.items()
        if name not in ort_fp16_initializers
        and name not in repaired_outputs
        and name not in name_mapping
        and any(
            value.name == name and _value_info_enters_ort_global_list(value)
            for values in (
                getattr(owner, "input", []),
                getattr(owner, "output", []),
                getattr(owner, "value_info", []),
            )
            for value in values
        )
    )
    if incompatible_metadata:
        names = ", ".join(incompatible_metadata)
        msg = (
            "ORT converts FLOAT initializer metadata to FP16 while retaining "
            f"the initializer in FP32: {names}."
        )
        raise RuntimeError(msg)


def _reject_unloaded_external_initializer_outputs(
    model: ModelProto, op_block_list: list[str] | None
) -> None:
    """Reject direct FLOAT output initializers whose external data is not resident."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    for initializer in _direct_initializer_outputs(
        model,
        data_types={TensorProto.FLOAT},
        graphs=_ort_traversed_graphs(model, op_block_list),
    ):
        if uses_external_data(initializer) and not _tensor_data_is_loaded(initializer):
            msg = (
                f"Initializer-backed output '{initializer.name}' uses unloaded external data; "
                "load external weights before FP16 conversion."
            )
            raise RuntimeError(msg)


def _internalize_external_initializer_outputs(
    model: ModelProto, op_block_list: list[str] | None
) -> None:
    """Drop stale external metadata for resident direct output initializer data."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    for initializer in _direct_initializer_outputs(
        model,
        data_types={TensorProto.FLOAT},
        graphs=_ort_traversed_graphs(model, op_block_list),
    ):
        if uses_external_data(initializer):
            del initializer.external_data[:]
            initializer.data_location = TensorProto.DEFAULT


def _ort_converted_initializer_names(
    model: ModelProto,
    *,
    keep_io_types: bool,
    blocked_ops: set[str],
) -> set[str]:
    """Return FLOAT initializer names ORT selects for FP16 conversion."""
    graphs, parents = _ort_graphs_with_parents(model, blocked_ops)
    _, converted, _, _, _ = _initializer_tracking_analysis(
        model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
        graphs=graphs,
        parents=parents,
    )
    return converted


def _internalize_selected_external_initializers(
    model: ModelProto,
    names: set[str],
    op_block_list: list[str] | None,
) -> None:
    """Drop external metadata after selected weights are loaded in memory."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    for graph in _ort_traversed_graphs(model, op_block_list):
        for initializer in graph.initializer:
            if (
                initializer.name in names
                and initializer.data_type == TensorProto.FLOAT
                and uses_external_data(initializer)
            ):
                del initializer.external_data[:]
                initializer.data_location = TensorProto.DEFAULT


def _initializer_output_has_consumers(graph: GraphProto, name: str, blocked_ops: set[str]) -> bool:
    """Resolve direct-output initializer consumers using ONNX lexical scopes."""
    if _graph_node_consumes_name(graph, name):
        return True
    return any(
        _descendant_has_free_consumer(child, name, blocked_ops)
        for child in _iter_ort_child_graphs(graph, blocked_ops)
    )


def _capture_safe_initializer_outputs(
    model: ModelProto,
    *,
    keep_io_types: bool,
    op_block_list: list[str] | None,
) -> list[_InitializerOutput]:
    """Capture safe direct initializer outputs or fail before ORT mutates the model.

    Top-level shared outputs are allowed for pure-FP16 conversion when ORT
    converts their consumers consistently; keep-I/O conversion still rejects
    them because ORT rewrites consumer inputs to the generated output-cast alias.
    """
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    if not hasattr(model.graph, "input") or not hasattr(model.graph, "output"):
        return []

    blocked_ops = _effective_blocked_ops(op_block_list)
    traversed_graphs = _ort_traversed_graphs(model, op_block_list)

    captured: list[_InitializerOutput] = []
    for graph_index, graph in enumerate(traversed_graphs):
        produced = {name for node in getattr(graph, "node", []) for name in node.output if name}
        graph_inputs = {value.name for value in getattr(graph, "input", [])}
        initializers = {
            initializer.name: initializer for initializer in getattr(graph, "initializer", [])
        }
        for output_index, output in enumerate(getattr(graph, "output", [])):
            initializer = initializers.get(output.name)
            if (
                initializer is None
                or output.name in produced
                or initializer.data_type != TensorProto.FLOAT
            ):
                continue

            if output.name in graph_inputs:
                msg = (
                    f"Initializer-backed output '{output.name}' is also a graph input; "
                    "FP16 conversion cannot preserve overridable-initializer semantics."
                )
                raise RuntimeError(msg)
            has_consumers = _initializer_output_has_consumers(graph, output.name, blocked_ops)
            if keep_io_types and graph_index == 0 and has_consumers:
                msg = (
                    f"Initializer-backed output '{output.name}' has internal consumers; "
                    "FP16 conversion cannot safely preserve keep_io_types semantics."
                )
                raise RuntimeError(msg)
            if (
                keep_io_types
                and graph_index == 0
                and not has_consumers
                and any(
                    _descendant_has_node_reference(child, output.name, blocked_ops)
                    for child in _iter_ort_child_graphs(graph, blocked_ops)
                )
            ):
                msg = (
                    f"Initializer-backed output '{output.name}' is referenced by a "
                    "traversed nested graph with the same local name; ORT's "
                    "keep_io_types output mapping is not scope-aware."
                )
                raise RuntimeError(msg)
            if (not keep_io_types or graph_index != 0) and _has_blocked_free_consumer(
                graph, output.name, blocked_ops
            ):
                msg = (
                    f"Initializer-backed output '{output.name}' is captured by a "
                    "blocked subgraph; FP16 conversion cannot safely change its "
                    "initializer type while that subgraph remains FP32."
                )
                raise RuntimeError(msg)
            if uses_external_data(initializer) and not _tensor_data_is_loaded(initializer):
                msg = (
                    f"Initializer-backed output '{output.name}' uses unloaded external data; "
                    "load external weights before FP16 conversion."
                )
                raise RuntimeError(msg)

            captured.append(
                _InitializerOutput(graph_index, output.name, output_index, has_consumers)
            )
    return captured


def _initializer_data_type(graph: GraphProto, name: str) -> int:
    """Return the initializer data type for a captured output in its graph."""
    return next(value.data_type for value in graph.initializer if value.name == name)


def _set_direct_output_elem_type(graph: GraphProto, name: str, data_type: int) -> None:
    """Set a direct graph output's tensor element type."""
    for output in graph.output:
        if output.name == name and output.type.HasField("tensor_type"):
            output.type.tensor_type.elem_type = data_type
            return


def _convert_output_initializer_to_fp16(graph: GraphProto, name: str) -> None:
    """Convert a captured output's resident FLOAT initializer in place."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data
    from onnxruntime.transformers.float16 import convert_tensor_float_to_float16

    initializer = next(value for value in graph.initializer if value.name == name)
    if uses_external_data(initializer):
        del initializer.external_data[:]
        initializer.data_location = TensorProto.DEFAULT
    initializer.CopyFrom(cast("TensorProto", convert_tensor_float_to_float16(initializer)))


def _convert_sparse_initializer_to_fp16(graph: GraphProto, name: str) -> None:
    """Convert a sparse FLOAT initializer's values tensor to FLOAT16."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data
    from onnxruntime.transformers.float16 import convert_tensor_float_to_float16

    sparse_initializer = next(
        sparse for sparse in graph.sparse_initializer if sparse.values.name == name
    )
    if uses_external_data(sparse_initializer.values):
        del sparse_initializer.values.external_data[:]
        sparse_initializer.values.data_location = TensorProto.DEFAULT
    sparse_initializer.values.CopyFrom(
        cast("TensorProto", convert_tensor_float_to_float16(sparse_initializer.values))
    )
    for value_info in (
        *getattr(graph, "input", []),
        *getattr(graph, "output", []),
        *getattr(graph, "value_info", []),
    ):
        if (
            value_info.name == name
            and value_info.type.HasField("sparse_tensor_type")
            and value_info.type.sparse_tensor_type.elem_type == TensorProto.FLOAT
        ):
            value_info.type.sparse_tensor_type.elem_type = TensorProto.FLOAT16


def _has_sparse_graph_io(graph: GraphProto, name: str) -> bool:
    """Whether a sparse initializer name is part of graph input/output metadata."""
    return any(
        value_info.name == name and value_info.type.HasField("sparse_tensor_type")
        for value_info in (*getattr(graph, "input", []), *getattr(graph, "output", []))
    )


def _has_sparse_graph_output(graph: GraphProto, name: str) -> bool:
    """Whether a sparse initializer name is a graph output."""
    return any(
        value_info.name == name and value_info.type.HasField("sparse_tensor_type")
        for value_info in getattr(graph, "output", [])
    )


def _has_sparse_graph_input(graph: GraphProto, name: str) -> bool:
    """Whether a sparse initializer name is a graph input."""
    return any(
        value_info.name == name and value_info.type.HasField("sparse_tensor_type")
        for value_info in getattr(graph, "input", [])
    )


def _is_kept_top_level_sparse_edge(
    model: ModelProto, graph: GraphProto, name: str, *, keep_io_types: bool
) -> bool:
    """Whether a nested output feeds an unchanged public sparse output."""
    from onnx import TensorProto

    if not keep_io_types:
        return False
    current_graph = graph
    current_name = name
    visited: set[int] = set()
    while current_graph is not model.graph:
        if id(current_graph) in visited:
            return False
        visited.add(id(current_graph))
        output_index = next(
            (
                index
                for index, output in enumerate(getattr(current_graph, "output", []))
                if output.name == current_name
            ),
            None,
        )
        if output_index is None:
            return False
        parents = [
            (parent_graph, node)
            for parent_graph in _all_graphs(model)
            for node in getattr(parent_graph, "node", [])
            if any(child is current_graph for child in _iter_all_child_graphs_from_node(node))
        ]
        if len(parents) != 1:
            return False
        parent_graph, node = parents[0]
        if len(node.output) != len(current_graph.output) or output_index >= len(node.output):
            return False
        parent_name = node.output[output_index]
        if not parent_name or _graph_node_consumes_name(parent_graph, parent_name):
            return False
        current_graph = parent_graph
        current_name = parent_name
    return any(
        output.name == current_name
        and output.type.HasField("sparse_tensor_type")
        and output.type.sparse_tensor_type.elem_type == TensorProto.FLOAT
        for output in getattr(model.graph, "output", [])
    )


def _repair_sparse_float_initializers(
    model: ModelProto, op_block_list: list[str] | None, *, keep_io_types: bool
) -> None:
    """Convert sparse FLOAT initializers when ORT converted every consumer to FP16."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    blocked_ops = _effective_blocked_ops(op_block_list)
    for graph_index, graph in enumerate(_ort_traversed_graphs(model, op_block_list)):
        for sparse_initializer in getattr(graph, "sparse_initializer", []):
            values = sparse_initializer.values
            if values.data_type != TensorProto.FLOAT:
                continue
            has_fp16_consumer, has_fp32_consumer = _sparse_initializer_consumer_types(
                graph, values.name, blocked_ops
            )
            kept_sparse_edge = graph_index != 0 and _is_kept_top_level_sparse_edge(
                model,
                graph,
                values.name,
                keep_io_types=keep_io_types,
            )
            has_fp16_output = (
                (not keep_io_types or graph_index != 0)
                and _has_sparse_graph_output(graph, values.name)
                and not kept_sparse_edge
            )
            if (
                graph_index != 0
                and (has_fp16_consumer or has_fp16_output)
                and _has_sparse_graph_output(graph, values.name)
            ):
                msg = (
                    f"Sparse FLOAT initializer '{values.name}' is a nested sparse "
                    "graph output; FP16 conversion cannot safely propagate its type "
                    "through the parent graph edge."
                )
                raise RuntimeError(msg)
            if (has_fp16_consumer or has_fp16_output) and has_fp32_consumer:
                msg = (
                    f"Sparse FLOAT initializer '{values.name}' has both FP16 and "
                    "FP32 consumers after conversion; FP16 conversion cannot safely "
                    "choose one initializer type."
                )
                raise RuntimeError(msg)
            if not has_fp16_consumer and not has_fp16_output:
                continue
            if has_fp16_output and _has_sparse_graph_input(graph, values.name):
                msg = (
                    f"Sparse FLOAT initializer '{values.name}' is also sparse graph input "
                    "and output; FP16 conversion cannot preserve overridable-initializer "
                    "semantics."
                )
                raise RuntimeError(msg)
            if keep_io_types and _has_sparse_graph_io(graph, values.name):
                msg = (
                    f"Sparse FLOAT initializer '{values.name}' is also sparse graph I/O; "
                    "FP16 conversion cannot preserve keep_io_types semantics."
                )
                raise RuntimeError(msg)
            if uses_external_data(values) and not _tensor_data_is_loaded(values):
                msg = (
                    f"Sparse FLOAT initializer '{values.name}' uses unloaded external data; "
                    "load external weights before FP16 conversion."
                )
                raise RuntimeError(msg)
            _convert_sparse_initializer_to_fp16(graph, values.name)


def _internalize_output_initializer(graph: GraphProto, name: str) -> None:
    """Drop stale external metadata after resident bytes were loaded."""
    from onnx import TensorProto
    from onnx.external_data_helper import uses_external_data

    initializer = next(value for value in graph.initializer if value.name == name)
    if uses_external_data(initializer):
        del initializer.external_data[:]
        initializer.data_location = TensorProto.DEFAULT


def _validate_initializer_output_types(model: ModelProto) -> None:
    """Reject direct initializer-backed outputs whose declared type diverged."""
    mismatches: list[str] = []
    for graph in _all_graphs(model):
        if not hasattr(graph, "output") or not hasattr(graph, "initializer"):
            continue
        produced = {name for node in graph.node for name in node.output if name}
        initializers = {initializer.name: initializer for initializer in graph.initializer}
        for output in graph.output:
            initializer = initializers.get(output.name)
            if initializer is None or output.name in produced:
                continue
            if not output.type.HasField("tensor_type"):
                continue
            elem_type = output.type.tensor_type.elem_type
            if elem_type != initializer.data_type:
                graph_name = graph.name or "<unnamed>"
                mismatches.append(
                    f"{graph_name}.{output.name} declares {_format_data_type(elem_type)} "
                    f"but initializer is {_format_data_type(initializer.data_type)}"
                )
    if mismatches:
        msg = (
            "FP16 conversion produced initializer-backed outputs with mismatched "
            f"types: {'; '.join(mismatches)}."
        )
        raise RuntimeError(msg)


def _remove_orphan_output_casts(
    model: ModelProto,
    captured: list[_InitializerOutput],
) -> None:
    """Remove ORT output Casts whose inputs cannot have producers by construction."""
    from onnx import TensorProto

    if not captured:
        return

    remove_indices: list[int] = []
    orphan_inputs: set[str] = set()
    for item in captured:
        generated_tensor = f"graph_output_cast_{item.output_index}"
        generated_node = f"graph_output_cast{item.output_index}"
        matches = [
            (index, node)
            for index, node in enumerate(model.graph.node)
            if node.name == generated_node
            and node.op_type == "Cast"
            and list(node.input) == [generated_tensor]
            and list(node.output) == [item.name]
            and any(
                attribute.name == "to" and attribute.i == TensorProto.FLOAT
                for attribute in node.attribute
            )
        ]
        if len(matches) != 1:
            msg = f"Expected one ORT graph-output Cast for initializer-backed output '{item.name}'."
            raise RuntimeError(msg)
        remove_indices.append(matches[0][0])
        orphan_inputs.add(generated_tensor)

    for index in sorted(remove_indices, reverse=True):
        del model.graph.node[index]
    for item in captured:
        _internalize_output_initializer(model.graph, item.name)
    retained = [value for value in model.graph.value_info if value.name not in orphan_inputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained)
