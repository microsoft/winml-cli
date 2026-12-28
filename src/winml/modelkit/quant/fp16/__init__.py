# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""FP16 conversion utility for ONNX models.

Provides a single entry point for FP32->FP16 model conversion, used by
the quantizer's ``mode="fp16"`` path.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import TYPE_CHECKING

from google.protobuf.message import EncodeError

from ._graph import (
    _effective_blocked_ops,
    _graph_topological_sort,
    _ort_inference_preflight_model,
    _ort_traversed_attributes,
    _ort_traversed_graphs,
    _tensor_data_is_loaded,
)
from ._initializers import (
    _capture_safe_initializer_outputs,
    _convert_output_initializer_to_fp16,
    _has_float_sparse_initializers,
    _has_nested_initializer_outputs,
    _initializer_data_type,
    _internalize_external_initializer_outputs,
    _internalize_output_initializer,
    _internalize_selected_external_initializers,
    _ort_converted_initializer_names,
    _reject_duplicate_float_initializer_names,
    _reject_scope_unsafe_initializer_tracking,
    _reject_sparse_initializer_tensor_metadata,
    _reject_unloaded_external_initializer_outputs,
    _remove_orphan_output_casts,
    _repair_sparse_float_initializers,
    _set_direct_output_elem_type,
    _validate_initializer_output_types,
)
from ._io_casts import (
    _reject_generated_io_cast_name_collisions,
    _reject_scope_unsafe_keep_io_mappings,
    _reject_scope_unsafe_value_info_lookups,
    _reject_shared_keep_io_names,
    _reject_unpreserved_float_container_io,
    _rename_generated_io_cast_name_collisions,
)
from ._precision import (
    _reject_blocked_subgraph_converted_captures,
    _reject_unconverted_local_function_float_data,
    _validate_converted_types,
    _validate_local_function_conversion,
)
from ._schema import (
    _attribute_requires_type_validation,
    _external_float_attribute_tensors,
    _has_unconverted_float_container_declarations,
    _internalize_external_float_attribute_tensors,
)


if TYPE_CHECKING:
    from onnx import (
        ModelProto,
        TensorProto,
    )

logger = logging.getLogger(__name__)

__all__ = ["convert_to_fp16"]


def convert_to_fp16(
    model: ModelProto,
    *,
    keep_io_types: bool = True,
    op_block_list: list[str] | None = None,
) -> ModelProto:
    """Convert an ONNX model from FP32 to FP16 precision.

    Uses onnxruntime.transformers.float16.convert_float_to_float16 internally.
    The successful conversion mutates and returns ``model`` as before.

    ORT assumes each graph output has a node producer. For a safe top-level
    output supplied only by a dense FLOAT initializer, keep-I/O conversion adds
    a Cast with no producer; remove that exact Cast. Pure-FP16 conversion changes
    the output declaration but not its initializer, so convert that initializer
    explicitly.
    """
    from onnx import TensorProto
    from onnxruntime.transformers.float16 import convert_float_to_float16

    _reject_sparse_initializer_tensor_metadata(model, op_block_list)
    _reject_duplicate_float_initializer_names(model, op_block_list)
    original_model = model
    if keep_io_types:
        model = deepcopy(model)
    _rename_generated_io_cast_name_collisions(
        model,
        keep_io_types=keep_io_types,
        op_block_list=op_block_list,
    )
    io_preflight_model = _ort_inference_preflight_model(model)
    blocked_ops = _effective_blocked_ops(op_block_list)
    _reject_unpreserved_float_container_io(
        io_preflight_model,
        keep_io_types=keep_io_types,
    )
    _reject_scope_unsafe_keep_io_mappings(
        io_preflight_model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
    )
    _reject_generated_io_cast_name_collisions(
        io_preflight_model,
        keep_io_types=keep_io_types,
        op_block_list=op_block_list,
    )
    _reject_scope_unsafe_initializer_tracking(
        io_preflight_model,
        keep_io_types=keep_io_types,
        op_block_list=op_block_list,
    )
    _reject_unconverted_local_function_float_data(io_preflight_model, blocked_ops)
    _reject_blocked_subgraph_converted_captures(
        io_preflight_model,
        keep_io_types=keep_io_types,
        op_block_list=op_block_list,
    )
    _reject_scope_unsafe_value_info_lookups(
        io_preflight_model,
        keep_io_types=keep_io_types,
        op_block_list=op_block_list,
    )
    captured = _capture_safe_initializer_outputs(
        model, keep_io_types=keep_io_types, op_block_list=op_block_list
    )
    selected_external_names = _ort_converted_initializer_names(
        io_preflight_model,
        keep_io_types=keep_io_types,
        blocked_ops=blocked_ops,
    )
    selected_external_names.update(
        item.name for item in captured if not keep_io_types or item.graph_index != 0
    )
    from onnx.external_data_helper import uses_external_data

    selected_external_initializers = [
        initializer
        for graph in _ort_traversed_graphs(model, op_block_list)
        for initializer in graph.initializer
        if initializer.name in selected_external_names
        and initializer.data_type == TensorProto.FLOAT
        and uses_external_data(initializer)
    ]
    unloaded_external = sorted(
        initializer.name
        for initializer in selected_external_initializers
        if not _tensor_data_is_loaded(initializer)
    )
    if unloaded_external:
        names = ", ".join(unloaded_external)
        msg = (
            f"FLOAT initializers use unloaded external data: {names}; "
            "load external weights before FP16 conversion."
        )
        raise RuntimeError(msg)
    external_attribute_tensors = _external_float_attribute_tensors(model, blocked_ops)
    unloaded_attribute_tensors = sorted(
        tensor.name or "<unnamed>"
        for tensor in external_attribute_tensors
        if not _tensor_data_is_loaded(tensor)
    )
    if unloaded_attribute_tensors:
        names = ", ".join(unloaded_attribute_tensors)
        msg = (
            f"FLOAT tensor attributes use unloaded external data: {names}; "
            "load external weights before FP16 conversion."
        )
        raise RuntimeError(msg)
    requires_attribute_validation = any(
        _attribute_requires_type_validation(attribute)
        for attribute in _ort_traversed_attributes(io_preflight_model, blocked_ops)
    )
    requires_container_validation = _has_unconverted_float_container_declarations(
        io_preflight_model, op_block_list
    )
    _reject_shared_keep_io_names(
        io_preflight_model,
        keep_io_types=keep_io_types,
    )
    needs_safe_conversion = (
        bool(captured)
        or _has_nested_initializer_outputs(model, op_block_list)
        or _has_float_sparse_initializers(model, op_block_list)
        or bool(getattr(model, "functions", []))
        or bool(selected_external_initializers)
        or bool(external_attribute_tensors)
        or requires_attribute_validation
        or requires_container_validation
    )
    if needs_safe_conversion:
        _reject_unloaded_external_initializer_outputs(model, op_block_list)
    original_nodes = len(model.graph.node)
    conversion_model = (
        deepcopy(model) if needs_safe_conversion and model is original_model else model
    )
    if needs_safe_conversion:
        _internalize_external_initializer_outputs(conversion_model, op_block_list)
        _internalize_selected_external_initializers(
            conversion_model,
            selected_external_names,
            op_block_list,
        )
        _internalize_external_float_attribute_tensors(conversion_model, blocked_ops)

    logger.info("Converting model to FP16...")
    if keep_io_types:
        logger.info("  Keeping I/O types as FP32")
    if op_block_list:
        logger.info("  Keeping ops in FP32: %s", op_block_list)

    try:
        converted: ModelProto = convert_float_to_float16(
            conversion_model,
            keep_io_types=keep_io_types,
            op_block_list=op_block_list,
        )
    except EncodeError:
        logger.warning(
            "FP16 conversion shape inference could not serialize the model; "
            "retrying with shape inference disabled. This can happen for "
            "large ONNX models that use external data."
        )
        converted = convert_float_to_float16(
            conversion_model,
            keep_io_types=keep_io_types,
            disable_shape_infer=True,
            op_block_list=op_block_list,
        )

    converted_graphs = _ort_traversed_graphs(converted, op_block_list)
    if keep_io_types:
        _remove_orphan_output_casts(converted, [item for item in captured if item.graph_index == 0])

    for item in captured:
        if keep_io_types and item.graph_index == 0:
            continue
        graph = converted_graphs[item.graph_index]
        if item.has_consumers and _initializer_data_type(graph, item.name) == TensorProto.FLOAT16:
            _internalize_output_initializer(graph, item.name)
        elif not item.has_consumers:
            _set_direct_output_elem_type(graph, item.name, TensorProto.FLOAT16)
            _convert_output_initializer_to_fp16(graph, item.name)

    _repair_sparse_float_initializers(converted, op_block_list, keep_io_types=keep_io_types)
    _graph_topological_sort(converted.graph)
    _validate_initializer_output_types(converted)
    if requires_attribute_validation or external_attribute_tensors or requires_container_validation:
        _validate_converted_types(converted)
    _validate_local_function_conversion(converted)

    if converted is not original_model:
        original_model.CopyFrom(converted)
        converted = original_model

    converted_nodes = len(converted.graph.node)
    if converted_nodes != original_nodes:
        logger.info("FP16 conversion complete: %d -> %d nodes", original_nodes, converted_nodes)
    else:
        logger.info("FP16 conversion complete: %d nodes", converted_nodes)

    return converted
