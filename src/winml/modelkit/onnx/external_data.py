# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""ONNX external data utilities.

Handles copying and managing ONNX models that use external data files
(models > 2GB where weights are stored in separate .data sidecar files).

Based on patterns from Microsoft Olive (olive/passes/onnx/common.py).

Example:
    >>> from winml.modelkit.onnx.external_data import copy_onnx_model
    >>> copy_onnx_model("src/model.onnx", "dst/model.onnx")
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from google.protobuf.message import EncodeError
from onnx import external_data_helper

from .persistence import (
    ONNXSaveError,
    _cleanup_partial_save,
    _external_write,
    _graph_path,
    _model_tensors,
    _raise_save_error,
    load_onnx,
)


logger = logging.getLogger(__name__)


# Pattern matching and runtime-query helpers later materialize numpy arrays.
# Keep external initializer loading bounded until those pipelines stay lazy.
MAX_EXTERNAL_INITIALIZER_BYTES_FOR_QUERY = 1024 * 1024


def _get_external_tensor_info(tensor: onnx.TensorProto) -> tuple[str | None, int, int | None]:
    """Extract location, offset, and length metadata for an external tensor."""
    info = {entry.key: entry.value for entry in tensor.external_data}
    location = info.get("location")
    offset = int(info.get("offset", "0"))
    length = int(info["length"]) if "length" in info else None
    return location, offset, length


def _tensor_proto_dtype_to_np_dtype(tensor_type: int) -> np.dtype[Any]:
    """Convert a TensorProto dtype enum to a numpy dtype."""
    return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor_type))


def try_load_external_initializer_array(
    tensor: onnx.TensorProto,
    model_path: str | Path | None,
) -> np.ndarray | None:
    """Load a small external initializer from disk.

    Returns None when the model path is unavailable, metadata is incomplete,
    the sidecar file is missing, or the tensor is too large for the current
    value-materialization pipeline.
    """
    if tensor.data_location != onnx.TensorProto.EXTERNAL or model_path is None:
        return None

    location, offset, length = _get_external_tensor_info(tensor)
    if location is None:
        return None

    model_path = Path(model_path)
    data_path = Path(location)
    if not data_path.is_absolute():
        data_path = model_path.parent / data_path
    if not data_path.exists():
        return None

    try:
        np_dtype = _tensor_proto_dtype_to_np_dtype(tensor.data_type)
        shape = tuple(tensor.dims)
        numel = int(np.prod(shape)) if shape else 1
        expected_bytes = numel * np_dtype.itemsize
        if length is not None and length < expected_bytes:
            logger.debug(
                "External initializer %s length %s is smaller than expected %s",
                tensor.name,
                length,
                expected_bytes,
            )
            return None
        if expected_bytes > MAX_EXTERNAL_INITIALIZER_BYTES_FOR_QUERY:
            logger.debug(
                "Skipping external initializer %s because %s bytes exceeds %s",
                tensor.name,
                expected_bytes,
                MAX_EXTERNAL_INITIALIZER_BYTES_FOR_QUERY,
            )
            return None

        with data_path.open("rb") as f:
            f.seek(offset)
            arr = np.fromfile(f, dtype=np_dtype, count=numel)

        if arr.size != numel:
            logger.debug(
                "External initializer %s only yielded %s elements, expected %s",
                tensor.name,
                arr.size,
                numel,
            )
            return None

        return arr.reshape(shape)
    except Exception as e:
        logger.debug(
            "Failed to read external initializer %s from %s: %s",
            tensor.name,
            data_path,
            e,
        )
        return None


def get_external_data_files(model_path: str | Path) -> list[str]:
    """Get list of external data filenames referenced by an ONNX model.

    Loads only the graph structure (no weights) for speed.

    Args:
        model_path: Path to the ONNX model file.

    Returns:
        List of unique external data filenames (relative to model dir).
        Empty list if model has no external data.
    """
    file_names: set[str] = set()
    model = load_onnx(model_path, load_weights=False, validate=False)
    for tensor in _model_tensors(model):
        if external_data_helper.uses_external_data(tensor):
            # Both exporter scans must agree on equivalent relative spellings.
            location = external_data_helper.ExternalDataInfo(tensor).location
            file_names.add(Path(location).as_posix())
    return sorted(file_names)


def has_external_data(model_path: str | Path) -> bool:
    """Check if an ONNX model uses external data files."""
    return len(get_external_data_files(model_path)) > 0


def _update_hash_from_path_metadata(hash_obj: Any, path: Path) -> None:
    """Update *hash_obj* with a file's resolved path, size, and mtime."""
    path = path.resolve()
    stat = path.stat()
    hash_obj.update(str(path).encode("utf-8", "surrogatepass"))
    hash_obj.update(b"\0")
    hash_obj.update(str(stat.st_size).encode("ascii"))
    hash_obj.update(b"\0")
    hash_obj.update(str(stat.st_mtime_ns).encode("ascii"))


def _update_hash_from_path_content(hash_obj: Any, path: Path) -> None:
    """Update *hash_obj* with a resolved path and the file's complete bytes."""
    resolved = path.resolve(strict=True)
    hash_obj.update(str(resolved).encode("utf-8", "surrogatepass"))
    hash_obj.update(b"\0")
    with resolved.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            hash_obj.update(chunk)


def get_onnx_model_hash(model_path: str | Path, *, strict: bool = False) -> str:
    """Compute a lightweight metadata hash for an ONNX model and external data.

    Args:
        model_path: ONNX graph whose source metadata participates in the hash.
        strict: Raise when external-data references cannot be inspected or a
            referenced sidecar is unavailable. Cache identities should use
            strict mode so uncertainty forces a rebuild instead of a false hit.
    """
    model_path = Path(model_path).resolve()
    hash_obj = hashlib.sha256()
    if strict:
        _update_hash_from_path_content(hash_obj, model_path)
    else:
        _update_hash_from_path_metadata(hash_obj, model_path)

    try:
        external_files = get_external_data_files(model_path)
    except Exception:
        if strict:
            raise
        logger.debug("Could not inspect ONNX external data for hashing: %s", model_path)
        external_files = []

    for location in external_files:
        data_path = Path(location)
        if not data_path.is_absolute():
            data_path = model_path.parent / data_path
        hash_obj.update(b"\0external-data\0")
        hash_obj.update(location.replace("\\", "/").encode("utf-8"))
        hash_obj.update(b"\0")
        try:
            if strict:
                _update_hash_from_path_content(hash_obj, data_path)
            else:
                _update_hash_from_path_metadata(hash_obj, data_path)
        except FileNotFoundError:
            if strict:
                raise
            logger.debug(
                "ONNX external data file referenced by %s is missing: %s",
                model_path,
                data_path,
            )
            hash_obj.update(b"missing")
            hash_obj.update(str(data_path.resolve(strict=False)).encode("utf-8", "surrogatepass"))

    return hash_obj.hexdigest()[:16]


def copy_onnx_model(
    src: str | Path,
    dst: str | Path,
) -> None:
    """Copy an ONNX model and all its external data files.

    Handles three cases:
    1. No external data: simple file copy.
    2. Single external data file: copy .data file + patch .onnx location field.
    3. Multiple external data files: stream weights into one sidecar and
       relocate references, including sparse components and function tensors.

    Args:
        src: Source ONNX model path.
        dst: Destination ONNX model path.

    Raises:
        ONNXSaveError: A destination overlaps a source file or the copy fails.
    """
    lexical_parent = Path(os.path.abspath(src)).parent  # noqa: PTH100
    src = _graph_path(src)
    dst = Path(dst).resolve()

    try:
        external_files = get_external_data_files(src)
    except OSError as error:
        _raise_save_error(error, dst)
    except Exception:
        # Preserve the simple file copy fallback for unparseable inputs.
        external_files = []

    # Check before entering the cleanup handler. A failed self-copy must not
    # cause an original model or external weight to be treated as a partial save.
    dst_data = dst.with_name(f"{dst.name}.data") if external_files else None
    inputs = [src, *(src.parent / name for name in external_files)]
    for path in inputs:
        if not path.is_file():
            raise ONNXSaveError(f"Copy input is not a file: {path}", path=path)
    # Direct ONNX callers using the original spelling can still depend on a
    # different sidecar. Protect it from overwrite without copying its bytes.
    if lexical_parent != src.parent:
        for name in external_files:
            alternate = lexical_parent / name
            if alternate.is_file():
                inputs.append(alternate)
    for target in (dst, dst_data):
        if target is None or not target.exists():
            continue
        # copy2 treats a directory as a request to append the source basename.
        if target.is_dir():
            raise ONNXSaveError(f"Copy destination is a directory: {target}", path=target)
        if any(target.samefile(path) for path in inputs):
            raise ONNXSaveError(f"Copy destination overlaps an input file: {target}", path=target)
    if dst_data is not None and (
        dst_data.resolve() == dst or (dst.exists() and dst_data.exists() and dst.samefile(dst_data))
    ):
        raise ONNXSaveError(f"Model and data destinations overlap: {dst}", path=dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if len(external_files) > 1:
        # Consolidation owns its staged files. A source read failure must
        # never enter the cleanup handler for a direct destination copy.
        try:
            _copy_consolidate(src, dst)
        except ONNXSaveError:
            raise
        except OSError as error:
            _raise_save_error(error, dst)
        except (EncodeError, ValueError) as error:
            raise ONNXSaveError(f"Cannot consolidate {src}: {error}", path=dst) from error
        return

    try:
        if not external_files:
            # No external data — simple copy
            shutil.copy2(src, dst)
            return

        _copy_single_external(src, dst, external_files[0])
    except OSError as e:
        # A failed copy (commonly disk-full) can leave a truncated destination
        # and/or .data sidecar behind. Remove them and surface a clear error
        # instead of letting a later stage load the corrupt model.
        _cleanup_partial_save(dst, dst_data)
        _raise_save_error(e, dst)

    logger.debug(
        "Copied ONNX model with external data: %s -> %s (%d data files)",
        src.name,
        dst.name,
        len(external_files),
    )


def _copy_single_external(
    src: Path,
    dst: Path,
    data_filename: str,
) -> None:
    """Copy model with a single external data file efficiently.

    Copies the .data file directly (no memory load of weights),
    then patches the .onnx protobuf to point to the new data filename.
    """
    src_data = src.parent / data_filename
    dst_data_name = f"{dst.name}.data"
    dst_data = dst.parent / dst_data_name

    # Copy the data file (no weight loading)
    shutil.copy2(src_data, dst_data)

    # Load .onnx structure only, patch location, save
    model = load_onnx(src, load_weights=False, validate=False)
    for tensor in _model_tensors(model):
        if external_data_helper.uses_external_data(tensor):
            info = external_data_helper.ExternalDataInfo(tensor)
            # set_external_data requires raw_data field to exist (Olive pattern)
            tensor.raw_data = b""
            external_data_helper.set_external_data(
                tensor,
                location=dst_data_name,
                offset=info.offset,
                length=info.length,
            )
            tensor.ClearField("raw_data")
    # Write the patched graph as-is so the copied sidecar keeps its offsets.
    onnx.save_model(model, str(dst))


def _copy_consolidate(src: Path, dst: Path) -> None:
    """Stream each source sidecar once and relocate all external tensor ranges."""
    logger.info("Consolidating %s external data files", src.name)
    model = load_onnx(src, load_weights=False, validate=False)
    ranges: dict[Path, tuple[int, int]] = {}
    with _external_write(model, dst.with_name(f"{dst.name}.data"), dst) as (graph, sidecar):
        with sidecar.open("wb") as out:
            for tensor in _model_tensors(model):
                if not external_data_helper.uses_external_data(tensor):
                    continue
                info = external_data_helper.ExternalDataInfo(tensor)
                source = (src.parent / info.location).resolve(strict=True)
                if not source.is_relative_to(src.parent):
                    raise ValueError(f"External weights outside model directory: {source}")
                if source not in ranges:
                    start = out.tell()
                    with source.open("rb") as stream:
                        shutil.copyfileobj(stream, out)
                    ranges[source] = start, out.tell() - start
                start, size = ranges[source]
                offset = info.offset or 0
                length = info.length if info.length is not None else size - offset
                if offset < 0 or length < 0 or offset + length > size:
                    raise ValueError(f"Invalid external tensor range in {source}")
                # ONNX requires raw_data to be present when changing references.
                tensor.raw_data = b""
                external_data_helper.set_external_data(tensor, sidecar.name, start + offset, length)
                tensor.ClearField("raw_data")
        onnx.save_model(model, graph)
