# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""ONNX model persistence utilities.

Load, save, and clean up ONNX models with external data support.
Designed as the canonical persistence API for WinML CLI ONNX workflows.

See also: docs/design/onnx/persistence.md (if available)
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import sys
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn
from uuid import uuid4

import onnx
from google.protobuf.message import DecodeError, EncodeError, Message
from onnx.external_data_helper import (
    ExternalDataInfo,
    _get_all_tensors,
    set_external_data,
    uses_external_data,
)

from .utils import EXTERNAL_DATA_THRESHOLD


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import BinaryIO


logger = logging.getLogger(__name__)


# Windows ERROR_DISK_FULL. Python usually maps this to errno.ENOSPC via the CRT,
# but we check the raw winerror too so a disk-full write is always recognised.
_WINDOWS_ERROR_DISK_FULL = 112


class ONNXSaveError(OSError):
    """Raised when an ONNX model cannot be written to disk.

    Subclasses :class:`OSError` so existing ``except OSError`` handlers keep
    working and the original ``errno`` is preserved (see ``errno_code``), while
    surfacing a clear, actionable message. This matters most for disk-full
    conditions: without it, a failed write leaves a truncated/zero-byte
    ``.onnx`` behind and the real cause only shows up much later as an opaque
    opset-parsing error in a downstream stage.

    Note:
        ``OSError.__init__`` only populates ``errno`` from a 2-argument
        ``(errno, strerror)`` call, which would also rewrite ``str(self)`` as
        ``"[Errno N] <message>"``. To keep the clean message *and* preserve
        ``errno`` for ``except OSError`` callers that inspect ``e.errno``, we
        construct with the single message and set ``errno`` explicitly.

    Attributes:
        path: Destination path that could not be written.
        disk_full: ``True`` when the failure was caused by insufficient disk
            space (``errno.ENOSPC`` / Windows ``ERROR_DISK_FULL``).
        errno: The originating OS error code, when known (inherited from
            :class:`OSError`).
    """

    def __init__(
        self,
        message: str,
        *,
        path: str | Path | None = None,
        disk_full: bool = False,
        errno_code: int | None = None,
    ) -> None:
        super().__init__(message)
        # super().__init__(message) leaves self.errno = None; set it explicitly
        # so callers catching this as OSError can still inspect e.errno.
        if errno_code is not None:
            self.errno = errno_code
        self.path = path
        self.disk_full = disk_full


def _is_disk_full_error(error: OSError) -> bool:
    """Return ``True`` when *error* represents an out-of-disk-space condition."""
    return (
        error.errno == errno.ENOSPC or getattr(error, "winerror", None) == _WINDOWS_ERROR_DISK_FULL
    )


def _cleanup_partial_save(*paths: Path | None) -> None:
    """Best-effort removal of partial artifacts left by a failed write.

    A failed ``onnx.save_model`` / copy can leave a zero-byte or truncated
    ``.onnx`` file (and ``.data`` sidecar) behind. Removing them prevents a
    later stage from loading a corrupt model and reporting a misleading error.
    """
    for partial in paths:
        if partial is None:
            continue
        try:
            Path(partial).unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove partial artifact: %s", partial, exc_info=True)


def _raise_save_error(error: OSError, path: Path) -> NoReturn:
    """Translate a write ``OSError`` into a clear :class:`ONNXSaveError`."""
    disk_full = _is_disk_full_error(error)
    if disk_full:
        message = (
            f"Insufficient disk space — unable to write ONNX model to {path}. "
            "Free up disk space and try again."
        )
    else:
        message = f"Failed to write ONNX model to {path}: {error}"
    raise ONNXSaveError(message, path=path, disk_full=disk_full, errno_code=error.errno) from error


def _graph_path(path: str | Path) -> Path:
    """Resolve the directory before ONNX can collapse '..' across a symlink.

    Keep the final filename intact. Loads resolve weights beside a graph link
    and saves reject an existing link before writing.
    """
    path = Path(path)
    return path.parent.resolve() / path.name


def load_onnx(
    path: str | Path,
    *,
    load_weights: bool = True,
    validate: bool = True,
) -> onnx.ModelProto:
    """Load an ONNX model from disk.

    Args:
        path: Path to the ``.onnx`` file.
        load_weights: If ``True`` (default), load external weight data.
            Set to ``False`` to load only the graph structure.
        validate: If ``True`` (default), run ``onnx.checker.check_model``
            against the file path (safe for models of any size).

    Returns:
        The loaded ``onnx.ModelProto``.

    Raises:
        FileNotFoundError: If *path* does not exist.
        onnx.checker.ValidationError: If *validate* is True and the model
            fails validation.
    """
    path = _graph_path(path)
    if not path.exists():
        msg = f"ONNX model not found: {path}"
        raise FileNotFoundError(msg)

    logger.debug("Loading ONNX model from %s (weights=%s)", path, load_weights)

    if validate:
        logger.debug("Validating ONNX model at %s", path)
        onnx.checker.check_model(str(path))

    model = onnx.load(str(path), load_external_data=load_weights)
    logger.debug(
        "Loaded ONNX model: %d nodes, %d initializers",
        len(model.graph.node),
        len(model.graph.initializer),
    )
    return model


def _model_tensors(model: onnx.ModelProto) -> Iterator[onnx.TensorProto]:
    """Visit each tensor once, including sparse components and function defaults."""
    pending: list[Message] = [model]
    while pending:
        item = pending.pop()
        if isinstance(item, onnx.TensorProto):
            yield item
            continue
        for field, value in item.ListFields():
            if field.message_type is not None:
                pending.extend((value,) if isinstance(value, Message) else value)


def _prepare_external_data(
    model: onnx.ModelProto,
) -> tuple[list[onnx.TensorProto], set[str], list[onnx.TensorProto]]:
    """Separate rewritable raw tensors, unresolved locations and inline-only edits."""
    # ONNX can write only tensors its helper visits. In 1.20 it visits function
    # attributes twice and omits other tensors, including default attributes.
    loaded = {
        id(tensor): tensor
        for tensor in _get_all_tensors(model)
        if uses_external_data(tensor) and tensor.HasField("raw_data") and tensor.raw_data
    }
    locations: set[str] = set()
    inline_edits: list[onnx.TensorProto] = []

    for tensor in _model_tensors(model):
        if not uses_external_data(tensor) or id(tensor) in loaded:
            continue
        if (
            tensor.HasField("raw_data")
            or tensor.float_data
            or tensor.int32_data
            or tensor.string_data
            or tensor.int64_data
            or tensor.double_data
            or tensor.uint64_data
        ):
            inline_edits.append(tensor)
        else:
            locations.update(
                entry.value for entry in tensor.external_data if entry.key == "location"
            )
    return list(loaded.values()), locations, inline_edits


@contextmanager
def _inline_tensor_edits(tensors: list[onnx.TensorProto]) -> Iterator[None]:
    """Serialize edits inline without losing the source locations on a later save."""
    # Save only metadata. Even a plain ONNX save writes marked raw tensors to old offsets.
    markers = [(tensor, list(tensor.external_data)) for tensor in tensors]
    try:
        for tensor, _ in markers:
            tensor.ClearField("data_location")
            tensor.ClearField("external_data")
        yield
    finally:
        for tensor, entries in markers:
            tensor.data_location = onnx.TensorProto.EXTERNAL
            tensor.ClearField("external_data")
            tensor.external_data.extend(entries)


if sys.platform == "win32":

    def _access_policy(path: Path) -> bytes:
        """Read the owner, group and DACL as a self-relative security descriptor."""
        import ctypes
        import ctypes.wintypes as wintypes

        security = ctypes.WinDLL("advapi32", use_last_error=True).GetFileSecurityW
        security.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.LPDWORD,
        ]
        security.restype = wintypes.BOOL
        # OWNER_SECURITY_INFORMATION | GROUP_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
        security_information = 1 | 2 | 4
        size = wintypes.DWORD()
        security(str(path), security_information, None, 0, ctypes.byref(size))
        if not size.value:
            raise ctypes.WinError(ctypes.get_last_error())
        descriptor = ctypes.create_string_buffer(size.value)
        if not security(str(path), security_information, descriptor, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return descriptor.raw

    def _create_with_dacl(path: Path, candidate: Path) -> int:
        """Create a file with its predecessor's access rules from its first open."""
        import ctypes
        import ctypes.wintypes as wintypes
        import msvcrt

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [
                ("nLength", wintypes.DWORD),
                ("lpSecurityDescriptor", wintypes.LPVOID),
                ("bInheritHandle", wintypes.BOOL),
            ]

        descriptor = ctypes.create_string_buffer(_access_policy(path))
        attributes = SecurityAttributes(
            ctypes.sizeof(SecurityAttributes), ctypes.addressof(descriptor), False
        )
        create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
        create.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(SecurityAttributes),
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        create.restype = wintypes.HANDLE
        # GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, CREATE_NEW.
        handle = create(str(candidate), 0xC0000000, 3, ctypes.byref(attributes), 1, 0, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        except BaseException:
            ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(handle))
            _cleanup_partial_save(candidate)
            raise


else:

    def _access_policy(path: Path) -> tuple[int, int, int, bytes | None]:
        info = path.lstat()
        acl = None
        if sys.platform == "linux":
            try:
                acl = os.getxattr(path, "system.posix_acl_access", follow_symlinks=False)
            except OSError as error:
                if error.errno not in (errno.ENODATA, errno.ENOTSUP):
                    raise
        return info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode), acl

    def _copy_permissions(path: Path, fd: int, original: os.stat_result) -> None:
        """Restore the access ACL before widening the temporary file's group mask."""
        current = os.fstat(fd)
        if (current.st_uid, current.st_gid) != (original.st_uid, original.st_gid):
            os.fchown(fd, original.st_uid, original.st_gid)
        if sys.platform == "linux":
            key = "system.posix_acl_access"
            acl = _access_policy(path)[3]
            if acl is not None:
                os.setxattr(fd, key, acl)
            else:
                try:
                    os.removexattr(fd, key)
                except OSError as error:
                    if error.errno not in (errno.ENODATA, errno.ENOTSUP):
                        raise
        os.fchmod(fd, stat.S_IMODE(original.st_mode))


def _copy_access(source: Path, destination: Path) -> Path:
    """Choose a policy that cannot grant additional access to either file."""
    old = _access_policy(destination)
    new = _access_policy(source)
    if old == new:
        return destination
    if sys.platform != "win32" and old[:2] == new[:2] and old[3] == new[3]:
        # With matching owners and ACLs, compare the POSIX permission masks.
        if old[2] & new[2] == old[2]:
            return destination
        if old[2] & new[2] == new[2]:
            return source
    raise ONNXSaveError(f"Incompatible copy permissions for {destination}", path=destination)


def _create_replacement(path: Path, candidate: Path, original: os.stat_result) -> int:
    """Preserve ownership and permissions before ONNX writes graph or weight bytes."""
    if sys.platform == "win32":
        fd = _create_with_dacl(path, candidate)
    else:
        fd = os.open(candidate, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            _copy_permissions(path, fd, original)
        except BaseException:
            os.close(fd)
            _cleanup_partial_save(candidate)
            raise
    return fd


def _owns_file(path: Path, original: os.stat_result | None) -> bool:
    """Only publish or clean up a regular file still attached to its original name."""
    try:
        current = path.lstat()
    except OSError:
        return False
    return (
        original is not None
        and stat.S_ISREG(current.st_mode)
        and current.st_nlink == 1
        and current.st_ino != 0
        and os.path.samestat(original, current)
    )


class _GraphFile(os.PathLike[str]):
    """Stage a graph in a private directory on the destination volume."""

    def __init__(self, path: Path, write: Callable[[bytes], int]) -> None:
        self.path = path
        self._write = write
        self.published: bool | None = False

    @staticmethod
    @contextmanager
    def staged(path: Path, *, source: Path | None = None) -> Iterator[_GraphFile]:
        workspace = Path(tempfile.mkdtemp(dir=path.parent, prefix=".winml-save-"))
        candidate = workspace / path.name
        identity = None
        try:
            baseline = path if path.exists(follow_symlinks=False) else source
            if baseline is None and sys.platform == "win32":
                # The private staging directory has a restricted DACL. Sample
                # the output directory's inherited policy using only an empty file.
                with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as probe:
                    probe.close()
                    reference = Path(probe.name)
                    fd = _create_replacement(reference, candidate, reference.lstat())
                stream = os.fdopen(fd, "wb")
            elif baseline is None:
                stream = candidate.open("xb")
            else:
                if source is not None:
                    resolved = source.resolve(strict=True)
                    baseline = _copy_access(resolved, path) if baseline == path else resolved
                original = baseline.lstat()
                if not stat.S_ISREG(original.st_mode):
                    raise ONNXSaveError(f"Not a regular graph: {baseline}", path=path)
                stream = os.fdopen(_create_replacement(baseline, candidate, original), "wb")
            with stream:
                identity = os.fstat(stream.fileno())
                graph = _GraphFile(candidate, stream.write)
                yield graph
            if not _owns_file(candidate, identity):
                raise ONNXSaveError(
                    f"Staged graph changed before publication: {candidate}", path=path
                )
            graph._publish(path)
        finally:
            if _owns_file(candidate, identity):
                _cleanup_partial_save(candidate)
            # Never recurse into a directory that may now contain other files.
            with suppress(OSError):
                workspace.rmdir()

    def _publish(self, destination: Path) -> None:
        """Check the rename before cleanup can remove the staging name."""
        try:
            self.path.replace(destination)
            self.published = True
        except FileNotFoundError:
            raise
        except BaseException as failure:
            # An interrupt can arrive after the rename. A successful same-directory
            # rename consumes the staging name even on filesystems without file IDs.
            try:
                self.path.lstat()
            except FileNotFoundError:
                self.published = True
            except OSError as error:
                self.published = None
                failure.add_note(f"Cannot verify publication of {destination}: {error}")
            raise

    def __fspath__(self) -> str:
        return str(self.path)

    def write(self, data: bytes) -> int:
        if len(data) >= onnx.checker.MAXIMUM_PROTOBUF:
            raise EncodeError("Model exceeds the protobuf size limit")
        if self._write(data) != len(data):
            raise OSError(errno.EIO, "Incomplete ONNX graph write")
        return len(data)


def _weight_permissions_source(path: Path, source_weights: set[Path] | None) -> Path | None:
    """Inherit access from live weights even when writing to a new location."""
    sources = {weight.resolve(strict=True) for weight in source_weights or ()}
    if len(sources) > 1 and len({_access_policy(weight) for weight in sources}) != 1:
        raise ONNXSaveError(f"Incompatible source weight permissions for {path}", path=path)
    if path.exists():
        try:
            published = onnx.load(path, load_external_data=False)
        except DecodeError as error:
            raise ONNXSaveError(
                f"Cannot inspect published weights for {path}", path=path
            ) from error
        weights = {
            path.parent / ExternalDataInfo(tensor).location
            for tensor in _model_tensors(published)
            if uses_external_data(tensor)
        }
        if not weights:
            weights = {path}
    else:
        return next(iter(sources), None)
    if any(not weight.is_file(follow_symlinks=False) for weight in weights):
        raise ONNXSaveError(f"Cannot verify published weight permissions for {path}", path=path)
    if len(weights) > 1 and len({_access_policy(weight) for weight in weights}) != 1:
        raise ONNXSaveError(f"Incompatible published weight permissions for {path}", path=path)
    previous = next(iter(weights))
    return _copy_access(next(iter(sources)), previous) if sources else previous


@contextmanager
def _external_write(
    model: onnx.ModelProto,
    sidecar: Path,
    path: Path,
    *,
    exact: bool = False,
    source: Path | None = None,
    source_weights: set[Path] | None = None,
) -> Iterator[tuple[_GraphFile, Path, BinaryIO]]:
    """Reserve a new weight generation, then publish its graph in a single rename."""
    if sidecar.is_symlink():
        raise ONNXSaveError(
            f"Cannot write external weights through a symbolic link: {sidecar}", path=path
        )
    if sidecar.resolve() == path.resolve():
        raise ONNXSaveError(f"Graph and sidecar destinations overlap: {path}", path=path)
    markers = {
        id(t): (t, t.data_location if t.HasField("data_location") else None, list(t.external_data))
        for t in _model_tensors(model)
        if t.HasField("raw_data")
    }
    if sidecar.exists():
        if path.exists() and path.lstat().st_nlink > 1:
            raise ONNXSaveError(
                f"Cannot replace weights for hard-linked graph {path}. Choose an unused sidecar.",
                path=path,
            )
        if exact or not sidecar.is_file():
            raise ONNXSaveError(f"Choose an unused sidecar location: {sidecar}", path=path)
        # Readers of the previous graph can open their weights even after the
        # graph switches. Never remove or truncate a previous generation here.
        sidecar = sidecar.with_name(f"{sidecar.stem}.{uuid4().hex}{sidecar.suffix}")
    previous = _weight_permissions_source(path, source_weights)
    out: BinaryIO
    if previous is None:
        out = sidecar.open("x+b")
    else:
        out = os.fdopen(_create_replacement(previous, sidecar, previous.lstat()), "w+b")

    unused = False
    graph = None
    original = None
    try:
        original = os.fstat(out.fileno())
        with _GraphFile.staged(path, source=source) as graph:
            yield graph, sidecar, out
            # While we still own the handle we can recover caller tensors even
            # if the staged name has already changed.
            if not _owns_file(sidecar, original):
                raise ONNXSaveError(
                    f"Staged weights changed before publication: {sidecar}", path=path
                )
            # Windows readers may deny sharing an open writer. Close it before
            # the graph becomes visible, including on the first publication.
            out.close()
            # Consolidating empty ranges can leave every tensor inline.
            unused = not any(
                uses_external_data(tensor)
                and path.parent / ExternalDataInfo(tensor).location == sidecar
                for tensor in _model_tensors(model)
            )
            if not _owns_file(sidecar, original):
                raise ONNXSaveError(
                    f"Staged weights changed before publication: {sidecar}", path=path
                )
    except BaseException as failure:
        if graph is not None and graph.published is not False:
            raise
        for tensor, location, entries in markers.values():
            if not tensor.HasField("raw_data"):
                try:
                    info = ExternalDataInfo(tensor)
                    if out.closed:
                        if original is None or not _owns_file(sidecar, original):
                            raise OSError("Staged weights no longer belong to this save")
                        with sidecar.open("rb") as reader:
                            if not os.path.samestat(original, os.fstat(reader.fileno())):
                                raise OSError("Staged weights changed during recovery")
                            reader.seek(info.offset or 0)
                            tensor.raw_data = reader.read(info.length)
                    else:
                        out.seek(info.offset or 0)
                        tensor.raw_data = out.read(info.length)
                except Exception as error:
                    failure.add_note(f"Could not recover tensor {tensor.name!r}: {error}")
            tensor.ClearField("data_location")
            if location is not None:
                tensor.data_location = location
            tensor.ClearField("external_data")
            tensor.external_data.extend(entries)
        try:
            out.close()
        except OSError as error:
            failure.add_note(f"Could not close staged weights: {error}")
        raise
    finally:
        if (unused or graph is None or graph.published is False) and _owns_file(sidecar, original):
            _cleanup_partial_save(sidecar)


def save_onnx(
    model: onnx.ModelProto,
    path: str | Path,
    *,
    use_external_data: bool = True,
    threshold_size: int = EXTERNAL_DATA_THRESHOLD,
    location: str | None = None,
) -> None:
    """Save an ONNX model to disk.

    Automatically decides whether to write weights inline or as an external
    ``.data`` sidecar file based on model size and options.

    If any external weights are unloaded, preserve their references. Edits to
    externally marked weights can use a fresh sidecar. If the requested sidecar
    exists, edits stay inline. Existing sidecars are never copied to another
    directory. Use ``copy_onnx_model`` on the source path to carry external
    weights, including sparse tensors and function defaults, to a new directory.
    To replace an existing graph, its external references must be available
    beside the destination so overlap with the weights can be checked. Saving
    rejects symlink destinations. For a hard-linked graph, choose an unused
    sidecar name to preserve the other links' weights.

    Args:
        model: The ``onnx.ModelProto`` to save.
        path: Destination file path.
        use_external_data: If ``False``, save loaded weights inline unless all
            externally marked tensors have raw data and can be rewritten.
        threshold_size: Byte threshold above which external data is used.
            Set to ``0`` to always use external data.  Defaults to 100 MiB.
        location: Explicit sidecar filename. A new write requires an unused name.
            The default is ``{filename}.data``. If occupied, the new graph points to
            a uniquely named sibling so existing readers can finish. Retire old
            generations only after all readers and other references are gone.

    Raises:
        ONNXSaveError: The graph destination overlaps external weights or a write fails.
    """
    path = _graph_path(path)
    ext_location = location or f"{path.name}.data"
    if Path(ext_location).anchor:
        raise ONNXSaveError("The external data location must be relative", path=path)
    ext_path = path.parent / ext_location
    if ".." in Path(ext_location).parts or not ext_path.parent.resolve().is_relative_to(
        path.parent
    ):
        raise ONNXSaveError(f"External weights must stay inside {path.parent}", path=path)
    loaded, locations, inline_edits = _prepare_external_data(model)
    # Reject aliases before modifying any sidecar or entering partial-save cleanup.
    weights = {path.parent / loc for loc in locations}
    weights.update(
        path.parent / entry.value
        for tensor in (*loaded, *inline_edits)
        for entry in tensor.external_data
        if entry.key == "location"
    )
    existing = None
    with suppress(FileNotFoundError):
        existing = path.lstat()
    if existing is not None and stat.S_ISLNK(existing.st_mode):
        raise ONNXSaveError(
            f"Cannot write a graph or external weights through a symbolic link: {path}", path=path
        )
    destination = path.resolve()
    for weight in weights:
        # A bare ModelProto does not retain its source directory. A missing
        # relative reference could be the very file we are about to replace.
        if existing is not None and not weight.is_file():
            raise ONNXSaveError(
                f"Cannot verify external weights at {weight} before replacing {path}. "
                "Save to a new graph path or copy the weights first.",
                path=path,
            )
        if destination == weight.resolve() or (existing is not None and path.samefile(weight)):
            raise ONNXSaveError(f"Graph destination overlaps external weights: {path}", path=path)

    path.parent.mkdir(parents=True, exist_ok=True)

    def raw_size() -> int:
        # ONNX 1.20's default traversal omits sparse tensors and function defaults.
        return sum(len(t.raw_data) for t in _model_tensors(model))

    mixed = bool(locations or inline_edits)
    if mixed:
        missing = sorted(loc for loc in locations if not (path.parent / loc).is_file())
        if missing:
            logger.warning(
                "External data missing beside %s: %s. Use copy_onnx_model on the original path "
                "to copy weights, including sparse tensors and function defaults.",
                path,
                ", ".join(missing),
            )
        target = ext_path.resolve()
        save_external = (
            use_external_data
            and not ext_path.exists(follow_symlinks=False)
            and target != destination
            and raw_size() >= max(1, threshold_size)
            and all(target != (path.parent / loc).resolve() for loc in locations)
        )
    elif loaded:
        # Relative locations cannot establish ownership after a directory change.
        save_external = (
            not ext_path.exists(follow_symlinks=False) and ext_path.resolve() != destination
        )
    else:
        save_external = use_external_data and (threshold_size <= 0 or raw_size() >= threshold_size)

    selected: dict[int, onnx.TensorProto] = {}
    if save_external:
        # Mirror ONNX 1.20's per-tensor cutoff before reserving a filename.
        # Already marked edits must be redirected even below that cutoff.
        inline_ids = {id(tensor) for tensor in inline_edits}
        selected = {
            id(tensor): tensor
            for tensor in _model_tensors(model)
            if id(tensor) not in inline_ids
            and tensor.HasField("raw_data")
            and sys.getsizeof(tensor.raw_data) >= 1024
        }
        selected.update((id(t), t) for t in loaded)

    try:
        if existing is not None:
            # A populated external tensor can fall back to inline storage.
            # Do not silently broaden access by moving its bytes into the graph.
            for tensor in inline_edits + loaded:
                if id(tensor) in selected:
                    continue
                original = path.parent / ExternalDataInfo(tensor).location
                if _access_policy(original.resolve()) != _access_policy(path):
                    raise ONNXSaveError(
                        "Cannot inline external weights with different access controls. "
                        "Choose an unused sidecar location.",
                        path=path,
                    )
        if not selected:
            with _GraphFile.staged(path) as graph, _inline_tensor_edits(inline_edits + loaded):
                onnx.save_model(model, graph)
            return

        with (
            _external_write(model, ext_path, path, exact=bool(location)) as (graph, sidecar, out),
            _inline_tensor_edits(inline_edits),
        ):
            # ONNX reopens a named file for each raw tensor. Write through the
            # exclusive handle and serialize only external references instead.
            ext_location = sidecar.relative_to(path.parent).as_posix()
            for tensor in selected.values():
                data = tensor.raw_data
                offset = out.tell()
                if out.write(data) != len(data):
                    raise OSError(errno.EIO, "Incomplete ONNX weight write")
                set_external_data(tensor, ext_location, offset, len(data))
                tensor.ClearField("raw_data")
            onnx.save_model(model, graph)
    except ONNXSaveError:
        raise
    except (EncodeError, ValueError) as error:
        raise ONNXSaveError(
            f"Cannot serialize ONNX model to {path}: {error}. "
            "For large tensors, use raw data and choose an unused sidecar location.",
            path=path,
        ) from error
    except OSError as error:
        _raise_save_error(error, path)


def cleanup_onnx(path: str | Path) -> list[Path]:
    """Retire an ONNX graph and its unshared weights in an idle model directory.

    Call only after stopping readers and writers and checking all other references,
    including nonstandard graph names and other directories. A retained graph copy
    can identify a previous generation.
    Never infer ownership from a filename pattern.

    Args:
        path: Path to the ``.onnx`` file.

    Returns:
        List of :class:`~pathlib.Path` objects that were actually deleted.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    path = Path(path)
    if not path.exists():
        msg = f"ONNX model not found: {path}"
        raise FileNotFoundError(msg)

    deleted: list[Path] = []

    # Load graph only (no weights) to discover external data locations
    model = onnx.load(str(path), load_external_data=False)
    data_locations: set[str] = set()
    for tensor in _model_tensors(model):
        for entry in tensor.external_data:
            if entry.key == "location":
                data_locations.add(entry.value)

    # A retained graph may still share the active weights, including when a
    # replacement failed. Check the other graph references before deleting any
    # bytes. Leave the weights in place if a sibling cannot be inspected.
    protected: set[Path] = set()
    if data_locations:
        for peer in path.parent.iterdir():
            if peer == path or peer.suffix.lower() not in {".onnx", ".pb"}:
                continue
            try:
                other = onnx.load(peer, load_external_data=False)
                protected.add(peer.resolve())
                for tensor in _model_tensors(other):
                    if uses_external_data(tensor):
                        name = ExternalDataInfo(tensor).location
                        protected.add((peer.parent / name).resolve())
            except Exception:
                logger.warning("Cannot inspect %s. Retaining external weights.", peer)
                data_locations.clear()
                break

    for loc in sorted(data_locations):
        data_path = path.parent / loc
        resolved = data_path.resolve()
        if (
            resolved in protected
            or not resolved.is_relative_to(path.parent.resolve())
            or resolved == path.resolve()
            or data_path.is_symlink()
        ):
            continue
        if data_path.exists():
            data_path.unlink()
            deleted.append(data_path)
            logger.debug("Deleted external data: %s", data_path)
        else:
            logger.debug("External data file not found (skipping): %s", data_path)

    # Delete the .onnx file itself
    path.unlink()
    deleted.append(path)
    logger.debug("Deleted ONNX model: %s", path)

    return deleted
