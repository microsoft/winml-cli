# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for modelkit.onnx.external_data utilities."""

from __future__ import annotations

import errno
import os
import shutil
from typing import TYPE_CHECKING

import numpy as np
import onnx
import pytest
from onnx import TensorProto, external_data_helper, helper, numpy_helper

from winml.modelkit.onnx import (
    ONNXSaveError,
    cleanup_onnx,
    copy_onnx_model,
    get_external_data_files,
    get_onnx_model_hash,
    load_onnx,
    save_onnx,
)
from winml.modelkit.onnx.external_data import has_external_data


if TYPE_CHECKING:
    from pathlib import Path


def _make_small_model() -> onnx.ModelProto:
    """Create a minimal ONNX model (no external data)."""
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])
    weight = numpy_helper.from_array(np.random.randn(4, 2).astype(np.float32), name="W")
    node = helper.make_node("MatMul", ["X", "W"], ["Y"])
    graph = helper.make_graph([node], "test", [x_info], [y_info], [weight])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _make_filled_model(value: float, shape: tuple[int, ...]) -> onnx.ModelProto:
    """Create a deterministic ONNX model with a constant-filled initializer.

    Used by overwrite tests where two distinguishable models are needed.
    """
    weight = numpy_helper.from_array(np.full(shape, value, dtype=np.float32), name="W")
    inp = helper.make_tensor_value_info("X", TensorProto.FLOAT, list(shape))
    out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, list(shape))
    node = helper.make_node("Add", ["X", "W"], ["Y"])
    graph = helper.make_graph([node], "g", [inp], [out], [weight])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _serialize_without_external_location(model: onnx.ModelProto) -> bytes:
    """Serialize the model with the `location` entry stripped from every
    external_data tensor — for comparing two models that point to different
    sidecar filenames but are otherwise identical."""
    clone = onnx.ModelProto()
    clone.CopyFrom(model)
    for tensor in external_data_helper._get_all_tensors(clone):
        if tensor.data_location == TensorProto.EXTERNAL:
            for entry in list(tensor.external_data):
                if entry.key == "location":
                    tensor.external_data.remove(entry)
    return clone.SerializeToString(deterministic=True)


class TestGetExternalDataFiles:
    """Tests for get_external_data_files()."""

    def test_no_external_data(self, tmp_path: Path) -> None:
        """Model without external data returns empty list."""
        model = _make_small_model()
        path = tmp_path / "small.onnx"
        onnx.save(model, str(path))

        assert get_external_data_files(path) == []

    def test_with_external_data(self, tmp_path: Path) -> None:
        """Model with external data returns the data filename."""
        model = _make_small_model()
        path = tmp_path / "ext.onnx"
        onnx.save_model(
            model,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="ext.onnx.data",
            size_threshold=0,
        )

        assert get_external_data_files(path) == ["ext.onnx.data"]


def test_strict_model_hash_detects_content_change_with_preserved_metadata(tmp_path: Path) -> None:
    """Strict cache identity hashes bytes, not only path/size/mtime metadata."""
    path = tmp_path / "model.onnx"
    model = _make_filled_model(1.0, (4, 4))
    onnx.save(model, path)
    original_stat = path.stat()
    original_hash = get_onnx_model_hash(path, strict=True)

    replacement = _make_filled_model(2.0, (4, 4))
    onnx.save(replacement, path)
    assert path.stat().st_size == original_stat.st_size
    path.touch()

    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    assert get_onnx_model_hash(path, strict=True) != original_hash


class TestHasExternalData:
    """Tests for has_external_data()."""

    def test_no_external(self, tmp_path: Path) -> None:
        model = _make_small_model()
        path = tmp_path / "small.onnx"
        onnx.save(model, str(path))
        assert has_external_data(path) is False

    def test_with_external(self, tmp_path: Path) -> None:
        model = _make_small_model()
        path = tmp_path / "ext.onnx"
        onnx.save_model(
            model,
            str(path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="ext.onnx.data",
            size_threshold=0,
        )
        assert has_external_data(path) is True


class TestCopyOnnxModel:
    """Tests for copy_onnx_model()."""

    @pytest.mark.parametrize("external", [False, True])
    def test_self_copy_preserves_inputs(self, tmp_path: Path, external: bool) -> None:
        src = tmp_path / "model.onnx"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=external,
            location=src.name + ".data",
            size_threshold=0,
        )
        originals = {path: path.read_bytes() for path in tmp_path.iterdir()}

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, src)

        for path, content in originals.items():
            assert path.read_bytes() == content

    @pytest.mark.parametrize("external", [False, True])
    def test_copy_rejects_linked_graph_and_keeps_source_permissions(self, tmp_path, external):
        import stat
        import subprocess
        from pathlib import Path

        def permissions(path, *options):
            if os.name == "nt":
                tool = Path(os.environ["SYSTEMROOT"]) / "System32" / "icacls.exe"
                acl = subprocess.check_output([tool, path, *options])  # noqa: S603
                return b" ".join(acl.replace(os.fsencode(path), b"").split())
            return stat.S_IMODE(path.stat().st_mode)

        src = tmp_path / "src.onnx"
        dst = tmp_path / "dst.onnx"
        other = tmp_path / "other.onnx"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=external,
            location="weights.bin",
            size_threshold=0,
        )
        onnx.save_model(_make_small_model(), other)
        before = other.read_bytes()
        dst.symlink_to(other)
        with pytest.raises(ONNXSaveError, match="symbolic link"):
            copy_onnx_model(src, dst)
        assert dst.is_symlink() and other.read_bytes() == before
        dst.unlink()
        paths = [src, *(tmp_path / name for name in get_external_data_files(src))]
        assert len(paths) == 1 + int(external)
        for path in paths:
            if os.name == "nt":
                permissions(path, "/inheritance:d")
                permissions(path, "/deny", "*S-1-5-7:(R)")
            else:
                path.chmod(0o600)
        copy_onnx_model(src, dst)
        copied = [dst, *(tmp_path / name for name in get_external_data_files(dst))]
        assert [permissions(path) for path in copied] == [permissions(path) for path in paths]
        assert onnx.load(dst) == onnx.load(src)

    def test_copy_rejects_hard_link_to_source(self, tmp_path: Path) -> None:
        src = tmp_path / "model.onnx"
        dst = tmp_path / "out.onnx"
        onnx.save(_make_small_model(), src)
        dst.hardlink_to(src)
        original = src.read_bytes()

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert dst.samefile(src)
        assert src.read_bytes() == original

    @pytest.mark.parametrize("target", ["out.onnx", "out.onnx.data"])
    def test_copy_rejects_destination_overlapping_weights(
        self, tmp_path: Path, target: str
    ) -> None:
        src = tmp_path / "model.onnx"
        dst = tmp_path / "out.onnx"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=True,
            location=target,
            size_threshold=0,
        )
        originals = {path: path.read_bytes() for path in tmp_path.iterdir()}

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert {path: path.read_bytes() for path in tmp_path.iterdir()} == originals

    def test_copy_protects_weights_relative_to_symlink(self, tmp_path: Path) -> None:
        src = tmp_path / "input.onnx"
        dst = tmp_path / "out.onnx"
        weights = tmp_path / "out.onnx.data"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=True,
            location=weights.name,
            size_threshold=0,
        )
        graphs = tmp_path / "graphs"
        graphs.mkdir()
        src.symlink_to(src.rename(graphs / src.name))
        original = onnx.load(src)

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert onnx.load(src) == original

    @pytest.mark.parametrize("overlap", [True, False])
    def test_external_round_trip_after_symlink_parent_traversal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap: bool
    ) -> None:
        graphs = tmp_path / "graphs"
        inner = graphs / "inner"
        inner.mkdir(parents=True)
        graph = graphs / "model.onnx"
        weights = tmp_path / "out.onnx.data"
        save_onnx(
            _make_filled_model(2.0, (512,)),
            tmp_path / "other.onnx",
            location=weights.name,
            threshold_size=0,
        )
        original_weights = weights.read_bytes()

        if os.name == "nt":
            # Windows collapses .. before opening files. Simulate the POSIX split
            # between the graph opened by the OS and the path ONNX normalizes.
            src = inner / ".." / graph.name
            abspath = os.path.abspath

            def graph_abspath(path):
                if os.fspath(path) == str(src):
                    return str(tmp_path / graph.name)
                return abspath(path)

            monkeypatch.setattr(os.path, "abspath", graph_abspath)
        else:
            link = tmp_path / "link"
            link.symlink_to(inner, target_is_directory=True)
            src = link / ".." / graph.name

        model = _make_filled_model(1.0, (512,))
        expected = model.graph.initializer[0].raw_data
        save_onnx(model, src, location=weights.name, threshold_size=0)
        assert (graphs / weights.name).read_bytes() == expected
        original = load_onnx(src)
        assert original.graph.initializer[0].raw_data == expected
        if overlap:
            dst = tmp_path / "out.onnx"
            with pytest.raises(ONNXSaveError, match="overlaps"):
                copy_onnx_model(src, dst)
            assert not dst.exists()
        else:
            dst = tmp_path / "copy.onnx"
            copy_onnx_model(src, dst)
            assert onnx.load(dst) == original
        assert weights.read_bytes() == original_weights

    @pytest.mark.parametrize("directory", ["out.onnx", "out.onnx.data"])
    def test_copy_rejects_directory_targets(self, tmp_path: Path, directory: str) -> None:
        dst = tmp_path / "out.onnx"
        src = tmp_path / directory / "model.onnx"
        weights = src.parent / "weights" / src.name
        weights.parent.mkdir(parents=True)
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=True,
            location=weights.relative_to(src.parent).as_posix(),
            size_threshold=0,
        )
        original = src.read_bytes()

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert src.read_bytes() == original
        assert not (tmp_path / "out.onnx.data").is_file()

    def test_copy_rejects_dangling_sidecar_link_to_graph(self, tmp_path: Path) -> None:
        src = tmp_path / "src.onnx"
        dst = tmp_path / "out.onnx"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=True,
            location="weights",
            size_threshold=0,
        )
        data = tmp_path / "out.onnx.data"
        data.symlink_to(dst)

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert not dst.exists()
        assert data.is_symlink()

    @pytest.mark.parametrize("missing_weights", [True, False])
    def test_copy_preserves_existing_outputs_on_preflight_failure(
        self, tmp_path: Path, missing_weights: bool
    ) -> None:
        src = tmp_path / "input.onnx"
        dst = tmp_path / "out.onnx"
        data = tmp_path / "out.onnx.data"
        onnx.save_model(
            _make_small_model(),
            src,
            save_as_external_data=True,
            location="weights",
            size_threshold=0,
        )
        onnx.save(_make_small_model(), dst)
        if missing_weights:
            (tmp_path / "weights").rename(data)
        else:
            data.hardlink_to(dst)
        original = dst.read_bytes(), data.read_bytes()

        with pytest.raises(ONNXSaveError):
            copy_onnx_model(src, dst)

        assert (dst.read_bytes(), data.read_bytes()) == original

    @pytest.mark.parametrize("external", [False, True])
    @pytest.mark.parametrize("failure", ["read", "publish"])
    def test_copy_failure_preserves_existing_bundle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external: bool, failure: str
    ) -> None:
        from pathlib import Path

        src = tmp_path / "src.onnx"
        dst = tmp_path / "dst.onnx"
        for path in (src, dst):
            onnx.save_model(
                _make_small_model(),
                path,
                save_as_external_data=external or path == dst,
                location=f"{path.name}.data",
                size_threshold=0,
            )
        before = {p: p.read_bytes() for p in tmp_path.iterdir()}
        denied = src.with_suffix(".onnx.data") if external else src
        original = Path.open

        def fail_read(path, *args, **kwargs):
            if path == denied:
                raise PermissionError(errno.EACCES, "source unavailable")
            return original(path, *args, **kwargs)

        def fail_publish(path, target):
            assert target == dst
            assert dst.read_bytes() == before[dst]
            raise PermissionError(errno.EACCES, "destination unavailable")

        with monkeypatch.context() as patch:
            if failure == "read":
                patch.setattr(Path, "open", fail_read)
            else:
                patch.setattr(Path, "replace", fail_publish)
            with pytest.raises(ONNXSaveError, match="unavailable"):
                copy_onnx_model(src, dst)
        assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before

    @pytest.mark.parametrize("counts", [(4, 0), (4, 2), (0, 0)])
    def test_zero_length_external_range_does_not_read_the_next_file(
        self, tmp_path: Path, counts: tuple[int, int]
    ) -> None:
        src = tmp_path / "src.onnx"
        dst = tmp_path / "dst.onnx"
        model = helper.make_model(helper.make_graph([], "ranges", [], []))
        arrays = [np.arange(n, dtype=np.float32) for n in counts]
        for i, values in enumerate(arrays):
            tensor = numpy_helper.from_array(values, name=f"tensor_{i}")
            name = f"{tensor.name}.bin"
            external_data_helper.set_external_data(tensor, location=name, offset=values.itemsize)
            external_data_helper.save_external_data(tensor, str(tmp_path))
            external_data_helper.set_external_data(
                tensor, location=name, offset=values.itemsize, length=0
            )
            tensor.ClearField("raw_data")
            model.graph.initializer.append(tensor)
        onnx.save_model(model, src)

        copy_onnx_model(src, dst)

        loaded = onnx.load(dst).graph.initializer
        stored = onnx.load(dst, load_external_data=False).graph.initializer
        for tensor, reference, expected in zip(loaded, stored, arrays, strict=True):
            assert tensor.raw_data == expected.tobytes()
            assert external_data_helper.uses_external_data(reference) == bool(expected.size)
        assert dst.with_suffix(".onnx.data").exists() == any(counts)

    def test_copy_no_external_data(self, tmp_path: Path) -> None:
        """Copy model without external data — simple file copy."""
        model = _make_small_model()
        src = tmp_path / "src" / "model.onnx"
        src.parent.mkdir()
        onnx.save(model, str(src))

        dst = tmp_path / "dst" / "model.onnx"
        copy_onnx_model(src, dst)

        assert dst.exists()
        loaded = onnx.load(str(dst))
        assert len(loaded.graph.node) == 1

    @pytest.mark.parametrize("linked", [False, True])
    def test_copy_with_external_data(self, tmp_path: Path, linked: bool) -> None:
        """Copy model with external data — .onnx + .data both copied."""
        model = _make_small_model()
        src = tmp_path / "src" / "model.onnx"
        src.parent.mkdir()
        onnx.save_model(
            model,
            str(src),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=0,
        )
        weights = src.parent / "model.onnx.data"
        if linked:
            # A Hub snapshot may link the graph's weights to a shared blob.
            weights.symlink_to(weights.rename(tmp_path / "blob"))
        assert weights.exists()

        dst = tmp_path / "dst" / "copied.onnx"
        copy_onnx_model(src, dst)

        assert dst.exists()
        assert (dst.parent / "copied.onnx.data").read_bytes() == weights.read_bytes()
        # Verify loadable with weights
        loaded = onnx.load(str(dst))
        assert len(loaded.graph.node) == 1
        weight = numpy_helper.to_array(loaded.graph.initializer[0])
        assert weight.shape == (4, 2)

    def test_consolidation_rejects_linked_weights_outside_model_directory(self, tmp_path: Path):
        src = tmp_path / "src" / "model.onnx"
        src.parent.mkdir()
        model = _make_small_model()
        model.graph.initializer.append(numpy_helper.from_array(np.arange(3), name="other"))
        onnx.save_model(
            model, src, save_as_external_data=True, all_tensors_to_one_file=False, size_threshold=0
        )
        weights = src.parent / get_external_data_files(src)[0]
        weights.symlink_to(weights.rename(tmp_path / "blob"))
        dst = tmp_path / "dst" / "model.onnx"
        with pytest.raises(ONNXSaveError, match="outside model directory"):
            copy_onnx_model(src, dst)
        assert not list(dst.parent.iterdir())

    @pytest.mark.parametrize("unreadable", [False, True])
    def test_copy_consolidates_sparse_values_and_indices(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: bool
    ) -> None:
        from pathlib import Path

        src = tmp_path / "src" / "model.onnx"
        src.parent.mkdir()
        model = _make_filled_model(1.0, (512,))
        weight = model.graph.initializer.pop()
        dense = numpy_helper.to_array(weight)
        indices = np.flatnonzero(dense).astype(np.int64)
        values = dense.ravel()[indices]
        sparse = helper.make_sparse_tensor(
            numpy_helper.from_array(values, name=weight.name),
            numpy_helper.from_array(indices),
            dense.shape,
        )
        for field in ("values", "indices"):
            tensor = getattr(sparse, field)
            external_data_helper.set_external_data(
                tensor, location=f"{field}.data", offset=dense.itemsize
            )
            external_data_helper.save_external_data(tensor, str(src.parent))
            tensor.ClearField("raw_data")
        model.graph.sparse_initializer.append(sparse)
        model.functions.append(
            helper.make_function(
                "local",
                "Fallback",
                [model.graph.input[0].name],
                [model.graph.output[0].name],
                list(model.graph.node),
                model.opset_import,
                attribute_protos=[helper.make_attribute("fallback", sparse.values)],
            )
        )
        onnx.save_model(model, src)

        dst = tmp_path / "dst" / "copied.onnx"
        if unreadable:
            save_onnx(_make_filled_model(2.0, (512,)), dst, threshold_size=0)
            before = {p: p.read_bytes() for p in dst.parent.iterdir()}
            original = Path.open

            def deny_indices(path, *args, **kwargs):
                if path == src.parent / "indices.data":
                    raise PermissionError(errno.EACCES, "source unavailable")
                return original(path, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(Path, "open", deny_indices)
                with pytest.raises(ONNXSaveError, match="source unavailable"):
                    copy_onnx_model(src, dst)
            assert {p: p.read_bytes() for p in dst.parent.iterdir()} == before
            return

        # Only a graph retaining external references fits this simulated limit.
        monkeypatch.setattr(onnx.checker, "MAXIMUM_PROTOBUF", values.nbytes)
        copy_onnx_model(src, dst)

        result = onnx.load(dst, load_external_data=False)
        copied = result.graph.sparse_initializer[0]
        default = result.functions[0].attribute_proto[0].t
        assert get_external_data_files(dst) == [dst.name + ".data"]
        for tensor, expected in (
            (copied.values, values),
            (copied.indices, indices),
            (default, values),
        ):
            assert external_data_helper.uses_external_data(tensor)
            assert not tensor.HasField("raw_data")
            np.testing.assert_array_equal(
                numpy_helper.to_array(tensor, base_dir=str(dst.parent)), expected
            )
        assert set(cleanup_onnx(dst)) == {dst, dst.with_suffix(".onnx.data")}
        assert get_external_data_files(src) == ["indices.data", "values.data"]

    def test_rejected_consolidation_preserves_linked_destination(self, tmp_path: Path) -> None:
        src = tmp_path / "src.onnx"
        model = _make_small_model()
        model.graph.initializer.append(numpy_helper.from_array(np.arange(3), name="other"))
        onnx.save_model(
            model, src, save_as_external_data=True, all_tensors_to_one_file=False, size_threshold=0
        )
        dst = tmp_path / "dst.onnx"
        sidecar = dst.with_name(f"{dst.name}.data")
        onnx.save_model(
            _make_small_model(),
            dst,
            save_as_external_data=True,
            location=sidecar.name,
            size_threshold=0,
        )
        alias = tmp_path / "alias.onnx"
        alias.hardlink_to(dst)
        original = dst.read_bytes(), sidecar.read_bytes()

        with pytest.raises(ONNXSaveError, match="hard-linked graph"):
            copy_onnx_model(src, dst)

        assert (dst.read_bytes(), sidecar.read_bytes()) == original
        assert dst.samefile(alias)

    def test_copy_creates_dst_dir(self, tmp_path: Path) -> None:
        """Destination directory is created if it doesn't exist."""
        model = _make_small_model()
        src = tmp_path / "model.onnx"
        onnx.save(model, str(src))

        dst = tmp_path / "deep" / "nested" / "dir" / "model.onnx"
        copy_onnx_model(src, dst)
        assert dst.exists()

    def test_copy_invalid_file_falls_back(self, tmp_path: Path) -> None:
        """Non-ONNX file falls back to simple copy."""
        src = tmp_path / "fake.onnx"
        src.write_text("not a real onnx file")

        dst = tmp_path / "dst" / "fake.onnx"
        copy_onnx_model(src, dst)

        assert dst.exists()
        assert dst.read_text() == "not a real onnx file"

    def test_copy_overwrites_existing_dst_no_external_data(self, tmp_path: Path) -> None:
        """Pre-existing dst (no external data) is overwritten byte-for-byte by src."""
        src = tmp_path / "src.onnx"
        dst = tmp_path / "dst.onnx"

        onnx.save(_make_filled_model(1.0, (4, 4)), str(src))
        onnx.save(_make_filled_model(99.0, (8, 8)), str(dst))  # pre-existing, different

        pre_dst_bytes = dst.read_bytes()
        src_bytes = src.read_bytes()
        assert pre_dst_bytes != src_bytes

        copy_onnx_model(src, dst)

        post_dst_bytes = dst.read_bytes()
        assert post_dst_bytes == src_bytes
        assert post_dst_bytes != pre_dst_bytes
        assert not (tmp_path / "dst.onnx.data").exists()

    def test_copy_overwrites_existing_dst_with_external_data(self, tmp_path: Path) -> None:
        """A replacement graph uses a fresh, byte-identical copy of the source weights."""
        src = tmp_path / "src.onnx"
        dst = tmp_path / "dst.onnx"
        src_data = tmp_path / "src.onnx.data"
        dst_data = tmp_path / "dst.onnx.data"

        onnx.save_model(
            _make_filled_model(2.0, (64, 64)),
            str(src),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="src.onnx.data",
            size_threshold=0,
        )
        onnx.save_model(
            _make_filled_model(999.0, (32, 32)),
            str(dst),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="dst.onnx.data",
            size_threshold=0,
        )

        src_data_bytes = src_data.read_bytes()
        pre_dst_data_bytes = dst_data.read_bytes()
        pre_dst_onnx_bytes = dst.read_bytes()
        assert src_data_bytes != pre_dst_data_bytes

        copy_onnx_model(src, dst)

        # Readers of the old graph can still open its original weights.
        assert dst_data.read_bytes() == pre_dst_data_bytes
        (published,) = get_external_data_files(dst)
        assert published != dst_data.name
        assert (dst.parent / published).read_bytes() == src_data_bytes

        # .onnx file no longer matches old dst
        assert dst.read_bytes() != pre_dst_onnx_bytes

        # .onnx matches src modulo external_data.location field
        src_model = onnx.load(str(src), load_external_data=False)
        dst_model = onnx.load(str(dst), load_external_data=False)
        assert _serialize_without_external_location(
            src_model
        ) == _serialize_without_external_location(dst_model)

        # Every reference must point at the published generation.
        for tensor in external_data_helper._get_all_tensors(dst_model):
            if tensor.data_location == TensorProto.EXTERNAL:
                info = external_data_helper.ExternalDataInfo(tensor)
                assert info.location == published

        # Semantic check: loaded initializer arrays are equal
        src_full = onnx.load(str(src), load_external_data=True)
        dst_full = onnx.load(str(dst), load_external_data=True)
        src_arr = numpy_helper.to_array(src_full.graph.initializer[0])
        dst_arr = numpy_helper.to_array(dst_full.graph.initializer[0])
        assert np.array_equal(src_arr, dst_arr)


class TestCopyOnnxModelDiskFull:
    """copy_onnx_model surfaces a clear error and cleans up on a failed write."""

    def test_copy_disk_full_raises_and_cleans_dst(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "src.onnx"
        dst = tmp_path / "out" / "dst.onnx"
        onnx.save(_make_small_model(), str(src))  # valid, no external data
        # This model has no external data, so the copy never writes this file.
        unrelated = dst.with_name(dst.name + ".data")
        unrelated.parent.mkdir()
        unrelated.touch()

        def fail_write(source, destination):
            destination.write(source.read(1))
            raise OSError(errno.ENOSPC, "simulated write failure")

        monkeypatch.setattr(shutil, "copyfileobj", fail_write)

        with pytest.raises(ONNXSaveError) as exc_info:
            copy_onnx_model(src, dst)

        err = exc_info.value
        assert err.disk_full is True
        assert isinstance(err, OSError)
        assert err.errno == errno.ENOSPC  # preserved for callers inspecting e.errno
        assert "disk space" in str(err).lower()
        # The truncated destination must not be left behind.
        assert not dst.exists()
        assert unrelated.exists()
