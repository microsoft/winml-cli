# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for WinMLManifest dataclass (utils/manifest.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from winml.modelkit.utils.manifest import (
    MANIFEST_FILENAME,
    ManifestStage,
    WinMLManifest,
)


def test_lock_directory_override_works_without_a_home(tmp_path, monkeypatch):
    from winml.modelkit.utils.manifest import _artifact_lock, _artifact_lock_path

    def no_home():
        raise RuntimeError("home unavailable")

    monkeypatch.setattr("winml.modelkit.utils.manifest.Path.home", no_home)
    monkeypatch.delenv("WINML_ARTIFACT_LOCK_DIR", raising=False)
    with pytest.raises(RuntimeError, match="WINML_ARTIFACT_LOCK_DIR"), _artifact_lock(tmp_path):
        pytest.fail("missing lock namespace must prevent access")

    root = tmp_path / "locks"
    monkeypatch.setenv("WINML_ARTIFACT_LOCK_DIR", str(root))
    with _artifact_lock(tmp_path / "models"):
        assert _artifact_lock_path().parent == root
        assert _artifact_lock_path().is_file()


@pytest.mark.parametrize("invalid_database", [False, True])
@pytest.mark.parametrize("publish", [False, True])
def test_lock_database_errors_report_the_override_only_during_acquisition(
    tmp_path, publish, invalid_database
):
    import sqlite3
    from unittest.mock import Mock, patch

    from filelock import Timeout

    from winml.modelkit.utils.manifest import _artifact_lock

    error_type = ValueError if invalid_database else sqlite3.OperationalError
    error = error_type("readonly database")
    with patch("filelock.ReadWriteLock") as factory:
        lock = factory.return_value
        acquire = lock.acquire_write if publish else lock.acquire_read
        acquire.side_effect = [Timeout("busy"), error] if publish else error
        with (
            pytest.raises(RuntimeError, match="WINML_ARTIFACT_LOCK_DIR") as failure,
            _artifact_lock(tmp_path, publish=publish),
        ):
            pytest.fail("the database failed before access was granted")
        assert failure.value.__cause__ is error
        assert str(error) in str(failure.value)
        lock.close.assert_called_once_with()

    operation = Mock(side_effect=error)
    with (
        pytest.raises(error_type) as body_error,
        _artifact_lock(tmp_path, publish=publish),
    ):
        operation()
    assert body_error.value is error


def test_relative_lock_directory_keeps_validation_details(monkeypatch):
    from winml.modelkit.utils.manifest import _artifact_lock_path

    monkeypatch.setenv("WINML_ARTIFACT_LOCK_DIR", "relative")
    with pytest.raises(ValueError, match="must be an absolute directory"):
        _artifact_lock_path()


@pytest.mark.parametrize("publish", [True, False])
def test_nested_artifact_locks_release_after_success_and_failure(tmp_path, publish):
    from winml.modelkit.utils.manifest import _active_lock, _artifact_lock

    with _artifact_lock(tmp_path, publish=publish):
        with _artifact_lock(tmp_path / "nested"):
            assert _active_lock.publishing is publish
        if publish:
            with _artifact_lock(tmp_path, publish=True):
                assert _active_lock.publishing
        else:
            with (
                pytest.raises(RuntimeError, match="Cannot publish"),
                _artifact_lock(tmp_path, publish=True),
            ):
                pytest.fail("read lock promoted")
    assert not hasattr(_active_lock, "publishing")
    with pytest.raises(ValueError), _artifact_lock(tmp_path, publish=publish):
        int(tmp_path.name + "-invalid")
    assert not hasattr(_active_lock, "publishing")
    with _artifact_lock(tmp_path, publish=not publish):
        assert _active_lock.publishing is not publish


@pytest.mark.parametrize("publish", [True, False])
def test_unfinished_publication_blocks_descendants(tmp_path, publish):
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER, _artifact_lock

    root = tmp_path / "bundle"
    root.mkdir()
    marker = root / _PUBLICATION_MARKER
    marker.touch()
    with (
        pytest.raises(RuntimeError, match="Unfinished model publication"),
        _artifact_lock(root / "nested", publish=publish),
    ):
        pytest.fail("incomplete bundle was opened")
    with (
        _artifact_lock(tmp_path / "other"),
        pytest.raises(RuntimeError, match="Unfinished model publication"),
        _artifact_lock(root),
    ):
        pytest.fail("nested read of incomplete bundle")
    marker.unlink()
    with _artifact_lock(root, publish=publish):
        assert not marker.exists()


@pytest.mark.parametrize("blocked_parent", ["readers", "bundle"])
def test_linked_graph_checks_both_publication_directories(tmp_path, monkeypatch, blocked_parent):
    import numpy as np
    import onnx

    from winml.modelkit.onnx import load_onnx
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER, _artifact_lock

    source = tmp_path / "bundle" / "model.onnx"
    alias = tmp_path / "readers" / "alias.onnx"
    source.parent.mkdir()
    alias.parent.mkdir()
    values = np.arange(4, dtype=np.float32)
    tensor = onnx.numpy_helper.from_array(values, name="weights")
    model = onnx.helper.make_model(onnx.helper.make_graph([], "fixture", [], [], [tensor]))
    onnx.save_model(
        model, source, save_as_external_data=True, location="weights.bin", size_threshold=0
    )
    (source.parent / "weights.bin").rename(alias.parent / "weights.bin")
    try:
        alias.symlink_to(source)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        alias.hardlink_to(source)
        resolve = Path.resolve

        def resolve_graph(p, *args, **kwargs):
            return source if p == alias else resolve(p, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve_graph)
    marker = tmp_path / blocked_parent / _PUBLICATION_MARKER
    marker.touch()
    with pytest.raises(RuntimeError, match="Unfinished model publication"):
        load_onnx(alias, validate=False)
    with (
        _artifact_lock(tmp_path),
        pytest.raises(RuntimeError, match="Unfinished model publication"),
    ):
        load_onnx(alias, validate=False)
    marker.unlink()
    loaded = load_onnx(alias, validate=False)
    assert loaded.graph.initializer[0].raw_data == values.tobytes()


def test_replaced_graph_is_rejected_on_deferred_open(tmp_path):
    from winml.modelkit.utils.manifest import _artifact_lock, _check_selected_graph, _selected_graph

    model = tmp_path / "model.onnx"
    model.touch()
    with _artifact_lock(tmp_path):
        selected = _selected_graph(model)
        _check_selected_graph(model, selected)
    newer = tmp_path / "replacement.onnx"
    newer.touch()
    newer.replace(model)
    with _artifact_lock(tmp_path), pytest.raises(RuntimeError, match="Selected model changed"):
        _check_selected_graph(model, selected)


class TestManifestStage:
    """ManifestStage construction and serialisation."""

    def test_minimal(self) -> None:
        s = ManifestStage(name="export", status="completed")
        assert s.name == "export"
        assert s.filename is None

    def test_with_quant_metrics(self) -> None:
        s = ManifestStage(
            name="quantize",
            status="completed",
            filename="quantized.onnx",
            elapsed_seconds=1.5,
            nodes_quantized=42,
            nodes_skipped=3,
        )
        assert s.nodes_quantized == 42
        assert s.nodes_skipped == 3


class TestWinMLManifestRoundTrip:
    """Serialise → deserialise round-trip."""

    def test_to_dict_injects_schema_version(self) -> None:
        m = WinMLManifest(source="hf", final_artifact="model.onnx")
        d = m.to_dict()
        assert d["schema_version"] == 1
        assert d["source"] == "hf"

    def test_none_fields_omitted(self) -> None:
        m = WinMLManifest(source="export", final_artifact="model.onnx")
        d = m.to_dict()
        assert "model_id" not in d
        assert "cache_key" not in d

    def test_stage_none_fields_omitted(self) -> None:
        m = WinMLManifest(
            source="hf",
            final_artifact="model.onnx",
            stages=[ManifestStage(name="optimize", status="skipped")],
        )
        d = m.to_dict()
        stage = d["stages"][0]
        assert "filename" not in stage
        assert "elapsed_seconds" not in stage

    def test_round_trip(self) -> None:
        original = WinMLManifest(
            source="hf",
            model_id="microsoft/resnet-50",
            task="image-classification",
            final_artifact="model.onnx",
            elapsed_seconds=12.345,
            stages=[
                ManifestStage(
                    name="export",
                    status="completed",
                    filename="export.onnx",
                    elapsed_seconds=5.0,
                ),
                ManifestStage(name="quantize", status="skipped"),
            ],
        )
        d = original.to_dict()
        restored = WinMLManifest.from_dict(d)
        assert restored.source == original.source
        assert restored.model_id == original.model_id
        assert restored.task == original.task
        assert restored.elapsed_seconds == original.elapsed_seconds
        assert len(restored.stages) == 2
        assert restored.stages[0].name == "export"
        assert restored.stages[0].filename == "export.onnx"
        assert restored.stages[1].status == "skipped"

    def test_forward_compat_extras(self) -> None:
        """Unknown keys in JSON land in ``extras`` instead of crashing."""
        d = {
            "schema_version": 1,
            "source": "hf",
            "final_artifact": "model.onnx",
            "future_field": "hello",
        }
        m = WinMLManifest.from_dict(d)
        assert m.extras["future_field"] == "hello"

    def test_forward_compat_stage_extras(self) -> None:
        """Unknown keys inside a stage land in stage ``extras``."""
        d = {
            "schema_version": 1,
            "source": "hf",
            "final_artifact": "model.onnx",
            "stages": [
                {
                    "name": "export",
                    "status": "completed",
                    "future_metric": 42,
                }
            ],
        }
        m = WinMLManifest.from_dict(d)
        assert m.stages[0].extras["future_metric"] == 42
        # Round-trip preserves the extra
        rt = WinMLManifest.from_dict(m.to_dict())
        assert rt.stages[0].extras["future_metric"] == 42


class TestWinMLManifestIO:
    """File I/O helpers."""

    def test_save_and_load(self, tmp_path: Path) -> None:
        m = WinMLManifest(
            source="onnx",
            final_artifact="model.onnx",
            input_onnx="input.onnx",
            stages=[
                ManifestStage(
                    name="optimize",
                    status="completed",
                    filename="optimized.onnx",
                    elapsed_seconds=2.0,
                )
            ],
        )
        path = tmp_path / MANIFEST_FILENAME
        m.save(path)
        assert path.exists()

        loaded = WinMLManifest.load(path)
        assert loaded.source == "onnx"
        assert loaded.input_onnx == "input.onnx"
        assert len(loaded.stages) == 1

    def test_save_sanitizes_path_objects(self, tmp_path: Path) -> None:
        """Path values in export_stats are coerced to strings, not dropped."""
        m = WinMLManifest(
            source="export",
            final_artifact="model.onnx",
            export_stats={"output_path": tmp_path / "model.onnx", "count": 5},
        )
        path = tmp_path / MANIFEST_FILENAME
        m.save(path)
        data = json.loads(path.read_text())
        assert isinstance(data["export_stats"]["output_path"], str)
        assert data["export_stats"]["count"] == 5  # numeric stays numeric

    def test_save_sanitizes_numpy_scalars(self, tmp_path: Path) -> None:
        """Numpy scalars in export_stats are coerced to native Python types."""
        import numpy as np

        m = WinMLManifest(
            source="export",
            final_artifact="model.onnx",
            export_stats={
                "accuracy": np.float32(0.95),
                "count": np.int64(42),
                "flag": np.bool_(True),
            },
        )
        path = tmp_path / MANIFEST_FILENAME
        m.save(path)
        data = json.loads(path.read_text())
        assert data["export_stats"]["accuracy"] == pytest.approx(0.95, abs=1e-5)
        assert data["export_stats"]["count"] == 42
        assert isinstance(data["export_stats"]["count"], int)
        assert data["export_stats"]["flag"] is True

    def test_find_discovers_multiple(self, tmp_path: Path) -> None:
        for name in ["build_manifest.json", "feat_aaa_build_manifest.json"]:
            (tmp_path / name).write_text(
                json.dumps({"schema_version": 1, "source": "hf", "final_artifact": "model.onnx"})
            )
        found = WinMLManifest.find(tmp_path)
        assert len(found) == 2

    def test_find_skips_corrupt(self, tmp_path: Path) -> None:
        (tmp_path / MANIFEST_FILENAME).write_text("not json{{{")
        found = WinMLManifest.find(tmp_path)
        assert found == []

    def test_json_on_disk_matches_schema(self, tmp_path: Path) -> None:
        """Verify the on-disk JSON has schema_version and is valid."""
        m = WinMLManifest(
            source="export",
            model_id="test/model",
            task="image-classification",
            final_artifact="model.onnx",
            export_stats={"tagged_nodes": 10},
        )
        path = tmp_path / MANIFEST_FILENAME
        m.save(path)
        raw = json.loads(path.read_text())
        assert raw["schema_version"] == 1
        assert raw["source"] == "export"
        assert raw["export_stats"]["tagged_nodes"] == 10

    def test_save_and_load_use_explicit_utf8_encoding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Manifest I/O passes explicit UTF-8 encoding and round-trips non-ASCII text."""
        seen_encodings: list[str | None] = []
        orig_write = Path.write_text
        orig_read = Path.read_text

        def tracked_write(
            self: Path,
            data: str,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> int:
            if self.name == MANIFEST_FILENAME:
                seen_encodings.append(encoding)
            return orig_write(self, data, encoding=encoding, errors=errors, newline=newline)

        def tracked_read(
            self: Path,
            encoding: str | None = None,
            errors: str | None = None,
        ) -> str:
            if self.name == MANIFEST_FILENAME:
                seen_encodings.append(encoding)
            return orig_read(self, encoding=encoding, errors=errors)

        monkeypatch.setattr(Path, "write_text", tracked_write)
        monkeypatch.setattr(Path, "read_text", tracked_read)

        m = WinMLManifest(
            source="export",
            model_id="org/模型-测试",
            task="text-generation",
            final_artifact="模型.onnx",
        )
        path = tmp_path / MANIFEST_FILENAME
        m.save(path)
        loaded = WinMLManifest.load(path)
        assert loaded.model_id == "org/模型-测试"
        assert loaded.final_artifact == "模型.onnx"
        assert seen_encodings == ["utf-8", "utf-8"]
