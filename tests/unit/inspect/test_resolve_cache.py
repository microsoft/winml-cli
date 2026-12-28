# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Cache discovery with and without a build manifest."""

from pathlib import Path

import pytest

from winml.modelkit.cache import get_model_dir
from winml.modelkit.inspect import resolve_cache
from winml.modelkit.utils import MANIFEST_FILENAME, ManifestStage, WinMLManifest


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("WINML_CACHE_DIR", str(tmp_path))
    directory = get_model_dir("test/model")
    directory.mkdir(parents=True)
    return directory


def test_completed_manifest_stages_require_files(model_dir: Path) -> None:
    exported = model_dir / "export.onnx"
    with exported.open("wb") as stream:
        stream.truncate(1024 * 1024)
    (model_dir / "compiled.onnx").mkdir()
    WinMLManifest(
        stages=[
            ManifestStage(name="export", status="completed", filename=exported.name),
            ManifestStage(name="optimize", status="completed", filename="missing.onnx"),
            ManifestStage(name="quantize", status="completed"),
            ManifestStage(name="compile", status="completed", filename="compiled.onnx"),
        ]
    ).save(model_dir / MANIFEST_FILENAME)

    cache = resolve_cache("test/model")

    assert cache.total_cached == 1
    assert cache.total_size_mb == exported.stat().st_size / (1024 * 1024)
    assert [stage.path for stage in cache.stages if stage.cached] == [str(exported)]
    for stage in cache.stages:
        if stage.stage != "export":
            assert stage.cached is False
            assert stage.path is None
            assert stage.size_mb is None


def test_skipped_stage_ignores_stale_file(model_dir: Path) -> None:
    stale = model_dir / "old_export.onnx"
    stale.touch()
    WinMLManifest(
        stages=[ManifestStage(name="export", status="skipped", filename=stale.name)]
    ).save(model_dir / MANIFEST_FILENAME)

    assert resolve_cache("test/model").total_cached == 0


def test_legacy_scan_ignores_directories_before_matching_stage_names(model_dir: Path) -> None:
    (model_dir / "old_export.onnx").mkdir()
    (model_dir / "old_optimize.onnx").mkdir()
    optimized = model_dir / "old_optimized.onnx"
    optimized.touch()

    cache = resolve_cache("test/model")

    assert cache.total_cached == 1
    assert {s.stage: s.path for s in cache.stages if s.cached} == {"optimize": str(optimized)}
