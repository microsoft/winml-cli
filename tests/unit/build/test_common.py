# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Tests for the optimize/analyze loop and publication of staged rebuilds."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import pytest
from filelock import ReadWriteLock

from winml.modelkit.build import build_onnx_model
from winml.modelkit.build.common import run_optimize_analyze_loop
from winml.modelkit.compiler import CompileResult
from winml.modelkit.config import WinMLBuildConfig


def _config() -> WinMLBuildConfig:
    """Minimal config with autoconf enabled and no optim flags."""
    config = WinMLBuildConfig.from_dict(
        {
            "loader": {"task": "depth-estimation"},
            "export": {"opset_version": 17},
            "optim": {},
            "quant": None,
            "compile": {"execution_provider": "openvino"},
        }
    )
    config.auto = True
    return config


def _errored_analysis():
    """AnalyzeResult that reports unsupported nodes and no autoconf opportunities."""
    from winml.modelkit.analyze import AnalyzeResult, LintResult
    from winml.modelkit.optim import WinMLOptimizationConfig

    opt = WinMLOptimizationConfig()  # empty -> autoconf converges immediately
    lint = LintResult(
        errors=1,
        warnings=0,
        info=0,
        passed=False,
        error_patterns=["Resize"],
        warning_patterns=[],
        information=[],
        optimization_config=opt,
    )
    return AnalyzeResult(lint=lint, optimization_config=opt)


def _patched_loop(tmp_path: Path):
    """Patch the loop's stage functions to avoid real optimize/analyze/copy."""
    return (
        patch(
            "winml.modelkit.build.common.optimize_onnx",
            side_effect=lambda **kw: Path(kw["output"]).write_text("mock"),
        ),
        patch(
            "winml.modelkit.build.common.analyze_onnx",
            return_value=_errored_analysis(),
        ),
        patch(
            "winml.modelkit.build.common.copy_onnx_model",
            side_effect=lambda src, dst: Path(dst).write_text("mock"),
        ),
    )


class TestAllowUnsupportedNodesGate:
    """The unsupported-nodes RuntimeError is gated by allow_unsupported_nodes."""

    def test_raises_by_default(self, tmp_path: Path) -> None:
        model = tmp_path / "in.onnx"
        model.write_text("mock")
        optimized = tmp_path / "out.onnx"
        p_opt, p_analyze, p_copy = _patched_loop(tmp_path)
        expect_raise = pytest.raises(RuntimeError, match="Unsupported nodes persist")

        with p_opt, p_analyze, p_copy, expect_raise:
            run_optimize_analyze_loop(
                model_path=model,
                optimized_path=optimized,
                config=_config(),
                ep="openvino",
                device="gpu",
                max_optim_iterations=1,
            )

    def test_warns_instead_of_raising_when_allowed(self, tmp_path: Path, caplog) -> None:
        model = tmp_path / "in.onnx"
        model.write_text("mock")
        optimized = tmp_path / "out.onnx"
        p_opt, p_analyze, p_copy = _patched_loop(tmp_path)

        with (
            p_opt,
            p_analyze,
            p_copy,
            caplog.at_level("WARNING", logger="winml.modelkit.build.common"),
        ):
            result = run_optimize_analyze_loop(
                model_path=model,
                optimized_path=optimized,
                config=_config(),
                ep="openvino",
                device="gpu",
                max_optim_iterations=1,
                allow_unsupported_nodes=True,
            )

        # No raise; loop returns its 5-tuple and logs a warning.
        assert result[0] == optimized
        assert "Unsupported nodes persist" in caplog.text


def _save_graph(path: Path, location: str | None = None) -> None:
    weight = onnx.numpy_helper.from_array(np.arange(4, dtype=np.float32), name=path.stem)
    graph = onnx.helper.make_graph([], path.stem, [], [], [weight])
    if location:
        (path.parent / location).parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        onnx.helper.make_model(graph),
        path,
        save_as_external_data=location is not None,
        location=location,
        size_threshold=0,
    )


_PROVIDER_FILES = (
    "nested/runtime.ctx",
    "nested/runtime.1234567890abcdef.ctx",
    "partition_schematic.bin",
)


def _compile_bundle(*, model_path: Path, output_path: Path, **kwargs: object) -> CompileResult:
    for name in _PROVIDER_FILES:
        sidecar = output_path.parent / name
        sidecar.parent.mkdir(exist_ok=True)
        sidecar.write_bytes(model_path.read_bytes())
    (output_path.parent / "nested" / "provider.lock").touch()
    _save_graph(output_path)
    return CompileResult(success=True, output_path=output_path)


@pytest.mark.parametrize(
    ("owner", "name"),
    [*product(("input", "neighbor"), _PROVIDER_FILES), ("nested_neighbor", _PROVIDER_FILES[0])],
)
def test_provider_outputs_preserve_weights_before_cleanup(
    tmp_path: Path, name: str, owner: str
) -> None:
    source = tmp_path / "input.onnx"
    out = tmp_path / "out"
    out.mkdir()
    _save_graph(source, f"out/{name}" if owner == "input" else None)
    if owner == "neighbor":
        _save_graph(out / "neighbor.onnx", name)
    elif owner == "nested_neighbor":
        _save_graph((out / name).with_name("neighbor.onnx"), Path(name).name)
    _save_graph(out / "quantized.onnx")
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

    with (
        patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle),
        pytest.raises(ValueError),
    ):
        build_onnx_model(source, config=_config(), output_dir=out, rebuild=True, skip_optimize=True)

    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("neighbor", ["ancestor", "mlir", "mlirbc", "alias"])
def test_overlapping_publication_preserves_graph_dependencies(
    tmp_path: Path, neighbor: str
) -> None:
    from types import SimpleNamespace

    from winml.modelkit.build.common import _StagedRebuild

    out = tmp_path / "nested"
    out.mkdir()
    data = out / "model.onnx.data"
    if neighbor == "ancestor":
        _save_graph(tmp_path / "reference.onnx", data.relative_to(tmp_path).as_posix())
    else:
        _save_graph(out / "model.onnx", data.name)
    target = data
    tensors = [SimpleNamespace(file=data.name)]
    if neighbor == "alias":
        target = out / "model.mlir"
        target.write_bytes(data.read_bytes())
        try:
            (out / "other.mlir").symlink_to(target)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            (out / "other.mlir").hardlink_to(target)
        tensors = []
    elif neighbor != "ancestor":
        (out / f"other.{neighbor}").touch()
    original = target.read_bytes()
    stale = {target, out / "model.onnx"}
    with (
        patch("winml.modelkit.session.runtime_session._cgc_external_tensors", return_value=tensors),
        pytest.raises(ValueError, match=r"protected file|linked or non-file"),
        _StagedRebuild(out, set(), stale, set()).stage() as stage,
    ):
        (stage / target.name).write_bytes(original[::-1])
    assert target.read_bytes() == original


@pytest.mark.parametrize("failure", [False, True])
def test_first_build_only_publishes_complete_stages(tmp_path: Path, failure: bool) -> None:
    from winml.modelkit.build.common import _build_workspace

    config = _config()
    config.compile = None
    final = tmp_path / "model.onnx"

    def write() -> None:
        with _build_workspace(
            tmp_path, prefix="", stage_prefix="", config=config, rebuild=False
        ) as work:
            assert work != tmp_path
            _save_graph(work / final.name)
            assert not final.exists()
            if failure:
                raise RuntimeError("stage failed")

    if failure:
        with pytest.raises(RuntimeError, match="stage failed"):
            write()
        assert not final.exists()
    else:
        write()
        assert final.is_file()


def test_concurrent_build_waits_for_stage_to_restore_cwd(tmp_path: Path, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import chdir
    from threading import Event

    from winml.modelkit.build import common
    from winml.modelkit.onnx import load_onnx

    # Signal actual contention so the test never relies on thread timing.
    waiting = Event()
    guard = common._BUILD_CWD_LOCK

    class ObservedLock:
        def __enter__(self):
            if not guard.acquire(blocking=False):
                waiting.set()
                guard.acquire()

        def __exit__(self, *exc):
            guard.release()

    monkeypatch.setattr(common, "_BUILD_CWD_LOCK", ObservedLock())
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.onnx"
    _save_graph(source)
    expected = onnx.load(source)
    config = _config()
    config.compile = None
    first = tmp_path / "first"
    first.mkdir()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with (
            common._build_workspace(
                first, prefix="", stage_prefix="", config=config, rebuild=True
            ) as stage,
            chdir(stage),  # Export and quantization can temporarily change the process CWD.
        ):
            _save_graph(Path("model.onnx"))
            # A normal reader can still run while another build is staging.
            assert pool.submit(load_onnx, source, validate=False).result(timeout=5) == expected
            other = pool.submit(
                build_onnx_model,
                Path(source.name),
                config=config,
                output_dir=Path("second"),
                rebuild=True,
                skip_optimize=True,
            )
            other.add_done_callback(lambda _: waiting.set())
            assert waiting.wait(timeout=5)
            if other.done():
                other.result()
                pytest.fail("The second build completed inside another stage's working directory")
            assert not (stage / "second").exists()
        result = other.result(timeout=10)
    assert Path.cwd() == tmp_path
    assert (first / "model.onnx").is_file()
    assert result.final_onnx_path.absolute() == tmp_path / "second" / "model.onnx"
    assert onnx.load(result.final_onnx_path) == expected


def test_first_build_rejects_an_existing_unowned_stage(tmp_path: Path) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    output = tmp_path / "out"
    output.mkdir()
    neighbor = output / "optimized.onnx"
    _save_graph(neighbor, "unrelated.bin")
    before = neighbor.read_bytes()
    config = _config()
    config.compile = None
    with pytest.raises(ValueError, match=r"unrelated graph.*--rebuild"):
        build_onnx_model(source, config=config, output_dir=output, skip_optimize=True)
    assert neighbor.read_bytes() == before
    assert not (output / "model.onnx").exists()


def test_first_build_refreshes_stale_task_manifest(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _build_workspace
    from winml.modelkit.utils import MANIFEST_FILENAME, WinMLManifest

    config = _config()
    config.compile = None
    previous = tmp_path / MANIFEST_FILENAME
    WinMLManifest(task="image-classification", final_artifact="model.onnx").save(previous)
    with _build_workspace(
        tmp_path, prefix="", stage_prefix="", config=config, rebuild=False
    ) as work:
        _save_graph(work / "model.onnx")
    assert WinMLManifest.load(previous).task == config.loader.task


def test_rebuild_cannot_keep_a_concurrently_created_manifest(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _build_workspace
    from winml.modelkit.utils import MANIFEST_FILENAME, WinMLManifest

    config = _config()
    config.compile = None
    manifest = tmp_path / MANIFEST_FILENAME
    final = tmp_path / "model.onnx"
    with (
        pytest.raises(ValueError, match="manifest changed"),
        _build_workspace(tmp_path, prefix="", stage_prefix="", config=config, rebuild=True) as work,
    ):
        _save_graph(work / final.name)
        _save_graph(final, "winner.bin")
        winner = onnx.load(final)
        WinMLManifest(task="image-classification", final_artifact=final.name).save(manifest)
    assert onnx.load(final) == winner
    assert WinMLManifest.load(manifest).task == "image-classification"


def test_nested_publication_respects_child_recovery(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _StagedRebuild
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER

    child = tmp_path / "child"
    child.mkdir()
    marker = child / _PUBLICATION_MARKER
    marker.touch()
    with (
        pytest.raises(RuntimeError, match="Unfinished model publication"),
        _StagedRebuild(tmp_path, set(), set(), set()).stage() as work,
    ):
        (work / child.name).mkdir()
        (work / child.name / "context.bin").touch()
    assert list(child.iterdir()) == [marker]
    assert not (tmp_path / _PUBLICATION_MARKER).exists()


def test_stale_graph_has_a_sibling_alias(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    output = tmp_path / "out"
    output.mkdir()
    target = output / "quantized.onnx"
    _save_graph(target)
    alias = tmp_path / "other" / "neighbor.onnx"
    alias.parent.mkdir()
    alias.symlink_to(target)
    original = onnx.load(alias)
    with (
        pytest.raises(ValueError, match="protected file"),
        _StagedRebuild(output, set(), {target}, set()).stage(),
    ):
        pass
    assert onnx.load(alias) == original


@pytest.mark.parametrize("existing", [None, "model.mlir", "model.mlir.data", "model_metadata.json"])
def test_cached_conversion_requires_current_ownership(tmp_path: Path, existing: str | None) -> None:
    from contextlib import nullcontext

    from winml.modelkit.build.common import _StagedRebuild

    source = tmp_path / "model.onnx"
    _save_graph(source)
    targets = {tmp_path / name for name in ("model.mlir", "model.mlir.data", "model_metadata.json")}
    original = source.read_bytes()
    if existing:
        (tmp_path / existing).write_bytes(original)
    for content in (original[::-1], original):
        plan = _StagedRebuild(tmp_path, set(), targets, set(), source=source, verify_snapshot=True)
        with (
            pytest.raises(ValueError, match="unowned conversion") if existing else nullcontext(),
            plan.stage() as work,
        ):
            for target in targets:
                (work / target.name).write_bytes(content)
        if existing:
            assert (tmp_path / existing).read_bytes() == original
            break
        assert all(target.read_bytes() == content for target in targets)


def test_competing_first_build_reports_retry(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _build_workspace

    final = tmp_path / "model.onnx"
    with (
        pytest.raises(ValueError, match="Retry the build"),
        _build_workspace(
            tmp_path, prefix="", stage_prefix="", config=_config(), rebuild=False
        ) as work,
    ):
        _save_graph(work / final.name)
        _save_graph(final, "existing.bin")
        winner = onnx.load(final)
    assert onnx.load(final) == winner


def test_rebuild_protects_ancestor_of_output_alias(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    physical = tmp_path / "real" / "out"
    physical.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.mkdir()
    output = alias / "out"
    output.symlink_to(physical, target_is_directory=True)
    owner = alias / "reference.onnx"
    weights = output / "model.onnx.data"
    _save_graph(owner, f"out/{weights.name}")
    previous = onnx.load(owner)
    with (
        pytest.raises(ValueError, match="protected file"),
        _StagedRebuild(output, set(), {weights}, set()).stage() as work,
    ):
        (work / weights.name).write_bytes(weights.read_bytes()[::-1])
    assert onnx.load(owner) == previous


@pytest.mark.parametrize("weight", [False, True])
def test_rebuild_protects_retargeted_source(tmp_path: Path, weight: bool) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    output = tmp_path / "out"
    output.mkdir()
    source = tmp_path / "inputs" / "source.onnx"
    source.parent.mkdir()
    original = tmp_path / "old.onnx"
    _save_graph(original)
    source.symlink_to(original)
    target = output / "quantized.onnx"
    if weight:
        replacement = source.parent / "replacement.onnx"
        (source.parent / "shared").symlink_to(output, target_is_directory=True)
        _save_graph(replacement, f"shared/{target.name}")
    else:
        replacement = target
        _save_graph(replacement)
    before = target.read_bytes()
    with (
        pytest.raises(ValueError, match="protected file"),
        _StagedRebuild(output, set(), {target}, set(), source=source).stage(),
    ):
        source.unlink()
        source.symlink_to(replacement)
    assert target.read_bytes() == before


def test_first_build_preserves_lock_named_dependency(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    _save_graph(source)
    output = tmp_path / "output"
    output.mkdir()
    dependency = output / ".winml-rebuild.lock"
    _save_graph(output / "neighbor.onnx", dependency.name)
    before = dependency.read_bytes()
    with patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle):
        build_onnx_model(source, config=_config(), output_dir=output, skip_optimize=True)
    assert dependency.read_bytes() == before


@pytest.mark.parametrize("use_skipped_input", [False, True])
def test_first_build_preserves_skipped_graphs(tmp_path: Path, use_skipped_input: bool) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    output = tmp_path / "output"
    output.mkdir()
    skipped = output / "quantized.onnx"
    _save_graph(skipped, "quantized.onnx.data")
    original = {p: p.read_bytes() for p in output.glob("quantized.onnx*")}
    config = _config()
    config.compile = None
    result = build_onnx_model(
        skipped if use_skipped_input else source,
        config=config,
        output_dir=output,
        skip_optimize=True,
    )
    assert result.final_onnx_path.is_file()
    assert {p: p.read_bytes() for p in original} == original


def test_staged_rebuild_rechecks_disappearing_neighbors(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _rebuild_dependencies

    source = tmp_path / "source.onnx"
    _save_graph(source)
    neighbor = tmp_path / "neighbor.onnx"
    _save_graph(neighbor, _PROVIDER_FILES[0])
    shared = tmp_path / _PROVIDER_FILES[0]
    original = shared.read_bytes()
    scans = 0

    def scan(path: Path) -> tuple[set[str], set[str]]:
        nonlocal scans
        if path == neighbor:
            scans += 1
            if scans == 1:
                raise FileNotFoundError(path)
        return _rebuild_dependencies(path)

    with (
        patch("winml.modelkit.build.common._rebuild_dependencies", side_effect=scan),
        patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle),
        pytest.raises(ValueError, match="protected file"),
    ):
        build_onnx_model(
            source, config=_config(), output_dir=tmp_path, rebuild=True, skip_optimize=True
        )
    assert scans == 2
    assert shared.read_bytes() == original
    assert not (tmp_path / "model.onnx").exists()


def test_rebuild_preserves_unowned_provider_destination(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    _save_graph(source)
    out = tmp_path / "out"
    out.mkdir()
    other = out / _PROVIDER_FILES[-1]
    other.write_bytes(source.read_bytes()[::-1])
    before = other.read_bytes()
    with (
        patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle),
        pytest.raises(ValueError, match="unrelated file"),
    ):
        build_onnx_model(source, config=_config(), output_dir=out, rebuild=True, skip_optimize=True)
    assert other.read_bytes() == before
    assert not (out / "model.onnx").exists()


def test_prior_model_cannot_lose_lock_named_weights(tmp_path: Path) -> None:
    source = tmp_path / "source.onnx"
    _save_graph(source)
    out = tmp_path / "out"
    out.mkdir()
    weight = out / ".winml-rebuild.lock"
    _save_graph(out / "model.onnx", weight.name)
    before = weight.read_bytes()
    with patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle):
        build_onnx_model(source, config=_config(), output_dir=out, rebuild=True, skip_optimize=True)
    assert weight.read_bytes() == before


def test_provider_outputs_keep_relative_paths_and_existing_source(tmp_path: Path) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source, "original.weights")
    original = source.read_bytes()
    _save_graph(tmp_path / "compiled.onnx", _PROVIDER_FILES[0])
    stale = tmp_path / "quantized.onnx"
    _save_graph(stale)

    with patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle):
        result = build_onnx_model(
            source, config=_config(), output_dir=tmp_path, rebuild=True, skip_optimize=True
        )

    assert result.output_dir == tmp_path
    assert result.final_onnx_path == tmp_path / "model.onnx"
    assert result.final_onnx_path.read_bytes() == (tmp_path / "compiled.onnx").read_bytes()
    assert result.config_path.is_file()
    assert result.manifest_path and result.manifest_path.is_file()
    for name in _PROVIDER_FILES:
        assert (tmp_path / name).read_bytes() == (tmp_path / "optimized.onnx").read_bytes()
    assert source.read_bytes() == original
    assert not (tmp_path / "input.onnx.data").exists()
    assert not stale.exists()
    assert not (tmp_path / "nested" / "provider.lock").exists()


def test_snapshot_holds_directory_lock_but_releases_it_for_compilation(tmp_path: Path) -> None:
    from filelock import Timeout

    from winml.modelkit.build.common import _stage_input, _StagedRebuild
    from winml.modelkit.utils.manifest import _artifact_lock_path

    source = tmp_path / "source.onnx"
    _save_graph(source, "weights.bin")

    lock = _artifact_lock_path()
    plan = _StagedRebuild(tmp_path, set(), set(), set(), True, source)

    def snapshot(path: Path, stage: Path, directory: Path, reserved: set[Path]):
        with (
            pytest.raises(Timeout),
            ReadWriteLock(lock, is_singleton=False).acquire_write(timeout=0),
        ):
            pytest.fail("a second publisher acquired the lock during snapshot")
        return _stage_input(path, stage, directory, reserved)

    with (
        patch("winml.modelkit.build.common._stage_input", side_effect=snapshot),
        plan.stage() as stage,
        ReadWriteLock(lock, is_singleton=False).acquire_write(timeout=0),
    ):
        assert onnx.load(stage.parent / "input" / source.name) == onnx.load(source)


def test_repeated_builds_keep_compiler_intermediates_private(tmp_path: Path) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    out = tmp_path / "out"
    out.mkdir()
    neighbor = out / "private.onnx"
    _save_graph(neighbor, "other.weights")
    original = neighbor.read_bytes()

    def compile_with_intermediates(
        *, model_path: Path, output_path: Path, **kwargs: object
    ) -> CompileResult:
        for suffix in ("_ctx", "_ep_opt"):
            intermediate = model_path.with_stem(model_path.stem + suffix)
            _save_graph(intermediate, intermediate.name + ".data")
            intermediate.with_suffix(".onnx.meta.json").touch()
        _save_graph(model_path.parent / neighbor.name, "scratch/weights.bin")
        result = _compile_bundle(model_path=model_path, output_path=output_path)
        _save_graph(output_path, "weights.lock")
        return result

    with patch("winml.modelkit.build.common.compile_onnx", side_effect=compile_with_intermediates):
        for _ in range(2):
            build_onnx_model(
                source, config=_config(), output_dir=out, skip_optimize=True, rebuild=True
            )

    assert neighbor.read_bytes() == original
    assert not (out / "scratch" / "weights.bin").exists()
    for suffix in ("_ctx", "_ep_opt"):
        assert not list(out.glob(f"optimized{suffix}.onnx*"))
    assert (out / "weights.lock").read_bytes() == (out / "model.onnx.data").read_bytes()
    assert all((out / name).is_file() for name in _PROVIDER_FILES)


@pytest.mark.parametrize("other_rebuild", [False, True])
def test_rebuild_rechecks_other_cache_keys_under_publication_lock(
    tmp_path: Path, other_rebuild: bool
) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    out = tmp_path / "out"
    out.mkdir()
    previous = out / "first_quantized.onnx"
    _save_graph(previous)
    shared = out / _PROVIDER_FILES[0]
    locks: list[Path] = []

    def competing_compile(*, output_path: Path, **kwargs: object) -> CompileResult:
        _save_graph(output_path, _PROVIDER_FILES[0])
        return CompileResult(success=True, output_path=output_path)

    from winml.modelkit.utils.manifest import _artifact_lock

    def publication_lock(path: Path, *, publish: bool = False, graph: Path | None = None):
        if not publish:
            return _artifact_lock(path, graph=graph)
        # Complete a different build after preflight but before acquiring the lock.
        locks.append(path)
        if len(locks) == 1:
            with patch("winml.modelkit.build.common.compile_onnx", side_effect=competing_compile):
                build_onnx_model(
                    source,
                    config=_config(),
                    output_dir=out,
                    cache_key="second",
                    skip_optimize=True,
                    rebuild=other_rebuild,
                )
        return _artifact_lock(path, publish=True, graph=graph)

    with (
        patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle),
        patch("winml.modelkit.build.common._artifact_lock", side_effect=publication_lock),
        pytest.raises(ValueError),
    ):
        build_onnx_model(
            source,
            config=_config(),
            output_dir=out,
            cache_key="first",
            skip_optimize=True,
            rebuild=True,
        )

    assert len(locks) >= 2 and len(set(locks)) == 1
    assert previous.is_file()
    assert shared.read_bytes() == (out / "second_model.onnx.data").read_bytes()
    assert not (out / "first_model.onnx").exists()


@pytest.mark.parametrize("conflict", ["directory", "hardlink", "linked_parent"])
def test_staged_rebuild_rejects_unsafe_destinations(tmp_path: Path, conflict: str) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    out = tmp_path / "out"
    out.mkdir()
    source = tmp_path / "input.onnx"
    _save_graph(source)
    previous = out / "optimized.onnx"
    _save_graph(previous)
    target = out / "provider.bin"
    if conflict == "directory":
        target.mkdir()
    elif conflict == "hardlink":
        target.hardlink_to(source)
    else:
        target.symlink_to(tmp_path, target_is_directory=True)
        target = target / "outside.ctx"
    original = source.read_bytes()

    with (
        pytest.raises(ValueError),
        _StagedRebuild(out, {source.resolve()}, {previous}, set()).stage() as stage,
    ):
        artifact = stage / target.relative_to(out)
        artifact.parent.mkdir(exist_ok=True)
        artifact.write_bytes(previous.read_bytes())

    assert previous.is_file()
    assert source.read_bytes() == original
    assert not (tmp_path / "outside.ctx").exists()


def test_staged_rebuild_rolls_back_failed_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    stale = tmp_path / "quantized.onnx"
    final = tmp_path / "model.onnx"
    previous = tmp_path / "runtime.bin"
    for path in (stale, final, previous):
        _save_graph(path)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    replace = Path.replace
    with (
        pytest.raises(OSError, match="publication failed"),
        _StagedRebuild(tmp_path, set(), {stale, final}, set()).stage() as stage,
    ):

        def fail_last(path: Path, target: Path) -> Path:
            if path == stage / final.name and target == final:
                raise OSError("publication failed")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_last)
        _save_graph(stage / final.name)
        (stage / previous.name).write_bytes(stale.read_bytes())
        (stage / "nested").mkdir()
        (stage / "nested" / "new.bin").touch()

    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("backup", [True, False])
@pytest.mark.parametrize("committed", [True, False])
def test_interruption_at_publication_rename(tmp_path: Path, backup: bool, committed: bool) -> None:
    import json

    from winml.modelkit.build.common import _StagedRebuild
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER

    target = tmp_path / "model.onnx"
    marker = tmp_path / _PUBLICATION_MARKER
    staged = tmp_path / "candidate.onnx"
    _save_graph(staged)
    if backup:
        _save_graph(target)
    original = target.read_bytes() if backup else None
    replace = Path.replace

    def interrupt(path: Path, destination: Path) -> Path:
        if path != (target if backup else staged):
            return replace(path, destination)
        transaction = json.loads(marker.read_text(encoding="utf-8"))
        assert transaction["targets"] == [target.name]
        assert transaction["originals"] == ([target.name] if backup else [])
        assert transaction["backup"] == (destination.parent.name if backup else None)
        if committed:
            replace(path, destination)
        elif not backup:
            # A failed rename must not remove a file created by another writer.
            destination.touch()
        raise KeyboardInterrupt

    plan = _StagedRebuild(tmp_path, set(), {target}, set())
    with patch.object(Path, "replace", interrupt), pytest.raises(KeyboardInterrupt):
        plan._publish({target: staged}, {target})
    if backup:
        assert target.read_bytes() == original
    elif committed:
        assert not target.exists()
    else:
        assert target.read_bytes() == b""
    assert not list(tmp_path.glob(".winml-rebuild-backup-*"))
    assert not marker.exists()


def test_incomplete_rollback_keeps_recovery_files_and_restores_other_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from winml.modelkit.build.common import _StagedRebuild
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER, _artifact_lock

    final = tmp_path / "model.onnx"
    previous = tmp_path / "nested" / "runtime.bin"
    previous.parent.mkdir()
    _save_graph(final)
    _save_graph(previous)
    original = previous.read_bytes()
    added = tmp_path / "new.bin"
    publication_error = OSError("publication failed")
    replace, unlink = Path.replace, Path.unlink
    with (
        pytest.raises(OSError, match="rollback incomplete") as error,
        _StagedRebuild(tmp_path, set(), {final}, set()).stage() as stage,
    ):

        def fail_replace(path: Path, target: Path) -> Path:
            if path == stage / final.name:
                raise publication_error
            if target == previous and not path.is_relative_to(stage):
                raise PermissionError("restore failed")
            return replace(path, target)

        def fail_unlink(path: Path, missing_ok: bool = False) -> None:
            if path == added:
                raise PermissionError("unlink failed")
            unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "replace", fail_replace)
        monkeypatch.setattr(Path, "unlink", fail_unlink)
        _save_graph(stage / final.name)
        (stage / added.name).touch()
        (stage / previous.parent.name).mkdir()
        (stage / previous.relative_to(tmp_path)).write_bytes(final.read_bytes())

    assert error.value.__cause__ is publication_error
    assert final.is_file()
    assert str(added) in str(error.value)
    (recovery,) = tmp_path.glob(".winml-rebuild-backup-*")
    saved = recovery / previous.relative_to(tmp_path)
    assert saved.read_bytes() == original
    assert str(saved) in str(error.value)
    assert (tmp_path / _PUBLICATION_MARKER).is_file()
    with (
        pytest.raises(RuntimeError, match="Unfinished model publication"),
        _artifact_lock(tmp_path),
    ):
        pytest.fail("a partial publication must not be readable")


def test_unfinished_publication_marker_is_exclusive(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _StagedRebuild
    from winml.modelkit.utils.manifest import _PUBLICATION_MARKER

    target = tmp_path / "model.onnx"
    _save_graph(target)
    marker = tmp_path / _PUBLICATION_MARKER
    marker.touch()
    plan = _StagedRebuild(tmp_path, set(), {target}, set())
    with pytest.raises(FileExistsError):
        plan._publish({}, {target})
    assert marker.read_bytes() == b""
    assert target.is_file()
    with pytest.raises(ValueError, match="reserved"):
        plan._publish({}, {marker})


def test_publication_rejects_shared_staged_inode(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _StagedRebuild

    source = tmp_path / "shared.onnx"
    target = tmp_path / "model.onnx"
    _save_graph(source)
    with (
        pytest.raises(ValueError, match="linked build artifact"),
        _StagedRebuild(tmp_path, set(), {target}, set()).stage() as stage,
    ):
        (stage / target.name).hardlink_to(source)
    assert source.is_file()
    assert not target.exists()


@pytest.mark.parametrize("publish", [True, False])
def test_backup_cleanup_failure_preserves_publication_outcome(tmp_path, caplog, publish):
    import shutil

    from winml.modelkit.build.common import _StagedRebuild

    final, candidate = tmp_path / "model.onnx", tmp_path / "new.onnx"
    _save_graph(final)
    if publish:
        _save_graph(candidate)
    expected = (candidate if publish else final).read_bytes()
    rmtree = shutil.rmtree

    def fail_cleanup(path, *args, **kwargs):
        if Path(path).name.startswith(".winml-rebuild-backup-"):
            raise PermissionError("backup busy")
        return rmtree(path, *args, **kwargs)

    plan = _StagedRebuild(tmp_path, set(), {final}, set())
    with patch.object(shutil, "rmtree", side_effect=fail_cleanup):
        if publish:
            plan._publish({final: candidate}, {final})
        else:
            with pytest.raises(FileNotFoundError) as error:
                plan._publish({final: candidate}, {final})
            assert Path(error.value.filename) == candidate
    assert final.read_bytes() == expected
    (backup,) = tmp_path.glob(".winml-rebuild-backup-*")
    assert any(r.levelname == "WARNING" and str(backup) in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("custom", [None, False, True])
def test_publication_preserves_graph_and_sidecar_access(
    tmp_path: Path, custom: bool | None
) -> None:
    import os
    import stat

    from winml.modelkit.build.common import _StagedRebuild

    final = tmp_path / "model.onnx"
    _save_graph(final, "model.onnx.data")
    targets = {final, final.with_suffix(".onnx.data")}

    def access(path: Path, *options: str) -> bytes | int:
        if os.name == "nt":
            import subprocess
            from pathlib import Path

            tool = Path(os.environ["SYSTEMROOT"]) / "System32" / "icacls.exe"
            return subprocess.check_output([tool, path, *options])  # noqa: S603
        return stat.S_IMODE(path.stat().st_mode)

    if custom:
        for target in targets:
            if os.name == "nt":
                access(target, "/inheritance:d")
            else:
                target.chmod(0o600)
    before = {t: access(t) for t in targets}
    if custom is None:
        # First publication must match files created directly in the output directory.
        for target in targets:
            target.unlink()
    with _StagedRebuild(tmp_path, set(), targets, set()).stage() as stage:
        _save_graph(stage / final.name, "model.onnx.data")
        if custom is None and os.name == "nt":
            for target in targets:
                access(stage / target.name, "/inheritance:d")
    assert {t: access(t) for t in targets} == before


def test_linux_artifact_access_distinguishes_missing_acl_from_failed_copy(tmp_path: Path) -> None:
    import errno
    from unittest.mock import sentinel

    from winml.modelkit.build import common

    original, staged = tmp_path / "original", tmp_path / "staged"
    original.touch()
    staged.touch()
    key = "system.posix_acl_access"
    unsupported = OSError(errno.ENOTSUP, "no extended attributes")
    missing = OSError(errno.ENODATA, "no access ACL")
    with patch.object(common, "sys", platform="linux"), patch.object(common, "os") as fs:
        fs.getxattr.side_effect = [unsupported, unsupported]
        common._preserve_artifact_access(original, staged)
        fs.removexattr.assert_not_called()

        fs.getxattr.side_effect = [missing, sentinel.inherited]
        common._preserve_artifact_access(original, staged)
        fs.removexattr.assert_called_once_with(staged, key)

        fs.getxattr.side_effect = [sentinel.original]
        fs.setxattr.side_effect = unsupported
        with pytest.raises(OSError) as failure:
            common._preserve_artifact_access(original, staged)
        assert failure.value is unsupported
        fs.setxattr.assert_called_once_with(staged, key, sentinel.original)


def test_input_replacement_during_snapshot_cannot_mix_graph_and_weights(tmp_path: Path) -> None:
    import shutil

    from winml.modelkit.build.common import _StagedRebuild

    source, out = tmp_path / "source.onnx", tmp_path / "out"
    out.mkdir()
    final = out / "model.onnx"
    replacement = tmp_path / "next" / "updated.onnx"
    weights = replacement.with_suffix(".bin")
    _save_graph(source, weights.name)
    _save_graph(replacement, weights.name)
    np.fromfile(weights, dtype=np.float32)[::-1].tofile(weights)
    expected = onnx.load(replacement)
    copyfile = shutil.copyfile

    def replace_after_copy(src, dst):
        result = copyfile(src, dst)
        if src == source and replacement.exists():
            replacement.replace(source)
            weights.replace(source.parent / weights.name)
        return result

    plan = _StagedRebuild(out, set(), {final}, set(), True, source)
    with patch.object(shutil, "copyfile", side_effect=replace_after_copy), plan.stage() as stage:
        onnx.save_model(onnx.load(stage.parent / "input" / source.name), stage / final.name)
    assert onnx.load(final) == expected


@pytest.mark.parametrize("compiles", [(True, True), (True, False, True)])
def test_rebuild_only_refreshes_its_own_auxiliary_files(
    tmp_path: Path, compiles: tuple[bool, ...]
) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    output = tmp_path / "out"
    auxiliary = output / _PROVIDER_FILES[-1]
    with patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle):
        for index, compiling in enumerate(compiles):
            config = _config()
            if not compiling:
                config.compile = None
            model = onnx.load(source)
            model.doc_string = str(index)
            onnx.save_model(model, source)
            build_onnx_model(
                source,
                config=config,
                output_dir=output,
                cache_key="first",
                skip_optimize=True,
                rebuild=True,
            )
            if compiling:
                expected = (output / "first_optimized.onnx").read_bytes()
            for name in _PROVIDER_FILES:
                assert (output / name).read_bytes() == expected
        untouched = auxiliary.read_bytes()[::-1]
        auxiliary.write_bytes(untouched)
        with pytest.raises(ValueError, match="unrelated file"):
            build_onnx_model(
                source,
                config=_config(),
                output_dir=output,
                cache_key="first",
                skip_optimize=True,
                rebuild=True,
            )
        assert auxiliary.read_bytes() == untouched


def test_rebuild_preserves_auxiliary_files_shared_across_cache_keys(tmp_path: Path) -> None:
    source = tmp_path / "input.onnx"
    _save_graph(source)
    output = tmp_path / "out"

    def rebuild(key: str) -> None:
        build_onnx_model(
            source,
            config=_config(),
            output_dir=output,
            cache_key=key,
            skip_optimize=True,
            rebuild=True,
        )

    with patch("winml.modelkit.build.common.compile_onnx", side_effect=_compile_bundle):
        rebuild("first")
        rebuild("second")
        rebuild("first")  # Reusing identical bytes remains safe.
        original = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
        model = onnx.load(source)
        model.doc_string = source.name
        onnx.save_model(model, source)
        with pytest.raises(ValueError, match="shared"):
            rebuild("first")
        assert {p: p.read_bytes() for p in output.rglob("*") if p.is_file()} == original

        # A leftover manifest alone cannot reserve a provider filename forever.
        (output / "second_model.onnx").unlink()
        rebuild("first")
        assert (output / _PROVIDER_FILES[-1]).read_bytes() == (
            output / "first_optimized.onnx"
        ).read_bytes()


def test_optional_copy_cannot_replace_concurrent_cache_entry(tmp_path: Path) -> None:
    from winml.modelkit.build.common import _build_workspace

    source = tmp_path / "variant_model.onnx"
    _save_graph(source)
    output = tmp_path / "out"
    output.mkdir()
    other = output / source.name
    with (
        pytest.raises(ValueError, match=r"unrelated graph|input copy"),
        _build_workspace(
            output, prefix="", stage_prefix="", config=_config(), rebuild=False, source=source
        ) as stage,
    ):
        _save_graph(stage / "model.onnx")
        _save_graph(other, "variant.weights")
        previous = other.read_bytes()
    assert other.read_bytes() == previous
    assert not (output / "model.onnx").exists()


def test_cleanup_failure_keeps_publication_result(tmp_path: Path, caplog) -> None:
    from filelock import Timeout

    from winml.modelkit.build.common import _StagedRebuild
    from winml.modelkit.utils.manifest import _artifact_lock_path

    def fail_cleanup(path: str) -> None:
        with (
            pytest.raises(Timeout),
            ReadWriteLock(_artifact_lock_path(), is_singleton=False).acquire_write(timeout=0),
        ):
            pytest.fail("a publisher acquired the lock during workspace cleanup")
        raise PermissionError(path)

    final = tmp_path / "model.onnx"
    plan = _StagedRebuild(tmp_path, set(), {final}, set(), coordinate=True)
    with (
        patch("winml.modelkit.build.common.shutil.rmtree", side_effect=fail_cleanup),
        plan.stage() as stage,
    ):
        _save_graph(stage / final.name)
        expected = (stage / final.name).read_bytes()
    assert final.read_bytes() == expected
    assert str(stage.parent) in caplog.text


def test_publication_lock_is_independent_of_the_worker_temp_dir(
    tmp_path: Path, monkeypatch
) -> None:
    import tempfile

    from winml.modelkit.utils.manifest import _artifact_lock, _artifact_lock_path

    monkeypatch.delenv("WINML_ARTIFACT_LOCK_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    original = _artifact_lock_path()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    with _artifact_lock(tmp_path):
        assert _artifact_lock_path() == original
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("alias", [False, True])
def test_model_reader_waits_for_complete_publication(tmp_path: Path, alias: bool) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from winml.modelkit.onnx import load_onnx
    from winml.modelkit.utils.manifest import _artifact_lock

    final = tmp_path / "model.onnx"
    source = final
    if alias:
        source = tmp_path / "subdir" / "alias.onnx"
        source.parent.mkdir()
        source.symlink_to(final)
    ready = Event()

    def read():
        ready.set()
        return load_onnx(source, validate=False)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with _artifact_lock(tmp_path, publish=True):
            future = pool.submit(read)
            assert ready.wait(timeout=5)
            assert not future.done()
            _save_graph(final, None if alias else "weights.bin")
            expected = load_onnx(final, validate=False)
        assert future.result(timeout=10) == expected


def test_publication_excludes_nested_writers_but_permits_concurrent_readers(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from winml.modelkit.utils.manifest import _artifact_lock

    ready = Event()

    def acquire(publish: bool) -> None:
        ready.set()
        with _artifact_lock(tmp_path / "nested", publish=publish):
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        with _artifact_lock(tmp_path):
            pool.submit(acquire, False).result(timeout=5)
        ready.clear()
        with _artifact_lock(tmp_path, publish=True):
            future = pool.submit(acquire, True)
            assert ready.wait(timeout=5)
            assert not future.done()
        future.result(timeout=10)
