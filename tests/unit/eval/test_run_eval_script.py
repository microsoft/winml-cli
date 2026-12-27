# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Unit tests for ``scripts/e2e_eval/run_eval.py``.

The script is not packaged, so we load it via ``importlib`` (same pattern
as ``TestBuildEvalResultEpField`` in ``test_eval.py``) and exercise the
small helpers that gate the ``--no-quant`` / ``--precision`` injection
for EPs run on the unquantized variant (currently VitisAI).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def test_progress_prefix_includes_local_timestamp(run_eval):
    now = datetime(2026, 9, 13, 2, 25, 10)

    assert run_eval._progress_prefix(27, 50, now) == "[2026-09-13 02:25:10] [27/50]"


def _load_run_eval():
    """Load scripts/e2e_eval/run_eval.py as a module."""
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "scripts" / "e2e_eval" / "run_eval.py"

    # run_eval.py does ``sys.path.insert(0, str(Path(__file__).parent))``
    # at import time so its sibling ``utils`` package resolves; mirror that
    # here in case the module is loaded before the script runs.
    scripts_dir = str(script_path.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    # Purge any partially-loaded ``utils`` module cached by a sibling test.
    # In full-suite runs, another test may have loaded a *different* top-level
    # ``utils`` and cached it in sys.modules, shadowing the ``scripts/e2e_eval/utils``
    # package we want here. Clearing forces a fresh package resolution.
    for name in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
        del sys.modules[name]

    spec = importlib.util.spec_from_file_location("_e2e_run_eval", script_path)
    mod = importlib.util.module_from_spec(spec)
    # Register before exec_module so module-level @dataclass definitions can
    # resolve their own __module__ in sys.modules (dataclasses looks it up to
    # detect KW_ONLY/ClassVar); without this, exec raises AttributeError.
    sys.modules["_e2e_run_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run_eval(tmp_path_factory):
    module = _load_run_eval()
    module._SUBPROCESS_LOG_ROOT = tmp_path_factory.mktemp("e2e-eval-logs")
    return module


@pytest.fixture(autouse=True)
def _deterministic_ep_deduction(run_eval):
    """Pin the device->EP deduction so these tests do not depend on the host.

    ``_should_skip_winml_quant`` deduces the EP from the device when ``--ep`` is
    omitted, so without this the expectations below would flip on an AMD box
    (where ``npu`` resolves to VitisAI). Default to QNN — not an internal-quant
    EP — which keeps the historical NPU behavior; tests that exercise the
    deduction patch it themselves.
    """
    run_eval._deduce_ep_for_device.cache_clear()

    def resolve_target(ep, device):
        from winml.modelkit.session import default_device_for_ep, expand_ep_name

        resolved_device = device if device and device != "auto" else None
        if resolved_device is None and ep and ep != "auto":
            resolved_device = default_device_for_ep(expand_ep_name(ep))
        resolved_device = resolved_device or "cpu"
        resolved_ep = ep if ep and ep != "auto" else run_eval._effective_ep(None, resolved_device)
        return resolved_ep or "CPUExecutionProvider", resolved_device

    with (
        patch(
            "winml.modelkit.session.default_ep_for_device",
            return_value="QNNExecutionProvider",
        ),
        patch.object(run_eval, "_resolve_eval_target", side_effect=resolve_target),
    ):
        yield
    run_eval._deduce_ep_for_device.cache_clear()


class TestResolveCleanCacheTargets:
    @pytest.mark.parametrize(
        ("raw_targets", "expected"),
        [
            (None, set()),
            (False, set()),
            (True, {"winml", "huggingface", "others"}),
            ([], {"winml", "huggingface", "others"}),
            (["HuGgingFace"], {"huggingface"}),
        ],
    )
    def test_preserves_cli_and_legacy_boolean_semantics(self, run_eval, raw_targets, expected):
        assert run_eval._resolve_clean_cache_targets(raw_targets) == expected


class TestEvalTargetAvailability:
    @pytest.mark.parametrize(
        ("ep", "device"),
        [
            ("cpu", "cpu"),
            ("openvino", "gpu"),
            ("QNNExecutionProvider", "npu"),
            ("nv_tensorrt_rtx", "gpu"),
            ("migraphx", "gpu"),
        ],
    )
    def test_available_target_uses_runtime_binding(self, run_eval, ep, device):
        from winml.modelkit.session import EPDeviceTarget, WinMLEPRegistry, expand_ep_name

        with patch.object(WinMLEPRegistry, "instance") as registry:
            registry.return_value.available_eps.return_value = {expand_ep_name(ep)}
            assert run_eval._is_eval_target_available(ep, device)

        registry.return_value.auto_device.assert_called_once_with(
            EPDeviceTarget(ep=ep, device=device)
        )

    def test_undiscovered_ep_skips_without_acquiring_packages(self, run_eval, capsys):
        from winml.modelkit.session import WinMLEPRegistry, expand_ep_name

        with patch.object(WinMLEPRegistry, "instance") as registry:
            registry.return_value.available_eps.return_value = {expand_ep_name("cpu")}
            assert not run_eval._is_eval_target_available("openvino", "npu")

        registry.return_value.auto_device.assert_not_called()
        output = capsys.readouterr().out
        assert "[SKIP]" in output
        assert "No locally installed EP" in output

    @pytest.mark.parametrize(
        "error_name", ["DeviceNotFound", "WinMLEPNotDiscovered", "WinMLEPRegistrationFailed"]
    )
    def test_unavailable_target_reports_skip(self, run_eval, capsys, error_name):
        from winml.modelkit import session

        error = getattr(session, error_name)("target unavailable")
        with patch.object(session.WinMLEPRegistry, "instance") as registry:
            registry.return_value.available_eps.return_value = {session.expand_ep_name("openvino")}
            registry.return_value.auto_device.side_effect = error
            assert not run_eval._is_eval_target_available("openvino", "npu")

        output = capsys.readouterr().out
        assert "[SKIP]" in output
        assert "openvino/npu" in output
        assert "target unavailable" in output

    def test_unexpected_probe_error_is_not_silently_skipped(self, run_eval):
        from winml.modelkit.session import WinMLEPRegistry

        with (
            patch.object(WinMLEPRegistry, "instance", side_effect=RuntimeError("probe failed")),
            pytest.raises(RuntimeError, match="probe failed"),
        ):
            run_eval._is_eval_target_available("openvino", "gpu")

    @pytest.mark.parametrize(("ep", "device"), [("unknown_ep", "gpu"), ("openvino", "tpu")])
    def test_invalid_target_is_not_silently_skipped(self, run_eval, ep, device):
        from winml.modelkit.session import WinMLEPRegistry

        with (
            patch.object(WinMLEPRegistry, "instance") as registry,
            pytest.raises(ValueError),
        ):
            run_eval._is_eval_target_available(ep, device)

        registry.assert_not_called()

    @pytest.mark.parametrize(
        ("ep", "device"),
        [(None, "gpu"), ("auto", "npu"), ("qnn", "auto"), ("qnn", None)],
    )
    def test_automatic_axes_keep_existing_policy(self, run_eval, ep, device):
        from winml.modelkit.session import WinMLEPRegistry

        with patch.object(WinMLEPRegistry, "instance") as registry:
            assert run_eval._is_eval_target_available(ep, device)

        registry.assert_not_called()

    @pytest.mark.parametrize("release", [False, True])
    def test_main_skips_before_loading_models_or_creating_output(self, run_eval, tmp_path, release):
        output_dir = tmp_path / "results"
        argv = [
            "run_eval.py",
            "--ep",
            "openvino",
            "--device",
            "npu",
            "--output-dir",
            str(output_dir),
        ]
        if release:
            argv.append("--release")
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "_is_eval_target_available", return_value=False) as available,
            patch.object(run_eval, "load_registry") as load_registry,
            patch.object(run_eval, "load_release_registry") as load_release_registry,
            patch.object(run_eval, "save_environment_info") as save_environment,
        ):
            assert run_eval.main() is None

        available.assert_called_once_with("openvino", "npu")
        load_registry.assert_not_called()
        load_release_registry.assert_not_called()
        save_environment.assert_not_called()
        assert not output_dir.exists()

    def test_available_target_continues_to_model_selection(self, run_eval):
        with (
            patch.object(sys, "argv", ["run_eval.py", "--ep", "cpu", "--device", "cpu"]),
            patch.object(run_eval, "_is_eval_target_available", return_value=True) as available,
            patch.object(run_eval, "load_registry", return_value=[]) as load_registry,
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()

        available.assert_called_once_with("cpu", "cpu")
        load_registry.assert_called_once()
        assert exc_info.value.code == 1

    @pytest.mark.parametrize("mode", ["--list", "--list-json", "--build-only", "--update-baseline"])
    def test_auxiliary_modes_do_not_probe_hardware(self, run_eval, tmp_path, mode):
        argv = ["run_eval.py", "--ep", "openvino", "--device", "npu", mode]
        if mode == "--list-json":
            argv.append(str(tmp_path / "list.json"))
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "_is_eval_target_available", return_value=False) as available,
            patch.object(run_eval, "load_registry", return_value=[]) as load_registry,
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()

        available.assert_not_called()
        load_registry.assert_called_once()
        assert exc_info.value.code == 1


class TestFailureClassifier:
    @pytest.fixture(scope="class")
    def classifier(self, run_eval):
        return sys.modules["utils.classifier"]

    @pytest.mark.parametrize(
        "output",
        [
            (
                "Error while downloading from "
                "https://huggingface.co/org/model/resolve/main/model.safetensors: timed out\n"
                "httpx.ReadTimeout"
            ),
            (
                "Error while downloading from "
                "https://cdn-lfs.huggingface.co/file: connection failed\n"
                "httpx.ConnectError"
            ),
            "httpx.RemoteProtocolError while downloading https://cas-bridge.xethub.hf.co/file",
        ],
    )
    def test_hf_streaming_failures_are_retryable(self, classifier, output):
        assert (
            classifier.classify_failure(output, exit_code=1) is classifier.FailureType.HF_FETCH_FAIL
        )

    @pytest.mark.parametrize(
        "output",
        [
            "Error while downloading from https://example.com/file: timed out\nhttpx.ReadTimeout",
            "httpx.ConnectError while requesting https://example.com/file",
        ],
    )
    def test_unrelated_http_failures_are_not_hf_fetch_failures(self, classifier, output):
        assert classifier.classify_failure(output, exit_code=1) is classifier.FailureType.UNKNOWN

    @pytest.mark.parametrize(
        "output",
        [
            "[WinError 10060] connection attempt failed",
            "We couldn't connect to 'https://huggingface.co' for metadata",
            "Thrown while requesting HEAD https://huggingface.co/org/model/file",
        ],
    )
    def test_explicit_hf_fetch_retry_markers(self, classifier, output):
        assert classifier.matches_hf_fetch_retry(output) is True

    @pytest.mark.parametrize(
        "output",
        [
            "huggingface_hub.utils._http",
            "couldn't find them in the cached files",
            "[WinError 10061] connection refused",
        ],
    )
    def test_other_hf_failure_patterns_are_not_explicit_retry_markers(self, classifier, output):
        assert classifier.matches_hf_fetch_retry(output) is False


class TestShouldSkipWinmlQuant:
    """Membership test for ``_should_skip_winml_quant``.

    Aliases (case-insensitive) and the canonical ``*ExecutionProvider`` form
    should both resolve via ``normalize_ep_name``.
    """

    @pytest.mark.parametrize(
        "ep",
        ["vitisai", "VitisAI", "VITISAI", "VitisAIExecutionProvider"],
    )
    def test_vitisai_skips_quant(self, run_eval, ep):
        assert run_eval._should_skip_winml_quant(ep) is True

    @pytest.mark.parametrize(
        "ep",
        [None, "", "cpu", "dml", "qnn", "QNNExecutionProvider", "DmlExecutionProvider"],
    )
    def test_other_eps_do_not_skip(self, run_eval, ep):
        assert run_eval._should_skip_winml_quant(ep) is False


class TestKillProcessTree:
    def test_windows_failed_job_termination_uses_fallback(self, run_eval):
        import ctypes

        child = MagicMock(pid=123)
        child.poll.return_value = None
        kernel = MagicMock()
        kernel.TerminateJobObject.return_value = 0
        with (
            patch.object(run_eval.platform, "system", return_value="Windows"),
            patch.object(run_eval.subprocess, "CREATE_NO_WINDOW", 0, create=True),
            patch.object(run_eval.subprocess, "Popen", return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=OSError),
            patch.object(run_eval, "_ChildExit") as completion,
            patch.object(run_eval._ProcessTreeGuard, "_create_windows_job", return_value=456),
            patch.object(ctypes, "WinDLL", return_value=kernel, create=True),
            patch.object(ctypes, "get_last_error", return_value=5, create=True),
            patch.object(ctypes, "WinError", return_value=OSError(), create=True),
            patch.object(run_eval, "_kill_process_tree") as fallback,
        ):
            completion.return_value.wait.return_value = (run_eval.time.perf_counter() + 10, False)
            result = run_eval._run_subprocess(["controlled-child"], timeout=1)
        assert result["timeout"] is True
        kernel.TerminateJobObject.assert_called_once()
        kernel.CloseHandle.assert_called_once()
        child.kill.assert_called_once()
        fallback.assert_called_once_with(child.pid)

    def test_posix_timeout_stops_detached_workers_before_the_group(self, run_eval):
        import psutil

        proc = MagicMock(pid=123, returncode=None)
        parent = MagicMock()
        detached = MagicMock(pid=456)
        vanished = MagicMock(pid=789)
        vanished.kill.side_effect = psutil.NoSuchProcess(pid=vanished.pid)
        parent.children.return_value = [detached, vanished]
        events = []
        detached.kill.side_effect = lambda: events.append("worker")
        guard = MagicMock()
        guard.terminate.side_effect = lambda: events.append("group")
        with (
            patch.object(run_eval.platform, "system", return_value="Linux"),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=OSError),
            patch.object(run_eval.subprocess, "Popen", return_value=proc),
            patch.object(run_eval, "_ProcessTreeGuard", return_value=guard),
            patch.object(run_eval, "_ChildExit") as completion,
            patch.object(psutil, "Process", return_value=parent),
            patch.object(psutil, "wait_procs") as wait_procs,
        ):
            completion.return_value.wait.return_value = (run_eval.time.perf_counter() + 10, False)
            result = run_eval._run_subprocess(["controlled-child"], timeout=1)

        assert result["timeout"] is True
        parent.children.assert_called_once_with(recursive=True)
        assert events == ["worker", "group"]
        parent.kill.assert_not_called()
        wait_procs.assert_not_called()

    def test_access_denied_child_does_not_escape(self, run_eval):
        import psutil

        child = MagicMock()
        child.kill.side_effect = psutil.AccessDenied(pid=456)
        parent = MagicMock()
        parent.children.return_value = [child]

        with (
            patch.object(psutil, "Process", return_value=parent),
            patch.object(psutil, "wait_procs") as wait_procs,
        ):
            run_eval._kill_process_tree(123)

        parent.kill.assert_called_once_with()
        wait_procs.assert_called_once_with([child, parent], timeout=5)

    def test_children_race_falls_back_to_platform_kill(self, run_eval):
        import psutil

        parent = MagicMock()
        parent.children.side_effect = psutil.NoSuchProcess(pid=123)

        with (
            patch.object(psutil, "Process", return_value=parent),
            patch.object(run_eval.platform, "system", return_value="Windows"),
            patch.object(run_eval.subprocess, "run") as subprocess_run,
        ):
            run_eval._kill_process_tree(123)

        subprocess_run.assert_called_once_with(
            ["taskkill", "/F", "/T", "/PID", "123"],
            stdout=run_eval.subprocess.DEVNULL,
            stderr=run_eval.subprocess.DEVNULL,
            timeout=5,
        )

    def test_platform_kill_timeout_does_not_block_cleanup(self, run_eval):
        import psutil

        parent = MagicMock()
        parent.children.side_effect = psutil.NoSuchProcess(pid=123)

        with (
            patch.object(psutil, "Process", return_value=parent),
            patch.object(run_eval.platform, "system", return_value="Windows"),
            patch.object(
                run_eval.subprocess,
                "run",
                side_effect=run_eval.subprocess.TimeoutExpired("taskkill", 5),
            ),
        ):
            run_eval._kill_process_tree(123)


class TestRunSubprocessTimeouts:
    @staticmethod
    @contextlib.contextmanager
    def _controlled_child(run_eval, **kwargs):
        """Use the test clock for completion and never assign mock PIDs to OS jobs."""

        def observe(child):
            def wait(timeout):
                try:
                    child.wait(timeout=timeout)
                except run_eval.subprocess.TimeoutExpired:
                    return run_eval.time.perf_counter(), False
                return run_eval.time.perf_counter(), True

            return SimpleNamespace(wait=wait)

        with (
            patch.object(run_eval.subprocess, "Popen", **kwargs),
            patch.object(run_eval, "_ProcessTreeGuard") as guard,
            patch.object(run_eval, "_kill_posix_descendants"),
            patch.object(run_eval, "_ChildExit", side_effect=observe),
            patch.object(run_eval, "_kill_process_tree") as fallback,
        ):
            yield guard.return_value
            guard.return_value.close.assert_called_once()
            fallback.assert_not_called()

    _HF_CACHE_ENV_VARS = (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "HF_XET_CACHE",
        "XDG_CACHE_HOME",
    )

    @classmethod
    def _cache_env(cls, run_eval, **overrides):
        env = {
            name: value
            for name, value in run_eval.os.environ.items()
            if name not in cls._HF_CACHE_ENV_VARS
        }
        env.update({name: str(value) for name, value in overrides.items()})
        return patch.dict(run_eval.os.environ, env, clear=True)

    @staticmethod
    def _monitor_script(setup: str) -> str:
        return "\n".join(
            [
                "import sys, time",
                "from pathlib import Path",
                "sys.path.insert(0, sys.argv[1])",
                "import run_eval",
                setup,
                "pid = int(sys.stdin.buffer.readline())",
                "run_eval._monitor_hf_downloads(pid, Path(sys.argv[2]), float(sys.argv[3]))",
            ]
        )

    @staticmethod
    def _download_script(
        incomplete: Path,
        delays: list[float],
        *,
        before_download: float = 0.0,
        after_download: float = 0.0,
    ) -> str:
        return "\n".join(
            [
                "import time",
                "from pathlib import Path",
                f"path = Path({str(incomplete)!r})",
                f"time.sleep({before_download})",
                "path.parent.mkdir(parents=True, exist_ok=True)",
                "with path.open('wb') as stream:",
                *[
                    line
                    for delay in delays
                    for line in (
                        "    stream.write(b'x')",
                        "    stream.flush()",
                        f"    time.sleep({delay})",
                    )
                ],
                "path.unlink()",
                f"time.sleep({after_download})",
            ]
        )

    def _run_download_timeline(
        self, run_eval, tmp_path, *, cache_variable, after_download=0.55, scan_delay=0.0
    ):
        """Exercise real cache detection/accounting without subsecond OS scheduling races.

        The old test allowed only 150 ms for Python startup before a 500-ms
        deadline, and depended on Windows open_files observing a brief handle.
        This clock controls process wait, handle discovery and monitor publication; cache-root
        resolution, snapshots, ownership matching and budget accounting are real.
        """
        cache_home = tmp_path / "huggingface" if cache_variable == "XDG_CACHE_HOME" else tmp_path
        incomplete = cache_home / "hub" / "models--acme--model" / "blobs" / "model.incomplete"
        now = 0.0
        download_start, download_end = 0.35, 1.35
        finish = download_end + after_download
        observed = []
        proc = MagicMock(pid=123, returncode=0)
        proc.poll.side_effect = lambda: 0 if now >= finish else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def open_paths(pid):
            nonlocal now, scan_delay
            assert pid == proc.pid
            # A slow follow-up observation must not consume a suspended budget.
            if observed and scan_delay:
                now += scan_delay
                scan_delay = 0.0
            if download_start <= now < download_end:
                incomplete.parent.mkdir(parents=True, exist_ok=True)
                with incomplete.open("ab") as stream:
                    stream.write(b"x")
                observed.append(incomplete)
                return {run_eval._normalized_path(incomplete)}
            incomplete.unlink(missing_ok=True)
            return set()

        def start_monitor(env, progress_path):
            tracker = run_eval._HfDownloadTracker(env, now)
            monitor.stdin.write.side_effect = lambda data: tracker.bind(int(data))

            def wait(timeout):
                nonlocal now
                now = min(now + timeout, max(now, finish))
                if now >= finish:
                    return 0
                active = tracker.poll(now)
                snapshot = {
                    "observed_at": now,
                    "active": active,
                    "last_progress": tracker.last_progress,
                }
                progress_path.write_text(json.dumps(snapshot), encoding="utf-8")
                raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)

            proc.wait.side_effect = wait
            return monitor

        with (
            self._cache_env(run_eval, **{cache_variable: tmp_path}),
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now)),
            self._controlled_child(run_eval, return_value=proc) as tree,
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
            patch.object(run_eval, "_process_tree_open_paths", side_effect=open_paths),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 2.0),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=0.5)

        assert observed, "The actual cache snapshot must detect the owned download"
        if result["timeout"]:
            tree.terminate.assert_called_once()
            proc.kill.assert_called_once()
        else:
            tree.terminate.assert_not_called()
            proc.kill.assert_not_called()
        return result

    @pytest.mark.parametrize("cache_variable", ["HF_HOME", "XDG_CACHE_HOME"])
    def test_execution_timeout_restarts_after_hf_download(self, run_eval, tmp_path, cache_variable):
        result = self._run_download_timeline(run_eval, tmp_path, cache_variable=cache_variable)
        assert result["exit_code"] == 0, result
        assert result["elapsed"] == 1.9
        assert result["timeout"] is False
        assert result["hf_download_stalled"] is False

    def test_download_heartbeats_preserve_remaining_execution_budget(self, run_eval, tmp_path):
        with (
            patch.object(run_eval, "_SUBPROCESS_POLL_INTERVAL", 0.2),
            patch.object(run_eval, "_SUBPROCESS_HEARTBEAT_INTERVAL", 0.1),
        ):
            result = self._run_download_timeline(
                run_eval, tmp_path, cache_variable="HF_HOME", after_download=0.25
            )

        assert result["exit_code"] == 0
        log = Path(result["log_dir"]) / "events.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        budgets = [
            event["execution_remaining"]
            for event in events
            if event.get("monitor_state") == "downloading"
        ]
        assert len(budgets) >= 2
        first = next(event for event in events if event["event"] == "download_active")
        assert budgets[0] == pytest.approx(events[0]["timeout_seconds"] - first["elapsed"])
        assert all(value == budgets[0] for value in budgets)

    def test_execution_timeout_restarts_after_hf_download_with_slow_handle_scan(
        self, run_eval, tmp_path
    ):
        result = self._run_download_timeline(
            run_eval, tmp_path, cache_variable="HF_HOME", scan_delay=0.7
        )
        assert result["exit_code"] == 0, result
        assert result["timeout"] is False
        assert result["hf_download_stalled"] is False

    @pytest.mark.parametrize("cache_variable", ["HF_HOME", "XDG_CACHE_HOME"])
    def test_execution_still_times_out_after_completed_download(
        self, run_eval, tmp_path, cache_variable
    ):
        result = self._run_download_timeline(
            run_eval, tmp_path, cache_variable=cache_variable, after_download=2.0
        )
        assert result["exit_code"] == -1, result
        assert result["timeout"] is True
        assert result["hf_download_stalled"] is False

    def test_stalled_hf_download_uses_independent_timeout(self, run_eval, tmp_path):
        incomplete = tmp_path / "hub" / "models--acme--model" / "blobs" / "model.incomplete"
        script = self._download_script(incomplete, [5.0])
        # Handle enumeration alone can exceed the assertion budget on Windows.
        # Supply only the child's known open path. The XDG case below exercises
        # real handle discovery without a subsecond scan requirement.
        owned = {run_eval._normalized_path(incomplete)}
        monitor_script = self._monitor_script(
            f"run_eval._process_tree_open_paths = lambda pid: {owned!r}"
        )

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_CODE", monitor_script),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 0.5),
        ):
            result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=5)

        assert result["exit_code"] == -1
        assert result["elapsed"] < 3
        assert result["timeout"] is False
        assert result["hf_download_stalled"] is True
        assert "Hugging Face download stalled" in result["stderr"]
        classifier = sys.modules["utils.classifier"]
        assert classifier.classify_failure(result["stderr"], result["exit_code"]) is (
            classifier.FailureType.HF_FETCH_FAIL
        )
        assert classifier.matches_hf_fetch_retry(result["stderr"]) is True

    def test_execution_timeout_before_first_download_observation(self, run_eval, tmp_path):
        # The child would exit after its budget but before a slow first monitor scan.
        now = 0.0
        deadline = 0.5
        child = MagicMock(pid=123, returncode=0)
        child.poll.side_effect = lambda: 0 if child.kill.called or now >= 2 * deadline else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def wait(timeout):
            nonlocal now
            if child.kill.called:
                return -1
            now += timeout
            if now >= 2 * deadline:
                return 0
            raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)

        child.wait.side_effect = wait
        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(
                run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=MagicMock())
            ),
            self._controlled_child(run_eval, return_value=child) as tree,
            patch.object(run_eval, "_start_hf_download_monitor", return_value=monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=deadline)

        assert result["timeout"] is True
        assert result["exit_code"] == -1
        assert result["hf_download_stalled"] is False
        tree.terminate.assert_called_once()

    @pytest.mark.parametrize(
        "startup,finish,observations,expect_timeout",
        [
            (0.4, 0.45, (), False),  # Finishes inside the remaining budget.
            (0.4, 0.6, (), True),  # A successful wait can wake up late.
            (0.6, 0.6, (), True),  # Child startup alone consumed the budget.
            (0.4, 0.6, (0.55,), True),  # First active observation was too late.
            (0.4, 0.6, (0.45,), False),  # Timely activity read after a late successful wait.
            (0.4, 0.9, (0.45, 0.70), False),  # Two updates before the runner wakes up.
        ],
    )
    def test_child_startup_and_wait_share_the_execution_deadline(
        self, run_eval, tmp_path, startup, finish, observations, expect_timeout
    ):
        now = 0.0
        budget = 0.5
        child = MagicMock(pid=123, returncode=0)
        child.poll.side_effect = lambda: 0 if now >= finish or child.kill.called else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def spawn(*args, **kwargs):
            nonlocal now
            now = startup
            return child

        def start_monitor(env, progress_path):
            def wait(timeout):
                nonlocal now
                if observations and now < observations[0]:
                    for observed_at in observations:
                        snapshot = {
                            "observed_at": observed_at,
                            "active_since": observations[0],
                            "active": True,
                            "last_progress": observed_at,
                        }
                        progress_path.write_text(json.dumps(snapshot), encoding="utf-8")
                    now = observations[-1]
                    if now > budget:
                        raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)
                now = finish
                return 0

            child.wait.side_effect = wait
            return monitor

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(
                run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=MagicMock())
            ),
            self._controlled_child(run_eval, side_effect=spawn),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=budget)

        assert result["timeout"] is expect_timeout
        assert result["exit_code"] == (-1 if expect_timeout else 0)
        assert result["hf_download_stalled"] is False
        assert child.wait.call_args_list[0].kwargs["timeout"] <= max(0, budget - startup)

    def test_slow_monitor_launch_cannot_hide_an_on_time_child_exit(self, run_eval):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.return_value = 0
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def start_monitor(*args):
            nonlocal now
            now += 0.6
            return monitor

        def spawn(*args, **kwargs):
            finish = now + 0.2

            def wait(timeout):
                nonlocal now
                now = max(now, finish)
                return 0

            child.wait.side_effect = wait
            return child

        with (
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now)),
            self._controlled_child(run_eval, side_effect=spawn),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=0.5)

        assert result["exit_code"] == 0
        assert result["timeout"] is False

    def test_child_spawn_failure_reaps_waiting_monitor(self, run_eval):
        monitor = MagicMock(pid=456)
        monitor.stdin.closed = False
        with (
            patch.object(run_eval, "_start_hf_download_monitor", return_value=monitor),
            patch.object(run_eval.subprocess, "Popen", side_effect=OSError("spawn error")),
            pytest.raises(OSError, match="spawn error"),
        ):
            run_eval._run_subprocess(["controlled-child"], timeout=1)
        monitor.stdin.close.assert_called_once()
        monitor.kill.assert_called_once()
        monitor.wait.assert_called_once()

    def test_failed_guard_setup_reaps_spawned_child_and_monitor(self, run_eval):
        child = MagicMock(pid=123)
        child.poll.return_value = None
        monitor = MagicMock(pid=456)
        with (
            patch.object(run_eval, "_start_hf_download_monitor", return_value=monitor),
            patch.object(run_eval.subprocess, "Popen", return_value=child),
            patch.object(run_eval, "_ProcessTreeGuard", side_effect=OSError("job failure")),
            patch.object(run_eval, "_kill_process_tree") as fallback,
            pytest.raises(OSError, match="job failure"),
        ):
            run_eval._run_subprocess(["controlled-child"], timeout=1)
        fallback.assert_called_once_with(child.pid)
        child.kill.assert_called_once()
        child.wait.assert_called_once()
        monitor.kill.assert_called_once()
        monitor.wait.assert_called_once()

    def test_broken_pid_handoff_keeps_child_supervised(self, run_eval):
        monitor = MagicMock(pid=456)
        monitor.stdin.write.side_effect = BrokenPipeError
        monitor.stdin.closed = False
        child = MagicMock(pid=123, returncode=17)
        child.poll.return_value = child.returncode
        with (
            patch.object(run_eval, "_start_hf_download_monitor", return_value=monitor),
            self._controlled_child(run_eval, return_value=child),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=5)
        assert result["exit_code"] == child.returncode
        monitor.stdin.close.assert_called_once()
        monitor.wait.assert_called_once()

    @pytest.mark.parametrize(
        "intervals,finish,expired",
        [
            ([(0.45, 0.70)], 0.80, False),
            ([(0.45, 0.70)], 1.30, True),
            ([(0.55, 0.70)], 0.80, True),
            ([(0.45, 0.70), (1.10, 1.40)], 1.60, False),
            ([(0.45, 0.70), (1.25, 1.40)], 1.60, True),
        ],
    )
    def test_downloads_completed_before_first_read(self, run_eval, intervals, finish, expired):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.return_value = 0
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def start_monitor(env, progress_path):
            def wait(timeout):
                nonlocal now
                now = finish
                snapshot = {
                    "observed_at": intervals[-1][1],
                    "active": False,
                    "last_progress": intervals[-1][0],
                    "completed": intervals,
                }
                progress_path.write_text(json.dumps(snapshot), encoding="utf-8")
                return 0

            child.wait.side_effect = wait
            return monitor

        with (
            patch.object(
                run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=MagicMock())
            ),
            self._controlled_child(run_eval, return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=0.5)
        assert result["timeout"] is expired

    @pytest.mark.parametrize(
        "publish_at,watchdog,previous,marker",
        [
            (0.56, 0.4, "idle", None),
            (0.68, 5.0, "idle", 0.49),
            (0.68, 5.0, None, 0.49),
            (None, 0.4, "idle", None),
            (None, 5.0, "idle", None),
            (None, 5.0, None, None),
            (None, 5.0, "idle", 0.20),  # Marker survived a previous publication.
            (None, 5.0, "idle", 0.51),  # Scan completed after the execution deadline.
            (None, 5.0, "late", None),  # A late snapshot precedes another blocked scan.
        ],
    )
    def test_deadline_waits_for_in_flight_observation(
        self, run_eval, publish_at, watchdog, previous, marker
    ):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.side_effect = lambda: 0 if child.kill.called or now >= 0.8 else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None
        clock = SimpleNamespace(perf_counter=lambda: now)

        def start_monitor(env, progress_path):
            scanning = progress_path.with_suffix(".scanning")
            scanning.touch()

            def write(observed, active):
                snapshot = {"observed_at": observed, "active": active, "last_progress": observed}
                progress_path.write_text(json.dumps(snapshot), encoding="utf-8")

            def publish_pending(delay):
                nonlocal now
                now += delay
                assert now < 0.75, "The wait for a stalled monitor must be bounded"
                if marker is not None and now >= marker:
                    scanning.write_text(str(marker), encoding="ascii")
                if publish_at is not None and now >= publish_at:
                    write(0.49, True)
                    scanning.unlink(missing_ok=True)

            if previous == "idle":
                write(0.25, False)
            elif previous == "late":
                write(0.51, True)
            clock.sleep = publish_pending
            return monitor

        def wait(timeout):
            nonlocal now
            if child.kill.called:
                return -1
            now = 0.55 if previous == "late" and now == 0 else now + timeout
            if now >= 0.8:
                return 0
            raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)

        child.wait.side_effect = wait
        with (
            patch.object(run_eval, "time", clock),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_TIMEOUT", watchdog),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 0.5),
            self._controlled_child(run_eval, return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=0.5)
        assert result["timeout"] is (publish_at is None)
        assert child.kill.called is (publish_at is None)

    @pytest.mark.parametrize(
        "case,budget,first_read,finish,expected_timeout,expected_stall",
        [
            ("late completion", 1.0, 0.5, 2.1, True, False),
            ("timely progress", 3.0, 1.1, 1.2, False, False),
            ("stall during read", 1.0, 1.0, 1.6, False, True),
            ("stale first read", 1.0, 6.0, 6.0, False, False),
            ("stale late exit", 1.0, 6.6, 6.6, True, False),
        ],
    )
    def test_download_publication_and_child_exit_share_one_timeline(
        self, run_eval, case, budget, first_read, finish, expected_timeout, expected_stall
    ):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.side_effect = lambda: 0 if now >= finish or child.kill.called else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None
        clock = SimpleNamespace(perf_counter=lambda: now)

        def start_monitor(env, progress_path):
            scanning = progress_path.with_suffix(".scanning")

            def write(at, *, active=True, stalled_at=None):
                snapshot = {
                    "observed_at": at,
                    "active": active,
                    "active_since": 0.5 if active else None,
                    "last_progress": at if active else 0.5,
                    "completed": [] if active else [[0.5, at]],
                    "stalled_at": stalled_at,
                }
                progress_path.write_text(json.dumps(snapshot), encoding="utf-8")

            def publish(delay):
                nonlocal now
                now += delay
                if case == "late completion":
                    if now < 2.2:
                        return
                    write(1.0, active=False)
                elif case == "timely progress":
                    write(0.95)
                else:
                    if now < 1.4:
                        return
                    write(1.3, active=False, stalled_at=1.25)
                scanning.unlink()

            def wait(timeout):
                nonlocal now
                if child.kill.called:
                    return -1
                if now == 0:
                    now = first_read
                    if case == "stall during read":
                        scanning.write_text(str(0.5), encoding="ascii")
                    elif case == "timely progress":
                        scanning.touch()
                elif timeout:
                    now = finish
                    if case == "late completion":
                        scanning.touch()
                if now >= finish:
                    return 0
                raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)

            if case != "stall during read":
                write(0.5)
            child.wait.side_effect = wait
            clock.sleep = publish
            return monitor

        stall = {"timely progress": 0.5, "stall during read": 0.75}.get(case, 120.0)
        with (
            patch.object(run_eval, "time", clock),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", stall),
            self._controlled_child(run_eval, return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=budget)
        assert result["timeout"] is expected_timeout
        assert result["hf_download_stalled"] is expected_stall

    @pytest.mark.parametrize(
        "observed_at,publish_at",
        [(1.9, 2.11), (1.9, 2.3), (2.0, 2.3), (2.05, 2.3)],
    )
    def test_resumed_deadline_waits_for_second_download_publication(
        self, run_eval, observed_at, publish_at
    ):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.side_effect = lambda: 0 if child.kill.called or now >= 2.5 else None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None
        clock = SimpleNamespace(perf_counter=lambda: now)

        def start_monitor(env, path):
            scanning = path.with_suffix(".scanning")

            def write(at, active, completed):
                path.write_text(
                    json.dumps(
                        {
                            "observed_at": at,
                            "active": active,
                            "active_since": at if active else None,
                            "last_progress": at,
                            "completed": completed,
                        }
                    ),
                    encoding="utf-8",
                )

            def publish(delay):
                nonlocal now
                now += delay
                if now < publish_at:
                    return
                write(observed_at, True, [[0.5, 1.0]])
                scanning.unlink()

            def wait(timeout):
                nonlocal now
                if child.kill.called:
                    return -1
                if now == 0:
                    now = 0.5
                    write(now, True, [])
                elif now == 0.5:
                    now = 2.1
                    write(1.0, False, [[0.5, 1.0]])
                    scanning.write_text(str(observed_at), encoding="ascii")
                elif timeout:
                    now = 2.5
                    return 0
                raise run_eval.subprocess.TimeoutExpired("controlled-child", timeout)

            child.wait.side_effect = wait
            clock.sleep = publish
            return monitor

        with (
            patch.object(run_eval, "time", clock),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 1.0),
            self._controlled_child(run_eval, return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=1)

        # The first completion at 1.0 resets the execution deadline to 2.0.
        timely = observed_at <= 2.0
        assert result["exit_code"] == (0 if timely else -1)
        assert result["timeout"] is not timely
        if not timely:
            assert now < publish_at

    @pytest.mark.parametrize(
        "budget,finish,active,stalled",
        [(0.5, 1.5, False, True), (2.0, 1.5, False, True), (0.5, 0.7, True, False)],
    )
    def test_stall_counts_only_if_confirmed_for_the_child_lifetime(
        self, run_eval, budget, finish, active, stalled
    ):
        now = 0.0
        child = MagicMock(pid=123, returncode=0)
        child.poll.return_value = 0
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def start_monitor(env, progress_path):
            def wait(timeout):
                nonlocal now
                now = finish
                snapshot = {
                    "observed_at": 1.3,
                    "active": active,
                    "active_since": 0.25 if active else None,
                    "last_progress": 0.3,
                    "completed": [] if active else [[0.25, 1.3]],
                    "stalled_at": 0.8,
                }
                progress_path.write_text(json.dumps(snapshot), encoding="utf-8")
                return 0

            child.wait.side_effect = wait
            return monitor

        with (
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now)),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 0.5),
            self._controlled_child(run_eval, return_value=child),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(["controlled-child"], timeout=budget)

        assert result["hf_download_stalled"] is stalled
        assert result["timeout"] is False
        assert result["exit_code"] == (-1 if stalled else 0)

    def test_child_exit_detected_while_waiter_is_delayed(self, run_eval):
        child = MagicMock(pid=123)
        child.poll.return_value = 0
        with (
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: 0.25)),
            patch.object(run_eval._thread, "start_new_thread"),
            patch.object(run_eval.os, "waitid", create=True),
        ):
            completion = run_eval._ChildExit(child)
            assert completion.wait(timeout=0) == (0.25, True)
        if hasattr(run_eval.os, "WNOWAIT"):
            child.poll.assert_not_called()

    def test_completion_recorded_as_wait_expires_precedes_delayed_clock_read(self, run_eval):
        child = MagicMock()
        now = 0.25
        with (
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now)),
            patch.object(run_eval._thread, "start_new_thread") as start,
            patch.object(run_eval.os, "waitid", create=True),
        ):
            completion = run_eval._ChildExit(child)
            observe, args = start.call_args.args

            def expired(timeout):
                nonlocal now
                observe(*args)
                now += 1.0
                return False

            with patch.object(completion._done, "wait", side_effect=expired):
                assert completion.wait(timeout=0.25) == (0.25, True)

    @pytest.mark.parametrize("sink", ["console", "event log"])
    def test_blocked_report_cannot_delay_timeout_enforcement(self, run_eval, tmp_path, sink):
        blocked = threading.Event()
        release = threading.Event()
        marker = tmp_path / "overran"
        script = (
            f"import time; from pathlib import Path; time.sleep(1.5); Path({str(marker)!r}).touch()"
        )

        def slow_report(message):
            if sink == "console" and "[spawned]" in message:
                blocked.set()
                release.wait(3)

        original_open = Path.open

        def open_log(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if sink == "event log" and path.name == "events.jsonl":
                write = stream.write

                def slow_write(line):
                    if json.loads(line)["event"] == "spawned":
                        blocked.set()
                        release.wait(3)
                    return write(line)

                stream.write = slow_write
            return stream

        try:
            with (
                patch.object(run_eval, "safe_print", side_effect=slow_report),
                patch.object(Path, "open", open_log),
            ):
                result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=0.5)
            assert blocked.is_set()
            assert result["timeout"]
            assert not marker.exists()
            assert result["event_log_complete"] is (sink == "console")
            if sink == "console":
                log = Path(result["log_dir"]) / "events.jsonl"
                assert json.loads(log.read_text().splitlines()[-1])["event"] == "exited"
        finally:
            release.set()

    def test_event_log_reports_failed_write_even_if_queue_drains(self, run_eval):
        with patch.object(run_eval, "_append_event", side_effect=OSError("unavailable")):
            result = run_eval._run_subprocess([sys.executable, "-c", "pass"], timeout=5)
        assert result["exit_code"] == 0
        assert result["event_log_complete"] is False

    def test_full_stdout_pipe_does_not_lock_interpreter_shutdown(self, run_eval, tmp_path):
        # Keep the read end open without draining it. A worker using buffered
        # print on this pipe would hold stdout's lock during finalization.
        script = "\n".join(
            [
                "import os, sys",
                "from pathlib import Path",
                "from unittest.mock import patch",
                "sys.path.insert(0, sys.argv[1])",
                "import run_eval",
                "run_eval._SUBPROCESS_LOG_ROOT = Path(sys.argv[2])",
                "fd = sys.stdout.fileno()",
                "os.set_blocking(fd, False)",
                "try:",
                "    while os.write(fd, b'x' * 4096): pass",
                "except BlockingIOError: pass",
                "finally: os.set_blocking(fd, True)",
                "with patch.object(run_eval, '_start_hf_download_monitor', side_effect=OSError):",
                "    result = run_eval._run_subprocess([sys.executable, '-c', 'pass'], timeout=5)",
                "sys.exit(result['exit_code'])",
            ]
        )
        env = dict(run_eval.os.environ)
        env.pop("PYTHONUNBUFFERED", None)
        with run_eval.subprocess.Popen(
            [sys.executable, "-c", script, str(Path(run_eval.__file__).parent), str(tmp_path)],
            stdout=run_eval.subprocess.PIPE,
            stderr=run_eval.subprocess.PIPE,
            env=env,
        ) as proc:
            try:
                assert proc.wait(timeout=12) == 0, proc.stderr.read()
            finally:
                if proc.poll() is None:
                    proc.kill()

    def test_monitor_warning_does_not_block_interpreter_shutdown(self, run_eval, tmp_path):
        # logging.shutdown waits for handlers even if their writer thread is a daemon.
        script = "\n".join(
            [
                "import logging, sys, threading",
                "from pathlib import Path",
                "from unittest.mock import patch",
                "sys.path.insert(0, sys.argv[1])",
                "import run_eval",
                "run_eval._SUBPROCESS_LOG_ROOT = Path(sys.argv[2])",
                "class Blocked(logging.Handler):",
                "    def emit(self, record): threading.Event().wait(30)",
                "run_eval.logger.addHandler(Blocked())",
                "with patch.object(run_eval, '_start_hf_download_monitor', side_effect=OSError):",
                "    result = run_eval._run_subprocess([sys.executable, '-c', 'pass'], timeout=5)",
                "sys.exit(result['exit_code'])",
            ]
        )
        result = run_eval.subprocess.run(
            [sys.executable, "-c", script, str(Path(run_eval.__file__).parent), str(tmp_path)],
            timeout=10,
            capture_output=True,
            check=True,
        )
        assert b"monitor_disabled" in result.stdout

    def test_reporting_delay_does_not_turn_a_completed_child_into_a_timeout(self, run_eval):
        def slow_report(message):
            if "[spawned]" in message:
                time.sleep(1.2)

        with patch.object(run_eval, "safe_print", side_effect=slow_report):
            result = run_eval._run_subprocess([sys.executable, "-c", "pass"], timeout=1.0)

        assert result["exit_code"] == 0
        assert result["timeout"] is False

    @pytest.mark.parametrize("job_failure", [False, True] if sys.platform == "win32" else [False])
    def test_late_exit_still_terminates_descendant_after_root_is_reaped(
        self, run_eval, tmp_path, monkeypatch, job_failure
    ):
        import psutil

        if job_failure:
            monkeypatch.setattr(
                run_eval._ProcessTreeGuard, "terminate", MagicMock(side_effect=OSError)
            )

        marker = tmp_path / "worker.pid"
        script = "\n".join(
            [
                "import subprocess, sys, time",
                "from pathlib import Path",
                "worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])",
                f"marker = Path({str(marker)!r})",
                "marker.with_suffix('.tmp').write_text(str(worker.pid))",
                "marker.with_suffix('.tmp').replace(marker)",
                "time.sleep(1.2)",
            ]
        )

        worker = None

        original_wait = run_eval._ChildExit.wait

        def delay_wait(observer, timeout):
            nonlocal worker
            if worker is None:
                deadline = time.perf_counter() + 1.8
                while not marker.exists() and time.perf_counter() < deadline:
                    time.sleep(0.01)
                worker = psutil.Process(int(marker.read_text()))
                time.sleep(max(0, deadline - time.perf_counter()))
            return original_wait(observer, timeout)

        try:
            with patch.object(run_eval._ChildExit, "wait", delay_wait):
                result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=1)
            assert result["timeout"] is True
            assert worker is not None
            with contextlib.suppress(psutil.NoSuchProcess):
                if worker.status() != psutil.STATUS_ZOMBIE:
                    worker.wait(timeout=2)
        finally:
            if worker is not None:
                with contextlib.suppress(psutil.NoSuchProcess):
                    worker.kill()

    def test_stall_cannot_predate_first_active_scan(self, run_eval, tmp_path):
        import psutil

        now = 0.0
        tracker = MagicMock(last_progress=now)
        progress = tmp_path / "progress.json"

        def scan(at):
            nonlocal now
            tracker.snapshot_started_at = at
            now += 1.0
            return True

        tracker.poll.side_effect = scan
        with (
            patch.object(run_eval, "_HfDownloadTracker", return_value=tracker),
            patch.object(psutil, "pid_exists", side_effect=[True, True, False]),
            patch.object(
                run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=MagicMock())
            ),
        ):
            run_eval._monitor_hf_downloads(123, progress, stall_timeout=0.5)

        snapshot = json.loads(progress.read_text(encoding="utf-8"))
        assert snapshot["active_since"] <= snapshot["stalled_at"] <= snapshot["observed_at"]

    @pytest.mark.parametrize("growth", ["before_stat", "after_stat", None])
    def test_delayed_scan_distinguishes_growth_from_confirmed_inactivity(
        self, run_eval, tmp_path, growth
    ):
        import psutil

        progress = tmp_path / "progress.json"
        now = 0.25
        incomplete = tmp_path / "hub" / "model.incomplete"
        incomplete.parent.mkdir()
        observations = []
        snapshot = run_eval._snapshot_hf_downloads

        def slow_snapshot(env):
            nonlocal now
            files = snapshot(env)
            if len(observations) == 1 and growth == "after_stat":
                # The file grows while the remaining cache entries are scanned.
                with incomplete.open("ab") as stream:
                    stream.write(b"x")
                now += 0.75
            return files

        def open_paths(pid):
            nonlocal now
            assert progress.with_suffix(".scanning").exists()
            if len(observations) == 1 and growth != "after_stat":
                now += 0.75
            if len(observations) == 3:
                incomplete.unlink()
                return set()
            if len(observations) != 1 or growth == "before_stat":
                with incomplete.open("ab") as stream:
                    stream.write(b"x")
            return {run_eval._normalized_path(incomplete)}

        def tick(interval):
            nonlocal now
            assert not progress.with_suffix(".scanning").exists()
            observations.append(json.loads(progress.read_text(encoding="utf-8")))
            now += 0.1

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(run_eval, "_process_tree_open_paths", side_effect=open_paths),
            patch.object(run_eval, "_snapshot_hf_downloads", side_effect=slow_snapshot),
            patch.object(psutil, "pid_exists", side_effect=[True] * 4 + [False]),
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=tick)),
        ):
            run_eval._monitor_hf_downloads(123, progress, stall_timeout=0.5)

        first, delayed, resumed, final = observations
        assert delayed["observed_at"] - first["observed_at"] > 0.5
        assert resumed["last_progress"] > delayed["last_progress"]
        expected = None if growth else first["last_progress"] + 0.5
        assert delayed["stalled_at"] == resumed["stalled_at"] == final["stalled_at"] == expected
        assert final["active"] is False

    def test_monitor_tracks_first_observation_of_each_active_period(self, run_eval, tmp_path):
        import psutil

        progress = tmp_path / "progress.json"
        now = 0.45
        observations = []
        tracker = MagicMock(last_progress=now, snapshot_started_at=now)
        tracker.poll.side_effect = [True, True, False, True, False]

        def tick(interval):
            nonlocal now
            observations.append(json.loads(progress.read_text(encoding="utf-8")))
            if len(observations) == 4:
                progress.with_suffix(".ack").write_text(
                    str(observations[2]["observed_at"]), encoding="ascii"
                )
            now += interval
            tracker.last_progress = now
            tracker.snapshot_started_at = now

        with (
            patch.object(run_eval, "_HfDownloadTracker", return_value=tracker),
            patch.object(psutil, "pid_exists", side_effect=[True] * 5 + [False]),
            patch.object(run_eval, "time", SimpleNamespace(perf_counter=lambda: now, sleep=tick)),
        ):
            run_eval._monitor_hf_downloads(123, progress)

        first, second, idle, resumed, final = observations
        assert second["observed_at"] > first["observed_at"]
        assert second["active_since"] == first["observed_at"]
        assert idle["active_since"] is None
        assert resumed["active_since"] == resumed["observed_at"]
        assert idle["completed"] == [[first["observed_at"], idle["observed_at"]]]
        assert resumed["completed"] == idle["completed"]
        assert final["completed"] == [[resumed["observed_at"], final["observed_at"]]]

    def test_unrelated_hf_download_does_not_suspend_execution_timeout(self, run_eval, tmp_path):
        incomplete = tmp_path / "hub" / "models--acme--model" / "blobs" / "model.incomplete"
        sibling_script = self._download_script(incomplete, [0.1] * 20)

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 1.0),
        ):
            sibling = run_eval.subprocess.Popen([sys.executable, "-c", sibling_script])
            try:
                deadline = time.perf_counter() + 2
                while not incomplete.exists() and time.perf_counter() < deadline:
                    time.sleep(0.01)
                assert incomplete.exists()

                result = run_eval._run_subprocess(
                    [sys.executable, "-c", "import time; time.sleep(1.2)"],
                    timeout=0.5,
                )
            finally:
                sibling.kill()
                sibling.wait(timeout=5)

        assert result["exit_code"] == -1
        assert result["timeout"] is True
        assert result["hf_download_stalled"] is False

    def test_stalled_xdg_hf_download_uses_independent_timeout(self, run_eval, tmp_path):
        incomplete = (
            tmp_path / "huggingface" / "hub" / "models--acme--model" / "blobs" / "model.incomplete"
        )
        script = self._download_script(incomplete, [5.0])

        with (
            self._cache_env(run_eval, XDG_CACHE_HOME=tmp_path),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 0.5),
        ):
            result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=5)

        assert result["exit_code"] == -1
        assert result["timeout"] is False
        assert result["hf_download_stalled"] is True

    def test_execution_without_hf_download_uses_original_timeout(self, run_eval):
        with patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 1.0):
            result = run_eval._run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.5
            )

        assert result["exit_code"] == -1
        assert result["timeout"] is True
        assert result["hf_download_stalled"] is False

    def test_hf_http_timeouts_match_stall_timeout(self, run_eval):
        script = (
            "import os; "
            "print(os.environ['HF_HUB_DOWNLOAD_TIMEOUT']); "
            "print(os.environ['HF_HUB_ETAG_TIMEOUT'])"
        )

        with patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 120.0):
            result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=5)

        assert result["exit_code"] == 0
        assert result["stdout"].splitlines() == ["120", "120"]

    def test_subprocess_diagnostics_survive_timeout(self, run_eval, tmp_path, capsys):
        script = (
            "import sys, time; print('started', flush=True); "
            "print('waiting for response', file=sys.stderr, flush=True); time.sleep(5)"
        )
        with (
            self._cache_env(run_eval, HF_HOME=tmp_path / "hf"),
            patch.object(run_eval, "_SUBPROCESS_LOG_ROOT", tmp_path / "logs", create=True),
            patch.object(run_eval, "_SUBPROCESS_HEARTBEAT_INTERVAL", 0.1, create=True),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_TIMEOUT", 0.1),
        ):
            result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=0.8)

        event_paths = list((tmp_path / "logs").glob("*/events.jsonl"))
        assert len(event_paths) == 1
        log_dir = event_paths[0].parent
        events = [json.loads(line) for line in event_paths[0].read_text().splitlines()]
        assert events[0]["event"] == "starting"
        assert events[0]["command"] == [sys.executable, "-c", script]
        spawned = next(event for event in events if event["event"] == "spawned")
        assert spawned["pid"] > 0
        heartbeats = [event for event in events if event["event"] == "heartbeat"]
        assert heartbeats
        assert heartbeats[-1]["stdout_bytes"] > 0
        assert heartbeats[-1]["stderr_bytes"] > 0
        assert heartbeats[-1]["execution_remaining"] <= 0.8
        assert "output_idle_seconds" in heartbeats[-1]
        assert "monitor_state" in heartbeats[-1]
        assert any(event["event"] == "timeout" for event in events)
        assert any(event["event"] == "cleanup_complete" for event in events)
        assert events[-1]["event"] == "exited"
        assert events[-1]["timeout"] is True
        assert result["timeout"] is True
        assert (log_dir / "stdout.log").read_text().strip() == "started"
        assert (log_dir / "stderr.log").read_text().strip() == "waiting for response"
        console = capsys.readouterr().out
        assert str(log_dir) in console
        assert "[heartbeat]" in console
        assert f"pid={spawned['pid']}" in console

    def test_download_progress_timestamp_includes_scan_time(self, run_eval, tmp_path):
        incomplete = tmp_path / "model.incomplete"
        tracker = run_eval._HfDownloadTracker({}, now=1.0)
        tracker.bind(123)

        with (
            patch.object(
                run_eval,
                "_process_tree_open_paths",
                return_value={run_eval._normalized_path(incomplete)},
            ),
            patch.object(run_eval, "_snapshot_hf_downloads", return_value={incomplete: (1, 1)}),
            patch.object(run_eval.time, "perf_counter", return_value=7.0),
        ):
            assert tracker.poll(now=2.0) is True

        assert tracker.last_progress == 7.0

    @pytest.mark.parametrize(
        "blocked_function", ["_process_tree_open_paths", "_snapshot_hf_downloads"]
    )
    def test_blocked_download_monitor_cannot_disable_execution_timeout(
        self, run_eval, tmp_path, blocked_function
    ):
        monitor_script = self._monitor_script(
            "def blocked_scan(*args):\n"
            "    time.sleep(30)\n"
            "    return set()\n"
            f"run_eval.{blocked_function} = blocked_scan"
        )
        monitors = []
        original_start = run_eval._start_hf_download_monitor

        def start_monitor(*args):
            monitor = original_start(*args)
            monitors.append(monitor)
            return monitor

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_TIMEOUT", 0.2),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_CODE", monitor_script),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2
            )

        assert result["exit_code"] == -1
        assert result["elapsed"] < 0.8
        assert result["timeout"] is True
        assert result["hf_download_stalled"] is False
        assert len(monitors) == 1
        assert monitors[0].poll() is not None

    @pytest.mark.parametrize("report_delay", [0, 1.5])
    def test_stale_active_download_monitor_cannot_suspend_timeout_forever(
        self, run_eval, tmp_path, report_delay
    ):
        # Exercise the timeout clock, not Windows process startup/cleanup latency.
        now = 100.0
        proc = MagicMock(pid=123, returncode=None)
        proc.poll.return_value = None
        monitor = MagicMock(pid=456)
        monitor.poll.return_value = None

        def wait(timeout):
            nonlocal now
            if proc.poll.return_value is not None:
                return proc.poll.return_value
            if now == 100.25:
                now += report_delay
            now += timeout
            raise run_eval.subprocess.TimeoutExpired("test-child", timeout)

        def kill():
            proc.poll.return_value = -1

        def start_monitor(env, progress_path):
            progress_path.write_text(
                json.dumps({"observed_at": now, "active": True, "last_progress": now}),
                encoding="utf-8",
            )
            return monitor

        proc.wait.side_effect = wait
        proc.kill.side_effect = kill

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_TIMEOUT", 0.5),
            patch.object(run_eval, "_HF_DOWNLOAD_STALL_TIMEOUT", 5.0),
            patch.object(run_eval.time, "perf_counter", side_effect=lambda: now),
            self._controlled_child(run_eval, return_value=proc),
            patch.object(run_eval, "_start_hf_download_monitor", side_effect=start_monitor),
        ):
            result = run_eval._run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.5
            )

        assert result["timeout"] is True
        assert result["hf_download_stalled"] is False
        assert result["elapsed"] <= max(1.0, report_delay + 0.5)
        events = [
            json.loads(line)["event"]
            for line in (Path(result["log_dir"]) / "events.jsonl").read_text().splitlines()
        ]
        assert events.index("download_active") < events.index("monitor_disabled")
        assert events.index("monitor_disabled") < events.index("execution_resumed")
        assert events.index("execution_resumed") < events.index("timeout")
        proc.kill.assert_called_once()
        monitor.kill.assert_called()

    def test_monitor_start_failure_keeps_execution_timeout(self, run_eval, tmp_path):
        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(
                run_eval, "_start_hf_download_monitor", side_effect=OSError("unavailable")
            ),
        ):
            result = run_eval._run_subprocess(
                [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2
            )

        assert result["timeout"] is True
        assert result["elapsed"] < 1.0

    def test_monitor_retries_temporarily_locked_state_file(self, run_eval, tmp_path):
        import psutil

        progress_path = tmp_path / "progress.json"
        tracker = MagicMock()
        tracker.poll.return_value = True
        tracker.last_progress = time.perf_counter()
        tracker.snapshot_started_at = tracker.last_progress
        original_replace = Path.replace
        attempts = []

        def replace_when_unlocked(source, target):
            attempts.append(source)
            if len(attempts) == 1:
                # Delayed publication must leave evidence of the first active scan.
                marker = progress_path.with_suffix(".scanning").read_text(encoding="ascii")
                assert marker == str(json.loads(source.read_text())["active_since"])
                raise PermissionError("state file is being read")
            return original_replace(source, target)

        with (
            patch.object(run_eval, "_HfDownloadTracker", return_value=tracker),
            patch.object(psutil, "pid_exists", side_effect=[True, True, False]),
            patch.object(Path, "replace", replace_when_unlocked),
            patch.object(run_eval.time, "sleep"),
        ):
            run_eval._monitor_hf_downloads(123, progress_path)

        snapshot = json.loads(progress_path.read_text(encoding="utf-8"))
        assert snapshot["active"] is True
        assert snapshot["last_progress"] == tracker.last_progress
        assert tracker.poll.call_count == 2

    def test_thread_start_cannot_block_subprocess_timeout(self, run_eval, tmp_path):
        original_start = threading.Thread.start
        script = (
            "import sys, time; sys.stderr.write('x' * 262144); sys.stderr.flush(); time.sleep(5)"
        )

        def delayed_start(thread):
            threading.Event().wait(1.0)
            return original_start(thread)

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(threading.Thread, "start", delayed_start),
            patch.object(run_eval, "_HF_DOWNLOAD_MONITOR_TIMEOUT", 0.1),
        ):
            result = run_eval._run_subprocess(
                [sys.executable, "-c", script],
                timeout=0.2,
            )

        assert result["exit_code"] == -1
        assert result["timeout"] is True
        assert result["elapsed"] < 1.0

    def test_large_stdout_and_stderr_are_captured_without_reader_threads(self, run_eval, tmp_path):
        output_size = 262144
        script = (
            "import sys; "
            f"sys.stdout.buffer.write(b'o' * {output_size} + b'\\xff'); "
            f"sys.stderr.buffer.write(b'e' * {output_size} + b'\\xfe')"
        )

        with (
            self._cache_env(run_eval, HF_HOME=tmp_path),
            patch.object(threading.Thread, "start", side_effect=AssertionError("thread startup")),
        ):
            result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=5)

        assert result["exit_code"] == 0
        assert result["stdout"] == (b"o" * output_size + b"\xff").decode("utf-8", errors="replace")
        assert result["stderr"] == (b"e" * output_size + b"\xfe").decode("utf-8", errors="replace")

    def test_inherited_output_handles_do_not_delay_collection(self, run_eval, tmp_path):
        descendant_pid_path = tmp_path / "descendant.pid"
        script = "\n".join(
            [
                "import subprocess, sys",
                "from pathlib import Path",
                "child = subprocess.Popen(",
                "    [sys.executable, '-c', 'import time; time.sleep(30)'],",
                "    stdout=sys.stdout, stderr=sys.stderr,",
                ")",
                f"Path({str(descendant_pid_path)!r}).write_text(str(child.pid))",
                "print('parent completed', flush=True)",
            ]
        )
        try:
            with self._cache_env(run_eval, HF_HOME=tmp_path):
                result = run_eval._run_subprocess([sys.executable, "-c", script], timeout=5)

            assert result["exit_code"] == 0
            assert result["stdout"].strip() == "parent completed"
            assert result["elapsed"] < 2.0
        finally:
            if descendant_pid_path.exists():
                run_eval._kill_process_tree(int(descendant_pid_path.read_text()))


def test_curated_target_models_preserve_existing_priorities(run_eval):
    testsets_dir = Path(__file__).resolve().parents[3] / "scripts" / "e2e_eval" / "testsets"
    curated = json.loads((testsets_dir / "models_curated.json").read_text(encoding="utf-8"))
    target_entries = curated[-43:]
    target_keys = {(entry["hf_id"], entry["task"]) for entry in target_entries}
    expected_p2 = {
        ("Helsinki-NLP/opus-mt-en-ru", "translation"),
        ("Helsinki-NLP/opus-mt-fr-en", "translation"),
        ("cross-encoder/ms-marco-MiniLM-L4-v2", "text-classification"),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "text-classification"),
        ("facebook/bart-large-mnli", "text-classification"),
        ("mixedbread-ai/mxbai-rerank-xsmall-v1", "text-classification"),
    }

    entries = run_eval.load_registry(testsets_dir / "models_all.json")
    generated = [entry for entry in entries if (entry.hf_id, entry.task) in target_keys]

    assert len(target_entries) == 43
    assert len(generated) == 43
    assert {entry["group"] for entry in target_entries} == {"Top200"}
    assert {
        (entry["hf_id"], entry["task"]) for entry in target_entries if entry["priority"] == "P2"
    } == expected_p2
    assert sum(entry["priority"] == "P3" for entry in target_entries) == 37
    assert {
        (entry.hf_id, entry.task) for entry in generated if entry.priority == "P2"
    } == expected_p2
    assert sum(entry.priority == "P3" for entry in generated) == 37
    assert {entry.group for entry in generated} == {"Top200"}
    assert "Cross EP" not in json.dumps(curated)
    assert "Cross EP" not in (testsets_dir / "models_all.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("ep,device", [("auto", "npu"), ("qnn", "auto")])
def test_recipe_copy_rejects_automatic_destination(run_eval, ep, device):
    with pytest.raises(
        ValueError,
        match="--copy-recipes-from requires explicit --ep and --device",
    ):
        run_eval._validate_recipe_copy_target(ep, device)


def test_recipe_copy_accepts_concrete_destination(run_eval):
    run_eval._validate_recipe_copy_target("qnn", "npu")


class TestDeducedEpForPinnedDevice:
    """``--device npu`` with ``--ep`` omitted must still see the effective EP.

    The harness forwards its own ``--precision`` to ``winml config``/``build``,
    which suppresses the product-side auto-precision policy. So when only the
    device is pinned, the harness has to deduce the EP itself — otherwise a run
    on an AMD-only host expands quantized jobs and forces ``w8a16`` onto VitisAI.
    """

    @staticmethod
    def _with_deduced_ep(run_eval, ep_name):
        """Patch the device->EP deduction and reset its cache first."""
        run_eval._deduce_ep_for_device.cache_clear()
        return patch(
            "winml.modelkit.session.default_ep_for_device",
            return_value=ep_name,
        )

    @staticmethod
    def _entry(run_eval):
        return run_eval.ModelEntry(
            hf_id="acme/model",
            task="image-classification",
            model_type="vit",
            priority="P0",
            group="Benchmark",
        )

    def test_skips_quant_when_device_deduces_to_vitisai(self, run_eval):
        with self._with_deduced_ep(run_eval, "VitisAIExecutionProvider"):
            assert run_eval._should_skip_winml_quant(None, "npu") is True
        run_eval._deduce_ep_for_device.cache_clear()

    def test_keeps_quant_when_device_deduces_to_qnn(self, run_eval):
        with self._with_deduced_ep(run_eval, "QNNExecutionProvider"):
            assert run_eval._should_skip_winml_quant(None, "npu") is False
        run_eval._deduce_ep_for_device.cache_clear()

    def test_resolve_precision_drops_w8a16_for_deduced_vitisai(self, run_eval):
        with self._with_deduced_ep(run_eval, "VitisAIExecutionProvider"):
            assert run_eval._resolve_precision("npu", None) is None
        run_eval._deduce_ep_for_device.cache_clear()

    def test_build_jobs_drops_quantized_fanout_for_deduced_vitisai(self, run_eval):
        """No ``--ep``: the NPU quantized fan-out collapses to one unquantized job."""
        with self._with_deduced_ep(run_eval, "VitisAIExecutionProvider"):
            jobs = run_eval._build_jobs([self._entry(run_eval)], None, "npu", ep=None)
        run_eval._deduce_ep_for_device.cache_clear()

        assert len(jobs) == 1
        assert jobs[0].fallback_precision is None

    def test_build_jobs_still_expands_for_deduced_qnn(self, run_eval):
        """The same path keeps the w8a8 + w8a16 fan-out on a QNN host."""
        with self._with_deduced_ep(run_eval, "QNNExecutionProvider"):
            jobs = run_eval._build_jobs([self._entry(run_eval)], None, "npu", ep=None)
        run_eval._deduce_ep_for_device.cache_clear()

        assert [j.fallback_precision for j in jobs] == list(run_eval._NPU_FALLBACK_PRECISIONS)

    def test_auto_device_defers_to_the_product(self, run_eval):
        """``--device auto`` must not deduce.

        The product resolves that itself and applies its own auto-precision
        policy; the harness forces no precision, so there is nothing to gate.
        """
        run_eval._deduce_ep_for_device.cache_clear()
        assert run_eval._deduce_ep_for_device("auto") is None
        assert run_eval._should_skip_winml_quant(None, "auto") is False


class TestBuildJobsTargetResolution:
    @staticmethod
    def _entry(run_eval):
        return run_eval.ModelEntry(
            hf_id="acme/model",
            task="image-classification",
            model_type="vit",
            priority="P0",
            group="Benchmark",
        )

    @pytest.mark.parametrize(
        ("ep", "device", "resolved_ep", "resolved_device"),
        [
            (None, "cpu", "CPUExecutionProvider", "cpu"),
            ("qnn", "auto", "QNNExecutionProvider", "npu"),
        ],
    )
    def test_resolves_single_auto_axis_before_recipe_lookup(
        self, run_eval, ep, device, resolved_ep, resolved_device
    ):
        with (
            patch.object(
                run_eval,
                "_resolve_eval_target",
                return_value=(resolved_ep, resolved_device),
            ) as resolve,
            patch.object(run_eval, "discover_recipe_variants", return_value=[]) as discover,
        ):
            run_eval._build_jobs([self._entry(run_eval)], Path("recipes"), device, ep=ep)

        resolve.assert_called_once_with(ep, device)
        discover.assert_called_once_with(
            Path("recipes"),
            "acme/model",
            "image-classification",
            ep=resolved_ep,
            device=resolved_device,
        )


class TestResolvePrecision:
    """Behaviour of ``_resolve_precision`` for the new ``ep`` arg."""

    def test_npu_default_unchanged(self, run_eval):
        assert run_eval._resolve_precision("npu", None) == "w8a16"
        assert run_eval._resolve_precision("npu", None, ep=None) == "w8a16"

    def test_cpu_default_unchanged(self, run_eval):
        assert run_eval._resolve_precision("cpu", None) is None
        assert run_eval._resolve_precision("gpu", None) is None

    def test_explicit_precision_takes_precedence_on_npu(self, run_eval):
        assert run_eval._resolve_precision("npu", "fp16") == "fp16"
        assert run_eval._resolve_precision("cpu", "fp16", ep="DmlExecutionProvider") == "fp16"

    def test_skip_quant_ep_drops_default(self, run_eval):
        assert run_eval._resolve_precision("npu", None, ep="vitisai") is None
        assert run_eval._resolve_precision("npu", None, ep="VitisAIExecutionProvider") is None

    def test_skip_quant_ep_drops_explicit_with_warning(self, run_eval, capsys):
        result = run_eval._resolve_precision("npu", "w8a8", ep="vitisai")
        assert result is None
        captured = capsys.readouterr()
        # Warning must mention the dropped value and the EP so the override
        # is visible in the log when an explicit per-model precision is set
        # for an EP that runs on the unquantized variant. The EP is reported in
        # its canonical form, which also covers the deduced-EP case.
        assert "w8a8" in captured.out
        assert "vitisai" in captured.out.lower()


class TestResolveOpTracing:
    """Behaviour of ``_resolve_op_tracing`` and the target-key helpers."""

    @staticmethod
    def _entry(run_eval, targets):
        return run_eval.ModelEntry(
            hf_id="acme/model",
            task="image-classification",
            model_type="vit",
            group="test",
            priority="P0",
            op_tracing_targets=list(targets),
        )

    def test_explicit_disabled_overrides_optin(self, run_eval):
        # A model that opts in must still be forced off by an explicit 'disabled'.
        entry = self._entry(run_eval, ["QNNExecutionProvider_npu"])
        assert run_eval._resolve_op_tracing("disabled", entry, "qnn", "npu") is None

    @pytest.mark.parametrize("level", ["basic", "detail"])
    def test_explicit_level_used_as_is(self, run_eval, level):
        # Explicit basic/detail is honoured regardless of opt-in or EP/device.
        entry = self._entry(run_eval, [])
        assert run_eval._resolve_op_tracing(level, entry, "qnn", "npu") == level
        assert run_eval._resolve_op_tracing(level, entry, None, "auto") == level

    def test_unset_auto_enables_on_matching_target(self, run_eval):
        entry = self._entry(run_eval, ["QNNExecutionProvider_npu"])
        assert run_eval._resolve_op_tracing(None, entry, "qnn", "npu") == "basic"

    def test_unset_no_match_stays_off(self, run_eval):
        entry = self._entry(run_eval, ["QNNExecutionProvider_npu"])
        # Different device (dml/npu) and a model without targets both stay off.
        assert run_eval._resolve_op_tracing(None, entry, "dml", "npu") is None
        assert run_eval._resolve_op_tracing(None, self._entry(run_eval, []), "qnn", "npu") is None

    def test_unset_device_auto_does_not_match(self, run_eval):
        # 'auto' is not resolved to a concrete device here, so it never matches
        # a device-specific target such as QNNExecutionProvider_npu.
        entry = self._entry(run_eval, ["QNNExecutionProvider_npu"])
        assert run_eval._resolve_op_tracing(None, entry, "qnn", "auto") is None

    def test_unset_no_ep_stays_off(self, run_eval):
        entry = self._entry(run_eval, ["QNNExecutionProvider_npu"])
        assert run_eval._resolve_op_tracing(None, entry, None, "npu") is None


class TestOpTracingTargetKey:
    """The canonical key builder and the registry target normalizer."""

    def test_target_key_normalizes_ep_and_device(self, run_eval):
        assert run_eval.op_tracing_target_key("qnn", "NPU") == "QNNExecutionProvider_npu"
        full = run_eval.op_tracing_target_key("QNNExecutionProvider", "npu")
        assert full == "QNNExecutionProvider_npu"

    def test_target_key_none_without_ep(self, run_eval):
        assert run_eval.op_tracing_target_key(None, "npu") is None
        assert run_eval.op_tracing_target_key("", "npu") is None

    def test_normalize_target_accepts_alias_and_full_name(self, run_eval):
        from utils.registry import normalize_op_tracing_target

        assert normalize_op_tracing_target("qnn_npu") == "QNNExecutionProvider_npu"
        assert normalize_op_tracing_target("QNNExecutionProvider_npu") == "QNNExecutionProvider_npu"
        assert normalize_op_tracing_target("QNN_NPU") == "QNNExecutionProvider_npu"

    def test_registry_normalizes_targets_on_load(self, run_eval, tmp_path):
        registry = tmp_path / "models.json"
        registry.write_text(
            json.dumps(
                [
                    {
                        "hf_id": "acme/model",
                        "task": "image-classification",
                        "model_type": "vit",
                        "group": "test",
                        "priority": "P0",
                        "op_tracing_targets": ["qnn_npu"],
                    }
                ]
            ),
            encoding="utf-8",
        )
        entries = run_eval.load_registry(registry)
        assert entries[0].op_tracing_targets == ["QNNExecutionProvider_npu"]


class TestCompositeOnnxRegistry:
    def test_registry_preserves_composite_onnx(self, run_eval, tmp_path):
        registry = tmp_path / "models.json"
        registry.write_text(
            json.dumps(
                [
                    {
                        "hf_id": "onnx-community/sam3-tracker-ONNX",
                        "task": "mask-generation",
                        "model_type": "sam3_tracker",
                        "group": "Top200",
                        "priority": "P2",
                        "composite_onnx": {
                            "image-encoder": "org/repo/encoder.onnx",
                            "prompt-decoder": "org/repo/decoder.onnx",
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )

        entries = run_eval.load_registry(registry)

        assert entries[0].composite_onnx == {
            "image-encoder": "org/repo/encoder.onnx",
            "prompt-decoder": "org/repo/decoder.onnx",
        }

    def test_run_build_uses_composite_onnx_without_subprocess(self, run_eval, tmp_path):
        entry = run_eval.ModelEntry(
            hf_id="onnx-community/sam3-tracker-ONNX",
            task="mask-generation",
            model_type="sam3_tracker",
            group="Top200",
            priority="P2",
            composite_onnx={
                "image-encoder": "org/repo/encoder.onnx",
                "prompt-decoder": "org/repo/decoder.onnx",
            },
        )

        with patch.object(run_eval, "_run_subprocess") as mock_subprocess:
            result = run_eval._run_build(
                entry,
                "cpu",
                None,
                300,
                tmp_path,
                ep="cpu",
            )

        assert result["success"] is True
        assert result["stage"] == "prebuilt"
        assert result["onnx_paths"] == entry.composite_onnx
        # Nothing is built, so the caller's resolved precision is reported as-is.
        assert result["precision"] is None
        mock_subprocess.assert_not_called()


class TestExtractOnnxPath:
    @pytest.mark.parametrize("width", [80, 240])
    @pytest.mark.parametrize("with_final", [True, False])
    def test_ignores_stage_artifacts(self, run_eval, tmp_path, monkeypatch, width, with_final):
        from rich.console import Console

        from winml.modelkit.utils.console import StageLive, print_final

        export = tmp_path / "model_export.onnx"
        artifact = tmp_path / "model_model.onnx"
        export.touch()
        artifact.touch()
        console = Console(width=width, force_terminal=False, color_system=None)
        with console.capture() as capture:
            with StageLive("export", console) as stage:
                stage.artifact(str(export), export.stat().st_size)
                stage.set_done(0.1)
            console.print("WARNING Model producer not matched: Expected pytorch")
            with StageLive("optimize", console) as stage:
                stage.artifact(str(artifact), artifact.stat().st_size)
                stage.set_done(0.1)
            if with_final:
                print_final(console, 0.2, str(artifact))

        original_is_file = run_eval.Path.is_file

        def check_file(path):
            if "WARNING" in str(path):
                raise OSError(
                    22,
                    "No mapping for the Unicode character exists "
                    "in the target multi-byte code page",
                    str(path),
                    1113,
                )
            return original_is_file(path)

        monkeypatch.setattr(run_eval.Path, "is_file", check_file)

        assert run_eval._extract_onnx_path(
            {"stderr": capture.get(), "stdout": ""}, "test/model", None
        ) == (str(artifact) if with_final else None)

    @pytest.mark.parametrize("marker", ["Final artifact:", "Existing artifact found:"])
    @pytest.mark.parametrize("stream", ["stderr", "stdout"])
    def test_rejoins_rich_wrapped_artifact_path(self, run_eval, tmp_path, marker, stream):
        artifact = tmp_path / "model-with-a-long-name_model.onnx"
        artifact.touch()
        path = str(artifact)
        split_at = len(path) - 12
        build_proc = {"stderr": "", "stdout": ""}
        build_proc[stream] = (
            f"\x1b[36m{marker}\x1b[0m\n"
            f"\x1b[1m{path[:split_at]}\n"
            f"{path[split_at:]}\x1b[0m\n"
            "Use --rebuild to force rebuild.\n"
        )

        assert (
            run_eval._extract_onnx_path(
                build_proc,
                "microsoft/beit-base-patch16-224-pt22k-ft22k",
                "image-classification",
            )
            == path
        )

    @pytest.mark.parametrize("cached_first", [True, False])
    def test_prefers_final_artifact_and_separates_output_streams(
        self, run_eval, tmp_path, cached_first
    ):
        cached = tmp_path / "cached_model.onnx"
        artifact = tmp_path / "final_model.onnx"
        cached.touch()
        artifact.touch()
        stderr = f"Existing artifact found: {cached}\n" if cached_first else ""
        stderr += f"Final artifact: {artifact}"

        assert run_eval._extract_onnx_path(
            {"stderr": stderr, "stdout": "Build completed successfully.\n"},
            "test/model",
            None,
        ) == str(artifact)

    @pytest.mark.parametrize("error_type", [OSError, ValueError])
    @pytest.mark.parametrize("cache_exists", [True, False])
    def test_invalid_artifact_path_uses_cache_fallback(
        self, run_eval, tmp_path, monkeypatch, error_type, cache_exists
    ):
        cache_dir = tmp_path / ".cache" / "winml" / "artifacts" / "test_model"
        cached = cache_dir / "imgcls_valid_model.onnx"
        if cache_exists:
            cache_dir.mkdir(parents=True)
            cached.touch()
        monkeypatch.setattr(run_eval.Path, "home", lambda: tmp_path)
        build_proc = {
            "stderr": f"Final artifact: {tmp_path / 'invalid.onnx'}\n",
            "stdout": "",
        }

        with patch.object(run_eval.Path, "is_file", side_effect=error_type("invalid path")):
            result = run_eval._extract_onnx_path(build_proc, "test/model", "image-classification")

        assert result == (str(cached) if cache_exists else None)

    def test_cache_fallback_rejects_multiple_task_candidates(self, run_eval, tmp_path, monkeypatch):
        cache_dir = tmp_path / ".cache" / "winml" / "artifacts" / "microsoft_beit"
        cache_dir.mkdir(parents=True)
        (cache_dir / "imgcls_fp32_model.onnx").touch()
        (cache_dir / "imgcls_w8a16_model.onnx").touch()
        monkeypatch.setattr(run_eval.Path, "home", lambda: tmp_path)

        assert (
            run_eval._find_cached_model(
                "microsoft/beit", {"stdout": "", "stderr": ""}, "image-classification"
            )
            is None
        )


class TestRunBuildNoQuantInjection:
    """``_run_build`` must append ``--no-quant`` to both winml config and
    winml build invocations when the EP quantizes internally (``EPS_WITH_INTERNAL_QUANT``).
    """

    @staticmethod
    def _make_entry(hf_id="microsoft/resnet-50", task="image-classification"):
        entry = MagicMock()
        entry.hf_id = hf_id
        entry.task = task
        entry.perf_args = []
        return entry

    @staticmethod
    def _make_config_proc(config_path: Path):
        return {
            "exit_code": 0,
            "stdout": f"Generated {config_path}",
            "stderr": "",
            "elapsed": 0.1,
            "command": "winml config ...",
        }

    @staticmethod
    def _make_build_proc():
        return {
            "exit_code": 0,
            "stdout": "Build cache: /tmp/x_model.onnx",
            "stderr": "",
            "elapsed": 0.1,
            "command": "winml build ...",
        }

    def _invoke(self, run_eval, ep, tmp_path):
        entry = self._make_entry()
        # _run_build composes config_path = model_dir / "build_config.json"
        # internally; pre-create it so the post-config glob fallback resolves
        # to a single sub-config and the build loop runs once.
        config_path = tmp_path / "build_config.json"
        config_path.write_text("{}")

        captured_args: list[list[str]] = []

        def fake_subprocess(args, _timeout):
            captured_args.append(list(args))
            if "config" in args:
                return self._make_config_proc(config_path)
            return self._make_build_proc()

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            run_eval._run_build(
                entry,
                "npu",
                None,
                300,
                tmp_path,
                ep=ep,
            )
        return captured_args

    def test_vitisai_injects_no_quant_into_both_config_and_build(self, run_eval, tmp_path):
        calls = self._invoke(run_eval, "vitisai", tmp_path)
        config_call = next(args for args in calls if "config" in args)
        build_call = next(args for args in calls if "build" in args)
        assert "--no-quant" in config_call
        assert "--no-quant" in build_call

    def test_other_ep_omits_no_quant(self, run_eval, tmp_path):
        calls = self._invoke(run_eval, "dml", tmp_path)
        assert all("--no-quant" not in args for args in calls)


class TestRunBuildConfigOverwrite:
    """``_run_build`` must pass ``--overwrite`` to ``winml config`` so a re-run
    replaces its own prior ``build_config.json`` instead of aborting.

    Regression guard: the harness owns build_config.json and re-runs it (plain
    re-run into an existing output dir, or ``--continue`` / ``--retry-failed``).
    Without ``--overwrite`` winml config's ``guard_output()`` exits with
    "... already exists", and the runner records the whole job as
    build_failed even though the model itself is fine.
    """

    @staticmethod
    def _make_entry():
        entry = MagicMock()
        entry.hf_id = "AdamCodd/vit-base-nsfw-detector"
        entry.task = "image-classification"
        entry.perf_args = []
        return entry

    def test_config_call_includes_overwrite(self, run_eval, tmp_path):
        entry = self._make_entry()
        # A stale config from a prior run is exactly what used to trigger the
        # "already exists" abort; it must not change the emitted command.
        (tmp_path / "build_config.json").write_text("{}", encoding="utf-8")

        captured: list[list[str]] = []

        def fake_subprocess(args, _timeout):
            captured.append(list(args))
            stdout = "" if "config" in args else "Build cache: model.onnx"
            return {
                "exit_code": 0,
                "stdout": stdout,
                "stderr": "",
                "elapsed": 0.1,
                "command": " ".join(args),
            }

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            run_eval._run_build(entry, "cpu", None, 300, tmp_path, ep="cpu")

        config_call = next(args for args in captured if "config" in args)
        idx = config_call.index("-o")
        # Layout is ["-o", <path>, "--overwrite"]; assert the flag is present
        # and clobbers this specific config path.
        assert config_call[idx + 2] == "--overwrite", config_call


class TestRunBuildPrecisionForwarding:
    """``_run_build`` must forward ``--precision`` to both ``winml config`` and
    ``winml build``.

    Regression guard: since the harness always passes ``--device``,
    ``winml build -c`` re-resolves quant from device+precision and overwrites
    the config's quant. Omitting ``--precision`` let it revert to the auto
    default (npu → w8a16), so w8a8 and w8a16 fallback jobs collided on one
    cached artifact.
    """

    @staticmethod
    def _make_entry():
        entry = MagicMock()
        entry.hf_id = "google-bert/bert-base-uncased"
        entry.task = "text-classification"
        entry.perf_args = []
        return entry

    def _invoke(self, run_eval, precision, tmp_path, ep=None):
        entry = self._make_entry()
        (tmp_path / "build_config.json").write_text("{}", encoding="utf-8")
        captured: list[list[str]] = []

        def fake_subprocess(args, _timeout):
            captured.append(list(args))
            stdout = "" if "config" in args else "Build cache: model.onnx"
            return {
                "exit_code": 0,
                "stdout": stdout,
                "stderr": "",
                "elapsed": 0.1,
                "command": " ".join(args),
            }

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            run_eval._run_build(entry, "npu", precision, 300, tmp_path, ep=ep)
        return captured

    def test_precision_forwarded_to_both_config_and_build(self, run_eval, tmp_path):
        calls = self._invoke(run_eval, "w8a8", tmp_path)
        config_call = next(args for args in calls if "config" in args)
        build_call = next(args for args in calls if "build" in args)
        for call in (config_call, build_call):
            assert "--precision" in call, call
            assert call[call.index("--precision") + 1] == "w8a8", call

    def test_distinct_precisions_forwarded_distinctly(self, run_eval, tmp_path):
        build_a = next(a for a in self._invoke(run_eval, "w8a8", tmp_path) if "build" in a)
        build_b = next(a for a in self._invoke(run_eval, "w8a16", tmp_path) if "build" in a)
        assert build_a[build_a.index("--precision") + 1] == "w8a8", build_a
        assert build_b[build_b.index("--precision") + 1] == "w8a16", build_b

    def test_precision_omitted_from_build_when_none(self, run_eval, tmp_path):
        build_call = next(a for a in self._invoke(run_eval, None, tmp_path) if "build" in a)
        assert "--precision" not in build_call, build_call


class TestPrecisionFromBuildConfig:
    """``_precision_from_build_config`` reads back what ``winml config`` resolved."""

    def _write(self, tmp_path, cfg):
        path = tmp_path / "build_config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    def test_missing_quant_section_is_none(self, run_eval, tmp_path):
        # Nothing was requested, so nothing is claimed: the config is reported
        # verbatim rather than inferred as fp32 (the graph's own dtype is not
        # something the config states).
        assert run_eval._precision_from_build_config(self._write(tmp_path, {})) is None
        assert run_eval._precision_from_build_config(self._write(tmp_path, {"quant": None})) is None

    @pytest.mark.parametrize(
        ("weight_type", "activation_type", "expected"),
        [
            ("uint8", "uint16", "w8a16"),
            ("uint8", "uint8", "w8a8"),
            ("int8", "int16", "w8a16"),
        ],
    )
    def test_qdq_types_map_to_precision(
        self, run_eval, tmp_path, weight_type, activation_type, expected
    ):
        cfg = {
            "quant": {
                "mode": "qdq",
                "weight_type": weight_type,
                "activation_type": activation_type,
            }
        }
        assert run_eval._precision_from_build_config(self._write(tmp_path, cfg)) == expected

    def test_fp16_mode(self, run_eval, tmp_path):
        cfg = {"quant": {"mode": "fp16", "weight_type": None, "activation_type": None}}
        assert run_eval._precision_from_build_config(self._write(tmp_path, cfg)) == "fp16"

    def test_rtn_mode_uses_bits(self, run_eval, tmp_path):
        cfg = {"quant": {"mode": "rtn", "rtn_bits": 4}}
        assert run_eval._precision_from_build_config(self._write(tmp_path, cfg)) == "int4"

    def test_unrecognised_quant_shape_is_none(self, run_eval, tmp_path):
        cfg = {"quant": {"mode": "qdq", "weight_type": "float8", "activation_type": None}}
        assert run_eval._precision_from_build_config(self._write(tmp_path, cfg)) is None

    def test_unreadable_config_is_none(self, run_eval, tmp_path):
        missing = tmp_path / "nope.json"
        assert run_eval._precision_from_build_config(missing) is None
        broken = tmp_path / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        assert run_eval._precision_from_build_config(broken) is None


class TestRunBuildReportsEffectivePrecision:
    """``_run_build`` reports the precision the build actually applied.

    A fallback job may pin no precision (CPU/GPU, or ``--device auto``), yet
    ``winml config`` still resolves ``auto`` to a device default -- w8a16 on NPU.
    Returning None there let the recorded result claim "no precision", which the
    downstream reports render as an unquantized run.
    """

    @staticmethod
    def _make_entry():
        entry = MagicMock()
        entry.hf_id = "google-bert/bert-base-uncased"
        entry.task = "text-classification"
        entry.perf_args = []
        return entry

    def _invoke(self, run_eval, tmp_path, precision, quant):
        def fake_subprocess(args, _timeout):
            if "config" in args:
                (tmp_path / "build_config.json").write_text(
                    json.dumps({"quant": quant}), encoding="utf-8"
                )
                stdout = ""
            else:
                stdout = "Build cache: model.onnx"
            return {
                "exit_code": 0,
                "stdout": stdout,
                "stderr": "",
                "elapsed": 0.1,
                "command": " ".join(args),
            }

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            return run_eval._run_build(
                self._make_entry(), "npu", precision, 300, tmp_path, ep="qnn"
            )

    def test_pinned_precision_is_reported(self, run_eval, tmp_path):
        quant = {"mode": "qdq", "weight_type": "uint8", "activation_type": "uint8"}
        result = self._invoke(run_eval, tmp_path, "w8a8", quant)
        assert result["precision"] == "w8a8"

    def test_auto_resolved_precision_is_read_from_config(self, run_eval, tmp_path):
        quant = {"mode": "qdq", "weight_type": "uint8", "activation_type": "uint16"}
        result = self._invoke(run_eval, tmp_path, None, quant)
        assert result["precision"] == "w8a16"

    def test_unquantized_config_reports_nothing(self, run_eval, tmp_path):
        result = self._invoke(run_eval, tmp_path, None, None)
        assert result["precision"] is None


class TestBuildForJobPrecision:
    """``_build_for_job`` reports the precision the build applied, not the declared one.

    A skip-quant EP (VitisAI) is built with ``--no-quant`` and ``_resolve_precision``
    drops even an explicit per-model precision, so the job must not report that
    ignored value -- stamping it would publish an unquantized artifact under a
    quantized label.
    """

    def test_skip_quant_ep_drops_explicit_entry_precision(self, run_eval, tmp_path):
        entry = _entry("some/model", "text-classification")
        entry.precision = "w8a16"
        job = run_eval.EvalJob(entry, None)
        assert job.precision == "w8a16"  # declared: still drives the dir slug

        args = argparse.Namespace(ep="vitisai", device="npu", timeout=300)
        captured: list[list[str]] = []

        def fake_subprocess(cmd, _timeout):
            captured.append(list(cmd))
            if "config" in cmd:
                # --no-quant makes winml config emit a config with no quant stage.
                (tmp_path / "build_config.json").write_text(
                    json.dumps({"quant": None}), encoding="utf-8"
                )
                stdout = ""
            else:
                stdout = "Build cache: model.onnx"
            return {
                "exit_code": 0,
                "stdout": stdout,
                "stderr": "",
                "elapsed": 0.1,
                "command": " ".join(cmd),
            }

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "m.onnx")),
        ):
            build_result, _meta, _trust = run_eval._build_for_job(job, args, tmp_path)

        assert all("--no-quant" in cmd for cmd in captured)
        assert all("--precision" not in cmd for cmd in captured)
        assert build_result["precision"] is None

    @pytest.mark.parametrize("precision", [None, "fp16", "fp32", "w8a16", "w8a8"])
    @pytest.mark.parametrize("ep", ["qnn", "vitisai"])
    def test_release_fallback_keeps_requested_precision(self, run_eval, tmp_path, precision, ep):
        entry = _entry("release-test/model", "text-classification")
        entry.precision = precision
        job = run_eval.EvalJob(entry, None, precision_locked=True)
        args = argparse.Namespace(ep=ep, device="npu", timeout=300)
        captured = []

        def fake_subprocess(command, timeout):
            captured.append(command)
            if "config" in command:
                (tmp_path / "build_config.json").write_text(
                    json.dumps({"quant": None}), encoding="utf-8"
                )
            return {
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "elapsed": 0.1,
                "command": " ".join(command),
            }

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            result, _, _ = run_eval._build_for_job(job, args, tmp_path)

        assert len(captured) == 2
        for command in captured:
            if precision is None:
                assert "--precision" not in command
            else:
                assert command[command.index("--precision") + 1] == precision
                assert "--no-quant" not in command
        assert result["precision"] == precision

    def test_release_default_preserves_case_when_config_resolves_precision(
        self, run_eval, tmp_path
    ):
        from winml.modelkit.config import resolve_quant_compile_config

        entry = _entry("release-test/default", "question-answering")
        job = run_eval.EvalJob(entry, None, precision_locked=True)
        args = argparse.Namespace(ep="qnn", device="npu", timeout=300)
        quant_config, _ = resolve_quant_compile_config(
            device=args.device, precision="auto", ep=args.ep
        )
        assert quant_config is not None
        config_path = tmp_path / "build_config.json"
        commands = []

        def fake_subprocess(command, timeout):
            commands.append(command)
            if "config" in command:
                config_path.write_text(
                    json.dumps({"quant": quant_config.to_dict()}), encoding="utf-8"
                )
            return {"exit_code": 0, "stdout": "", "stderr": ""}

        with (
            patch.object(run_eval, "_run_subprocess", side_effect=fake_subprocess),
            patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
        ):
            result, _, _ = run_eval._build_for_job(job, args, tmp_path)

        assert result["success"] is True
        assert result["precision"] is not None
        assert result["precision"] == run_eval._precision_from_build_config(config_path)
        assert job.precision is None
        assert all("--precision" not in command for command in commands)

    def test_release_rejects_inconsistent_precision_metadata(self, run_eval, tmp_path):
        entry = _entry("release-test/model", "text-classification")
        entry.precision = "fp16"
        job = run_eval.EvalJob(entry, None, precision_locked=True)
        args = argparse.Namespace(ep="openvino", device="gpu", timeout=300)
        with (
            patch.object(
                run_eval, "_run_build", return_value={"success": True, "precision": "fp32"}
            ),
            pytest.raises(ValueError, match="precision mismatch"),
        ):
            run_eval._build_for_job(job, args, tmp_path)


class TestMergeBackfillResult:
    """``_merge_backfill_result`` splices accuracy into an existing result.

    The backfill rebuilds the model, so the rebuild's precision is authoritative
    for the merged result -- including when it is None.
    """

    @staticmethod
    def _existing(**extra):
        return {
            "model": "some/model",
            "perf": {"passed": True, "elapsed": 3.5},
            "accuracy": None,
            "eval_types_run": ["perf"],
            **extra,
        }

    def test_stale_precision_cleared_when_rebuild_reports_none(self, run_eval):
        # A perf-only result written before this fix (VitisAI + declared w8a16)
        # must not keep claiming that precision once the rebuild -- which runs
        # with --no-quant -- reports none.
        existing = self._existing(precision="w8a16")
        merged = run_eval._merge_backfill_result(existing, {"metrics": {}}, None)
        assert "precision" not in merged

    def test_rebuild_precision_replaces_recorded_value(self, run_eval):
        existing = self._existing(precision="w8a16")
        merged = run_eval._merge_backfill_result(existing, {"metrics": {}}, "w8a8")
        assert merged["precision"] == "w8a8"

    def test_perf_preserved_and_accuracy_spliced(self, run_eval):
        existing = self._existing()
        accuracy = {"metrics": {"top1_accuracy": 1.0}}
        merged = run_eval._merge_backfill_result(existing, accuracy, "fp16")
        assert merged["perf"] == existing["perf"]
        assert merged["accuracy"] is accuracy
        assert merged["eval_types_run"] == ["perf", "accuracy"]
        assert existing["accuracy"] is None  # input not mutated

    def test_accuracy_eval_type_not_duplicated(self, run_eval):
        existing = self._existing(eval_types_run=["perf", "accuracy"])
        merged = run_eval._merge_backfill_result(existing, {"metrics": {}}, None)
        assert merged["eval_types_run"] == ["perf", "accuracy"]


class TestFeedVersionForCombo:
    """``_feed_version_for`` embeds the EP/device combo after the run-stamp."""

    @staticmethod
    def _entry(hf_id="microsoft/resnet-50", task="image-classification"):
        entry = MagicMock()
        entry.hf_id = hf_id
        entry.task = task
        return entry

    def test_combo_label_slugified_after_run_stamp(self, run_eval):
        version = run_eval._feed_version_for(self._entry(), "20260609", "qnn_npu")
        assert version == "0.0.0-20260609-qnn-npu-microsoft-resnet-50-image-classification"

    def test_distinct_combos_yield_distinct_versions(self, run_eval):
        entry = self._entry()
        v1 = run_eval._feed_version_for(entry, "20260609", "qnn_npu")
        v2 = run_eval._feed_version_for(entry, "20260609", "ov_cpu")
        assert v1 != v2
        assert "-qnn-npu-" in v1
        assert "-ov-cpu-" in v2

    def test_task_omitted_when_absent(self, run_eval):
        version = run_eval._feed_version_for(self._entry(task=""), "20260609", "qnn_npu")
        assert version == "0.0.0-20260609-qnn-npu-microsoft-resnet-50"


class TestResultsIO:
    """``_load_results`` / ``_write_results`` round-trip and tolerate junk."""

    def test_round_trip(self, run_eval, tmp_path):
        path = tmp_path / "build_only_results.json"
        data = {"0.0.0-x": {"build_status": "ok", "upload_status": "uploaded"}}
        run_eval._write_results(path, data)
        assert run_eval._load_results(path) == data

    def test_missing_file_returns_empty(self, run_eval, tmp_path):
        assert run_eval._load_results(tmp_path / "nope.json") == {}

    def test_corrupt_file_returns_empty(self, run_eval, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        assert run_eval._load_results(path) == {}


class TestIsAzUnavailable:
    """A bare timeout is NOT az-unavailable; auth markers and a missing CLI are."""

    def test_pure_timeout_is_not_unavailable(self, run_eval):
        proc = {"exit_code": -1, "timeout": True, "stdout": "", "stderr": ""}
        assert run_eval._is_az_unavailable(proc) is False

    def test_missing_cli_is_unavailable(self, run_eval):
        proc = {"exit_code": 127, "timeout": False, "stdout": "", "stderr": ""}
        assert run_eval._is_az_unavailable(proc) is True

    @pytest.mark.parametrize(
        "blob",
        ["Please run 'az login'", "Not logged in", "AADSTS700082: token has expired"],
    )
    def test_auth_markers_are_unavailable(self, run_eval, blob):
        proc = {"exit_code": 1, "timeout": False, "stdout": "", "stderr": blob}
        assert run_eval._is_az_unavailable(proc) is True

    def test_invalid_grant_is_unavailable(self, run_eval):
        # invalid_grant is the OAuth2 code Azure AD uses for an expired/revoked
        # refresh token (chosen over the broad 'refresh token' substring).
        proc = {
            "exit_code": 1,
            "timeout": False,
            "stdout": "",
            "stderr": "OAuth error: invalid_grant - token revoked",
        }
        assert run_eval._is_az_unavailable(proc) is True

    def test_informational_refresh_token_is_not_unavailable(self, run_eval):
        # A bare informational MSAL progress line must NOT trigger an abort now
        # that the broad 'refresh token' marker has been narrowed.
        proc = {
            "exit_code": 1,
            "timeout": False,
            "stdout": "Refreshing token for scope https://example",
            "stderr": "",
        }
        assert run_eval._is_az_unavailable(proc) is False


class TestClassifyUpload:
    """``_classify_upload`` maps an ``az`` publish result to an upload status."""

    @staticmethod
    def _args(upload_skip_existing=False):
        return argparse.Namespace(upload_skip_existing=upload_skip_existing)

    def test_success(self, run_eval):
        up = {"exit_code": 0, "timeout": False, "stdout": "", "stderr": ""}
        assert run_eval._classify_upload(up, self._args()) == "uploaded"

    def test_conflict_with_skip_existing(self, run_eval):
        up = {"exit_code": 1, "timeout": False, "stdout": "", "stderr": "PackageVersionExists"}
        assert (
            run_eval._classify_upload(up, self._args(upload_skip_existing=True)) == "exists-skipped"
        )

    def test_conflict_without_skip_existing_is_failed(self, run_eval):
        up = {"exit_code": 1, "timeout": False, "stdout": "", "stderr": "PackageVersionExists"}
        assert run_eval._classify_upload(up, self._args(upload_skip_existing=False)) == "failed"

    def test_auth_is_abort(self, run_eval):
        up = {"exit_code": 1, "timeout": False, "stdout": "", "stderr": "Please run 'az login'"}
        assert run_eval._classify_upload(up, self._args()) == "auth-abort"

    def test_missing_cli_is_abort(self, run_eval):
        up = {"exit_code": 127, "timeout": False, "stdout": "", "stderr": "az not found"}
        assert run_eval._classify_upload(up, self._args()) == "auth-abort"

    def test_timeout(self, run_eval):
        up = {"exit_code": -1, "timeout": True, "stdout": "", "stderr": ""}
        assert run_eval._classify_upload(up, self._args()) == "timeout"

    def test_plain_failure(self, run_eval):
        up = {"exit_code": 1, "timeout": False, "stdout": "", "stderr": "500 server error"}
        assert run_eval._classify_upload(up, self._args()) == "failed"


class TestRunBuildOnlyUploadCleanup:
    """Per-combo upload bounds disk: every outcome cleans up locally + is recorded.

    Exercises the pinned single-combo path (``--ep qnn --device npu``) with
    ``_run_build`` and ``_upload_model_dir`` mocked, asserting the per-combo dir is
    removed and the right status lands in ``build_only_results.json``.
    """

    HF_ID = "microsoft/resnet-50"
    TASK = "image-classification"

    @classmethod
    def _entry(cls):
        entry = MagicMock()
        entry.hf_id = cls.HF_ID
        entry.task = cls.TASK
        entry.priority = "P0"
        entry.group = "vision"
        entry.precision = None
        return entry

    @staticmethod
    def _args(tmp_path, **overrides):
        args = argparse.Namespace(
            output_dir=tmp_path,
            ep="qnn",
            device="npu",
            upload=True,
            continue_run=False,
            keep_local=False,
            upload_skip_existing=False,
            timeout=300,
            verbose=False,
            clean_cache=False,
            run_stamp="20260609",
            feed="Modelkit",
            feed_org="https://dev.azure.com/microsoft",
            feed_project="windows.ai.toolkit",
            package_name="winml-cli-models",
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    @staticmethod
    def _build(success: bool):
        """Fake ``_run_build`` that materialises the combo dir on disk."""

        def _fake(entry, device, precision, timeout, build_dir, ep=None, build_only=False):
            build_dir = Path(build_dir)
            build_dir.mkdir(parents=True, exist_ok=True)
            (build_dir / "quantized.onnx").write_text("x", encoding="utf-8")
            return {
                "success": success,
                "onnx_paths": {"": str(build_dir)} if success else {},
                "stage": "complete" if success else "build",
                "proc": {
                    "exit_code": 0 if success else 1,
                    "stdout": "",
                    "stderr": "" if success else "boom",
                    "timeout": False,
                },
            }

        return _fake

    def _run(self, run_eval, args, build_side_effect, upload_proc):
        with (
            patch.object(run_eval, "save_environment_info"),
            patch.object(run_eval, "_ensure_feed_ready", return_value=None),
            patch.object(run_eval, "_run_build", side_effect=build_side_effect),
            patch.object(run_eval, "_upload_model_dir", return_value=upload_proc),
        ):
            run_eval._run_build_only([self._entry()], args)

    def _model_dir(self, run_eval, tmp_path):
        return run_eval.model_result_dir(tmp_path, self.HF_ID, self.TASK)

    def _record(self, tmp_path):
        results = json.loads((tmp_path / "build_only_results.json").read_text(encoding="utf-8"))
        assert len(results) == 1
        return next(iter(results.values()))

    def test_upload_ok_removes_local_and_records(self, run_eval, tmp_path):
        up = {"exit_code": 0, "stdout": "", "stderr": "", "timeout": False}
        self._run(run_eval, self._args(tmp_path), self._build(True), up)
        assert not self._model_dir(run_eval, tmp_path).exists()
        rec = self._record(tmp_path)
        assert rec["build_status"] == "ok"
        assert rec["upload_status"] == "uploaded"

    def test_upload_timeout_cleans_and_continues(self, run_eval, tmp_path):
        # A timed-out upload must NOT raise SystemExit; it cleans up and is recorded.
        up = {"exit_code": -1, "stdout": "", "stderr": "", "timeout": True}
        self._run(run_eval, self._args(tmp_path), self._build(True), up)
        assert not self._model_dir(run_eval, tmp_path).exists()
        assert self._record(tmp_path)["upload_status"] == "timeout"

    def test_build_failure_cleans_and_records(self, run_eval, tmp_path):
        up = {"exit_code": 0, "stdout": "", "stderr": "", "timeout": False}
        self._run(run_eval, self._args(tmp_path), self._build(False), up)
        assert not self._model_dir(run_eval, tmp_path).exists()
        rec = self._record(tmp_path)
        assert rec["build_status"] == "failed"
        assert rec["upload_status"] == "skipped"

    def test_auth_failure_aborts_after_cleanup(self, run_eval, tmp_path):
        up = {"exit_code": 1, "stdout": "", "stderr": "Please run 'az login'", "timeout": False}
        with pytest.raises(SystemExit):
            self._run(run_eval, self._args(tmp_path), self._build(True), up)
        assert not self._model_dir(run_eval, tmp_path).exists()
        assert self._record(tmp_path)["upload_status"] == "failed"

    def test_keep_local_preserves_dir(self, run_eval, tmp_path):
        up = {"exit_code": 0, "stdout": "", "stderr": "", "timeout": False}
        self._run(run_eval, self._args(tmp_path, keep_local=True), self._build(True), up)
        assert self._model_dir(run_eval, tmp_path).exists()
        assert self._record(tmp_path)["upload_status"] == "uploaded"


class TestFetchFeedVersions:
    """`_fetch_feed_versions`: resolve the package, then list its versions.

    A package missing from the (possibly paginated) listing returns ``None`` --
    not an empty set -- so --continue takes the explicit fallback instead of
    silently rebuilding the whole batch.
    """

    @staticmethod
    def _args():
        return argparse.Namespace(
            feed_org="https://dev.azure.com/microsoft",
            feed_project="windows.ai.toolkit",
            feed="Modelkit",
            package_name="winml-cli-models",
        )

    @staticmethod
    def _ok(stdout):
        return {"exit_code": 0, "stdout": stdout, "stderr": "", "timeout": False}

    def test_package_not_found_returns_none(self, run_eval):
        listing = json.dumps({"value": [{"name": "other-pkg", "protocolType": "upack", "id": "x"}]})

        def fake_az(az_args, _timeout=180):
            return self._ok(listing)

        with patch.object(run_eval, "_run_az", side_effect=fake_az):
            assert run_eval._fetch_feed_versions(self._args(), "20260609") is None

    def test_returns_versions_matching_run_stamp(self, run_eval):
        listing = json.dumps(
            {"value": [{"name": "winml-cli-models", "protocolType": "upack", "id": "PKG"}]}
        )
        versions = json.dumps(
            {
                "value": [
                    {"version": "0.0.0-20260609-qnn-npu-m"},
                    {"version": "0.0.0-20260609-ov-cpu-m"},
                    {"version": "0.0.0-20251231-qnn-npu-m"},
                ]
            }
        )

        def fake_az(az_args, _timeout=180):
            return self._ok(versions if "/versions" in az_args[-1] else listing)

        with patch.object(run_eval, "_run_az", side_effect=fake_az):
            result = run_eval._fetch_feed_versions(self._args(), "20260609")
        assert result == {"0.0.0-20260609-qnn-npu-m", "0.0.0-20260609-ov-cpu-m"}

    def test_query_failure_returns_none(self, run_eval):
        def fake_az(az_args, _timeout=180):
            return {"exit_code": 1, "stdout": "", "stderr": "boom", "timeout": False}

        with patch.object(run_eval, "_run_az", side_effect=fake_az):
            assert run_eval._fetch_feed_versions(self._args(), "20260609") is None


# ---------------------------------------------------------------------------
# Recipe-driven merge: discovery -> jobs -> build -> eval
# ---------------------------------------------------------------------------


def _entry(hf_id="microsoft/resnet-50", task="image-classification"):
    entry = MagicMock()
    entry.hf_id = hf_id
    entry.task = task
    entry.model_type = "vision"
    entry.group = "core"
    entry.priority = "P0"
    entry.precision = None
    entry.perf_args = []
    entry.eval_args = []
    return entry


def _perf_result(mean=1.25):
    return {
        "schema_version": 2,
        "benchmark_info": {"runtime": "winml-ort", "model_id": "model.onnx"},
        "model_info": {"input_names": ["input"], "output_names": ["output"]},
        "latency_ms": {
            "mean": mean,
            "min": 1.0,
            "max": 1.5,
            "p50": 1.2,
            "p90": 1.4,
            "p95": 1.5,
            "p99": 1.5,
            "std": 0.1,
            "warmup_mean": 1.3,
        },
        "throughput": {"samples_per_sec": 800.0, "batches_per_sec": 800.0},
        "raw_samples_ms": [1.0, 1.5],
    }


def _composite_perf_result():
    return {
        "model_id": "composite",
        "task": "zero-shot-image-classification",
        "component_count": 2,
        "components": {
            "text_model": _perf_result(1.0),
            "vision_model": _perf_result(2.0),
        },
    }


class TestRunModelStructuredPerfResult:
    def test_single_model_uses_and_loads_json_output(self, run_eval, tmp_path):
        perf_result = _perf_result()

        def fake_run(args, timeout):
            output_path = Path(args[args.index("--output") + 1])
            output_path.write_text(json.dumps(perf_result), encoding="utf-8")
            assert args[-1] == "--overwrite"
            assert timeout == 300
            return {
                "stdout": "Performance Benchmark Results",
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf",
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=fake_run):
            proc = run_eval.run_model(
                _entry(),
                "cpu",
                300,
                {"": "model.onnx"},
                model_dir=tmp_path,
            )

        assert proc["result"] == perf_result

    def test_composite_model_preserves_results_by_label(self, run_eval, tmp_path):
        perf_results = iter(
            [
                _perf_result(1.0),
                _perf_result(2.0),
            ]
        )

        def fake_run(args, timeout):
            output_path = Path(args[args.index("--output") + 1])
            output_path.write_text(json.dumps(next(perf_results)), encoding="utf-8")
            return {
                "stdout": "Performance Benchmark Results",
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf",
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=fake_run):
            proc = run_eval.run_model(
                _entry(),
                "cpu",
                300,
                {"encoder": "encoder.onnx", "decoder": "decoder.onnx"},
                model_dir=tmp_path,
            )

        assert proc["result"] == {"encoder": _perf_result(1.0), "decoder": _perf_result(2.0)}

    def test_native_composite_result_is_accepted(self, run_eval, tmp_path):
        perf_result = _composite_perf_result()

        def fake_run(args, timeout):
            output_path = Path(args[args.index("--output") + 1])
            output_path.write_text(json.dumps(perf_result), encoding="utf-8")
            return {
                "stdout": "Performance Benchmark Results",
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf",
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=fake_run):
            proc = run_eval.run_model(_entry(), "cpu", 300, model_dir=tmp_path)

        assert proc["exit_code"] == 0
        assert proc["result"] == perf_result

    @pytest.mark.parametrize(
        "perf_result",
        [
            {},
            {"latency_ms": []},
            {**_perf_result(), "latency_ms": {**_perf_result()["latency_ms"], "mean": "1.25"}},
            {**_composite_perf_result(), "component_count": 3},
            {
                **_composite_perf_result(),
                "components": {
                    **_composite_perf_result()["components"],
                    "text_model": {
                        **_perf_result(),
                        "throughput": {
                            "samples_per_sec": "800",
                            "batches_per_sec": 800.0,
                        },
                    },
                },
            },
        ],
    )
    def test_malformed_structured_output_fails_perf(self, run_eval, tmp_path, perf_result):
        def fake_run(args, timeout):
            output_path = Path(args[args.index("--output") + 1])
            output_path.write_text(json.dumps(perf_result), encoding="utf-8")
            return {
                "stdout": "Performance Benchmark Results",
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf",
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=fake_run):
            proc = run_eval.run_model(
                _entry(),
                "cpu",
                300,
                {"": "model.onnx"},
                model_dir=tmp_path,
            )

        assert proc["exit_code"] == 1
        assert proc["result"] is None
        assert "Invalid structured winml perf output" in proc["stderr"]

    def test_perf_result_with_embedded_op_trace_is_copied_before_cleanup(self, run_eval, tmp_path):
        trace_result = {"status": "ok", "operators": []}
        perf_result = {
            **_perf_result(),
            "hw_monitor": {"ep_proof": trace_result},
        }

        def fake_run(args, timeout):
            output_path = Path(args[args.index("--output") + 1])
            output_path.write_text(json.dumps(perf_result), encoding="utf-8")
            return {
                "stdout": "",
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf",
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=fake_run):
            run_eval.run_model(
                _entry(),
                "cpu",
                300,
                {"": "model.onnx"},
                op_tracing="basic",
                model_dir=tmp_path,
            )

        assert json.loads((tmp_path / "op_trace.json").read_text(encoding="utf-8")) == perf_result

    def test_missing_structured_output_fails_perf(self, run_eval, tmp_path):
        proc_result = {
            "stdout": "Performance Benchmark Results",
            "stderr": "",
            "exit_code": 0,
            "elapsed": 1.0,
            "timeout": False,
            "command": "winml perf",
        }

        with patch.object(run_eval, "_run_subprocess", return_value=proc_result):
            proc = run_eval.run_model(
                _entry(),
                "cpu",
                300,
                {"": "model.onnx"},
                model_dir=tmp_path,
            )

        assert proc["exit_code"] == 1
        assert proc["result"] is None
        assert proc["error_summary"] == "exit code 1"
        assert "Failed to load structured winml perf output" in proc["stderr"]

    def test_eval_result_contains_structured_perf_result(self, run_eval):
        perf_result = _perf_result()
        result = run_eval.build_eval_result(
            _entry(),
            {
                "stdout": json.dumps(perf_result),
                "stderr": "",
                "exit_code": 0,
                "elapsed": 1.0,
                "timeout": False,
                "command": "winml perf --output result.json",
                "result": perf_result,
            },
            "cpu",
            ["perf"],
        )

        assert result["perf"]["result"] == perf_result


class TestModelResultDirPrecision:
    """``model_result_dir`` folds precision into the slug for recipe variants."""

    def test_without_precision(self, run_eval, tmp_path):
        d = run_eval.model_result_dir(tmp_path, "microsoft/resnet-50", "image-classification")
        assert d.name == "microsoft__resnet-50__image-classification"

    def test_with_precision(self, run_eval, tmp_path):
        d = run_eval.model_result_dir(
            tmp_path, "microsoft/resnet-50", "image-classification", "w8a16"
        )
        assert d.name == "microsoft__resnet-50__image-classification__w8a16"


class TestAccuracyStatus:
    """``accuracy_status`` is a coarse, baseline-free status."""

    def test_not_run(self, run_eval):
        assert run_eval.accuracy_status(None) == "NOT_RUN"

    def test_skipped(self, run_eval):
        acc = {"skipped": True, "skip_reason": "perf_failed"}
        assert run_eval.accuracy_status(acc) == "SKIPPED"

    def test_pass(self, run_eval):
        assert run_eval.accuracy_status({"winml_eval_status": "PASS"}) == "PASS"

    def test_fail(self, run_eval):
        assert run_eval.accuracy_status({"winml_eval_status": "FAIL"}) == "FAIL"


class TestRecipeConfigHelpers:
    """Eval-section detection, meta-config pick, and trust-remote-code gate."""

    def _write(self, path: Path, payload: dict):
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_has_eval_section(self, run_eval, tmp_path):
        cfg = tmp_path / "a.json"
        self._write(cfg, {"eval": {"task": "x"}})
        assert run_eval._config_has_eval_section(cfg) is True

    def test_missing_eval_section(self, run_eval, tmp_path):
        cfg = tmp_path / "b.json"
        self._write(cfg, {"loader": {"task": "x"}})
        assert run_eval._config_has_eval_section(cfg) is False

    def test_meta_config_picks_eval_component(self, run_eval, tmp_path):
        # Composite: only the decoder config carries the eval section.
        model_dir = tmp_path / "microsoft_trocr-base-printed"
        model_dir.mkdir()
        enc = model_dir / "image-to-text_fp16_config_encoder.json"
        dec = model_dir / "image-to-text_fp16_config_decoder.json"
        self._write(enc, {"loader": {"task": "image-to-text"}})
        self._write(dec, {"eval": {"task": "image-to-text", "dataset": {"path": "x"}}})
        variants = run_eval.discover_recipe_variants(
            tmp_path, "microsoft/trocr-base-printed", "image-to-text"
        )
        assert len(variants) == 1
        assert run_eval._recipe_meta_config(variants[0]) == dec

    def test_needs_trust_remote_code(self, run_eval, tmp_path):
        cfg = tmp_path / "c.json"
        self._write(cfg, {"eval": {"dataset": {"path": "x", "build_script": "build.py"}}})
        assert run_eval._needs_trust_remote_code(cfg) is True

    def test_no_trust_without_build_script(self, run_eval, tmp_path):
        cfg = tmp_path / "d.json"
        self._write(cfg, {"eval": {"dataset": {"path": "x"}}})
        assert run_eval._needs_trust_remote_code(cfg) is False
        assert run_eval._needs_trust_remote_code(None) is False


class TestBuildJobs:
    """``_build_jobs`` uses recipes on every device but drops quantized variants
    off-NPU.
    """

    def _make_single_recipe(self, recipes_dir: Path, slug: str, task: str, precisions: list[str]):
        model_dir = recipes_dir / slug
        model_dir.mkdir(parents=True)
        for prec in precisions:
            (model_dir / f"{task}_{prec}_config.json").write_text(
                json.dumps({"eval": {"task": task, "dataset": {"path": "x"}}}), encoding="utf-8"
            )

    @pytest.mark.parametrize("precision", [None, "fp16", "fp32", "w8a16", "w8a8"])
    @pytest.mark.parametrize(
        "device,ep", [("gpu", "qnn"), ("cpu", "mlas"), ("npu", "vitisai"), ("npu", "qnn")]
    )
    def test_release_runs_only_one_selected_recipe(self, run_eval, tmp_path, precision, device, ep):
        entry = _entry("release-test/model", "text-classification")
        entry.precision = precision
        self._make_single_recipe(
            tmp_path, "release-test_model", entry.task, ["fp16", "fp32", "w8a16", "w8a8"]
        )
        jobs = run_eval._build_jobs([entry], tmp_path, device, ep=ep, release=True)
        assert len(jobs) == 1
        assert jobs[0].precision == precision
        assert jobs[0].precision_locked is True
        if precision is None:
            assert jobs[0].variant is None
        else:
            assert jobs[0].variant.precision == precision

    @pytest.mark.parametrize("precision", [None, "fp32", "w8a8"])
    def test_release_missing_recipe_does_not_expand_or_substitute(
        self, run_eval, tmp_path, precision
    ):
        entry = _entry("release-test/model", "text-classification")
        entry.precision = precision
        self._make_single_recipe(tmp_path, "release-test_model", entry.task, ["fp16", "w8a16"])
        jobs = run_eval._build_jobs([entry], tmp_path, "npu", ep="qnn", release=True)
        assert len(jobs) == 1
        assert jobs[0].precision == precision
        assert jobs[0].variant is None

    def test_release_without_recipes_still_honors_precision(self, run_eval):
        entry = _entry("release-test/model", "text-classification")
        entry.precision = "w8a8"
        jobs = run_eval._build_jobs([entry], None, "gpu", ep="qnn", release=True)
        assert len(jobs) == 1
        assert jobs[0].precision == entry.precision
        assert jobs[0].precision_locked is True

    def test_npu_recipe_expands_to_one_job_per_precision(self, run_eval, tmp_path):
        self._make_single_recipe(
            tmp_path, "microsoft_resnet-50", "image-classification", ["fp16", "w8a16"]
        )
        entry = _entry()
        jobs = run_eval._build_jobs([entry], tmp_path, "npu")
        assert [j.precision for j in jobs] == ["fp16", "w8a16"]
        assert all(j.entry is entry for j in jobs)

    def test_non_npu_keeps_only_non_quantized_variants(self, run_eval, tmp_path):
        # A recipe with fp16 + w8a16: off-NPU keeps fp16 (for its eval config)
        # and drops the quantized w8a16 variant.
        self._make_single_recipe(
            tmp_path, "microsoft_resnet-50", "image-classification", ["fp16", "w8a16"]
        )
        entry = _entry()
        for device in ("cpu", "gpu", "auto"):
            jobs = run_eval._build_jobs([entry], tmp_path, device)
            assert [j.precision for j in jobs] == ["fp16"]
            assert jobs[0].variant is not None
            assert all(j.entry is entry for j in jobs)

    def test_non_npu_recipe_only_quantized_falls_back(self, run_eval, tmp_path):
        # A recipe with no non-quantized variant leaves nothing to run off-NPU,
        # so the model builds a single winml-config fallback.
        self._make_single_recipe(tmp_path, "microsoft_resnet-50", "image-classification", ["w8a16"])
        entry = _entry()
        jobs = run_eval._build_jobs([entry], tmp_path, "cpu")
        assert len(jobs) == 1
        assert jobs[0].variant is None
        assert jobs[0].precision is None

    def test_npu_no_recipe_expands_to_w8a8_and_w8a16(self, run_eval, tmp_path):
        entry = _entry("some/model", "text-classification")
        jobs = run_eval._build_jobs([entry], tmp_path, "npu")
        assert [j.precision for j in jobs] == ["w8a8", "w8a16"]
        assert all(j.variant is None for j in jobs)
        assert all(j.entry is entry for j in jobs)

    def test_npu_no_recipe_honors_explicit_precision(self, run_eval, tmp_path):
        # An explicit per-model precision suppresses the w8a8+w8a16 expansion;
        # the single fallback job reports that precision so its slug/label match
        # the built artifact.
        entry = _entry("some/model", "text-classification")
        entry.precision = "fp16"
        jobs = run_eval._build_jobs([entry], tmp_path, "npu")
        assert len(jobs) == 1
        assert jobs[0].variant is None
        assert jobs[0].precision == "fp16"

    def test_npu_skip_quant_ep_no_recipe_single_fallback(self, run_eval, tmp_path):
        # A skip-quant EP (VitisAI) builds the model unquantized regardless of
        # precision, so the w8a8+w8a16 expansion is suppressed to avoid two jobs
        # collapsing onto the same unquantized artifact.
        entry = _entry("some/model", "text-classification")
        jobs = run_eval._build_jobs([entry], tmp_path, "npu", ep="vitisai")
        assert len(jobs) == 1
        assert jobs[0].variant is None
        assert jobs[0].precision is None

    def test_npu_skip_quant_ep_drops_quantized_recipe_variants(self, run_eval, tmp_path):
        # A skip-quant EP is evaluated on the unquantized model, so an authored
        # quantized recipe (which bakes its own quant section that --no-quant
        # cannot override) must not be scheduled even on NPU.
        self._make_single_recipe(
            tmp_path, "microsoft_resnet-50", "image-classification", ["fp16", "w8a16"]
        )
        entry = _entry()
        jobs = run_eval._build_jobs([entry], tmp_path, "npu", ep="vitisai")
        assert [j.precision for j in jobs] == ["fp16"]
        assert jobs[0].variant is not None

    def test_npu_skip_quant_ep_recipe_only_quantized_falls_back(self, run_eval, tmp_path):
        # Dropping every quantized variant leaves nothing to build, so the model
        # goes through the single unquantized winml-config fallback.
        self._make_single_recipe(tmp_path, "microsoft_resnet-50", "image-classification", ["w8a16"])
        entry = _entry()
        jobs = run_eval._build_jobs([entry], tmp_path, "npu", ep="vitisai")
        assert len(jobs) == 1
        assert jobs[0].variant is None
        assert jobs[0].precision is None

    def test_non_npu_no_recipe_single_fallback(self, run_eval, tmp_path):
        entry = _entry("some/model", "text-classification")
        jobs = run_eval._build_jobs([entry], tmp_path, "cpu")
        assert len(jobs) == 1
        assert jobs[0].variant is None
        assert jobs[0].precision is None

    def test_npu_recipes_disabled_yields_precision_fallback(self, run_eval, tmp_path):
        self._make_single_recipe(tmp_path, "microsoft_resnet-50", "image-classification", ["fp16"])
        entry = _entry()
        # recipes_dir=None disables recipe discovery entirely; NPU still expands
        # the recipe-less model into the w8a8+w8a16 fallback jobs.
        jobs = run_eval._build_jobs([entry], None, "npu")
        assert [j.precision for j in jobs] == ["w8a8", "w8a16"]
        assert all(j.variant is None for j in jobs)

    def test_non_npu_recipes_disabled_single_fallback(self, run_eval, tmp_path):
        self._make_single_recipe(tmp_path, "microsoft_resnet-50", "image-classification", ["fp16"])
        entry = _entry()
        jobs = run_eval._build_jobs([entry], None, "cpu")
        assert len(jobs) == 1
        assert jobs[0].variant is None

    def test_sorts_by_priority_then_model_name(self, run_eval):
        entries = [
            _entry("zeta/p0", "text-classification"),
            _entry("Zulu/p2", "text-classification"),
            _entry("beta/p1", "text-classification"),
            _entry("Alpha/p2", "text-classification"),
            _entry("alpha/p1", "text-classification"),
        ]
        for entry, priority in zip(entries, ["P0", "P2", "P1", "P2", "P1"], strict=True):
            entry.priority = priority

        jobs = run_eval._build_jobs(entries, None, "cpu")

        assert [(job.entry.priority, job.entry.hf_id) for job in jobs] == [
            ("P0", "zeta/p0"),
            ("P1", "alpha/p1"),
            ("P1", "beta/p1"),
            ("P2", "Alpha/p2"),
            ("P2", "Zulu/p2"),
        ]


class TestRunRecipeBuild:
    """``_run_recipe_build`` builds authored configs with ``winml build -c --use-cache``."""

    def _variant(self, run_eval, tmp_path, *, composite: bool):
        model_dir = tmp_path / "recipes" / "microsoft_resnet-50"
        model_dir.mkdir(parents=True)
        task = "image-to-text" if composite else "image-classification"
        if composite:
            (model_dir / f"{task}_fp16_config_encoder.json").write_text(
                json.dumps({"loader": {"task": task}}), encoding="utf-8"
            )
            (model_dir / f"{task}_fp16_config_decoder.json").write_text(
                json.dumps({"eval": {"task": task, "dataset": {"path": "x"}}}), encoding="utf-8"
            )
        else:
            (model_dir / f"{task}_fp16_config.json").write_text(
                json.dumps({"eval": {"task": task, "dataset": {"path": "x"}}}), encoding="utf-8"
            )
        variants = run_eval.discover_recipe_variants(
            tmp_path / "recipes", "microsoft/resnet-50", task
        )
        assert len(variants) == 1
        return variants[0]

    def _fake_subprocess(self, captured):
        def _fake(args, _timeout):
            captured.append(list(args))
            return {
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "elapsed": 0.1,
                "timeout": False,
                "command": " ".join(args),
            }

        return _fake

    def test_single_build_uses_cache(self, run_eval, tmp_path):
        variant = self._variant(run_eval, tmp_path, composite=False)
        out = tmp_path / "out"
        captured: list[list[str]] = []
        with (
            patch.object(run_eval, "_run_subprocess", side_effect=self._fake_subprocess(captured)),
            patch.object(run_eval, "_extract_onnx_path", side_effect=lambda *a: "m.onnx"),
        ):
            result = run_eval._run_recipe_build(_entry(), variant, 300, out, ep="openvino")

        assert result["success"] is True
        assert result["onnx_paths"] == {"": "m.onnx"}  # single model uses "" label
        assert result["meta_config"] == variant.components[0].path
        build_call = captured[0]
        assert "build" in build_call
        assert "-c" in build_call and str(variant.components[0].path) in build_call
        # Artifacts go to the global WinML cache, not the job dir (-o).
        assert "--use-cache" in build_call
        assert "-o" not in build_call
        assert "--no-compile" not in build_call  # openvino is not vitisai

    def test_vitisai_adds_no_compile(self, run_eval, tmp_path):
        variant = self._variant(run_eval, tmp_path, composite=False)
        captured: list[list[str]] = []
        with (
            patch.object(run_eval, "_run_subprocess", side_effect=self._fake_subprocess(captured)),
            patch.object(run_eval, "_extract_onnx_path", side_effect=lambda *a: "m.onnx"),
        ):
            run_eval._run_recipe_build(_entry(), variant, 300, tmp_path / "o", ep="vitisai")
        assert "--no-compile" in captured[0]

    def test_composite_builds_each_role(self, run_eval, tmp_path):
        variant = self._variant(run_eval, tmp_path, composite=True)
        out = tmp_path / "out"
        captured: list[list[str]] = []
        with (
            patch.object(run_eval, "_run_subprocess", side_effect=self._fake_subprocess(captured)),
            patch.object(run_eval, "_extract_onnx_path", side_effect=lambda *a: "m.onnx"),
        ):
            result = run_eval._run_recipe_build(_entry(), variant, 300, out, ep="openvino")

        assert result["success"] is True
        assert set(result["onnx_paths"]) == {"encoder", "decoder"}
        assert len(captured) == 2  # one winml build per component
        assert all("--use-cache" in call for call in captured)

    def test_build_failure_reported(self, run_eval, tmp_path):
        variant = self._variant(run_eval, tmp_path, composite=False)

        def _fail(args, _timeout):
            return {
                "exit_code": 1,
                "stdout": "",
                "stderr": "boom",
                "elapsed": 0.1,
                "timeout": False,
                "command": " ".join(args),
            }

        with patch.object(run_eval, "_run_subprocess", side_effect=_fail):
            result = run_eval._run_recipe_build(_entry(), variant, 300, tmp_path / "o")
        assert result["success"] is False
        assert result["stage"] == "build"

    def test_missing_cached_artifact_is_failure(self, run_eval, tmp_path):
        # Build exits 0 but the artifact can't be located in the cache -> the job
        # is a hard build failure (never silently continues without a model).
        variant = self._variant(run_eval, tmp_path, composite=False)
        with (
            patch.object(run_eval, "_run_subprocess", side_effect=self._fake_subprocess([])),
            patch.object(run_eval, "_extract_onnx_path", side_effect=lambda *a: None),
        ):
            result = run_eval._run_recipe_build(_entry(), variant, 300, tmp_path / "o")
        assert result["success"] is False
        assert result["stage"] == "build"

    def test_reports_variant_precision(self, run_eval, tmp_path):
        # The authored recipe is the source of truth for its precision, so the
        # build reports it for the recorded result (same contract as _run_build).
        variant = self._variant(run_eval, tmp_path, composite=False)
        with (
            patch.object(run_eval, "_run_subprocess", side_effect=self._fake_subprocess([])),
            patch.object(run_eval, "_extract_onnx_path", side_effect=lambda *a: "m.onnx"),
        ):
            result = run_eval._run_recipe_build(_entry(), variant, 300, tmp_path / "o")
        assert result["precision"] == variant.precision == "fp16"


class TestRunWinmlEvalRecipePath:
    """``_run_winml_eval`` reads the dataset from ``-c`` on the recipe path."""

    def _fake_subprocess_writing_output(self, captured, metrics, dataset):
        def _fake(args, _timeout):
            captured.append(list(args))
            out = Path(args[args.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"metrics": metrics, "dataset": dataset}), encoding="utf-8")
            return {
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "elapsed": 1.0,
                "timeout": False,
                "command": " ".join(args),
            }

        return _fake

    def test_recipe_path_passes_config_not_dataset_flags(self, run_eval, tmp_path):
        cfg = tmp_path / "recipe.json"
        cfg.write_text("{}", encoding="utf-8")
        captured: list[list[str]] = []
        fake = self._fake_subprocess_writing_output(captured, {"accuracy": 0.9}, {"samples": 100})
        with patch.object(run_eval, "_run_subprocess", side_effect=fake):
            res = run_eval._run_winml_eval(
                _entry(),
                "npu",
                300,
                {},
                tmp_path,
                {"": "model.onnx"},
                ep="openvino",
                recipe_config=cfg,
                trust_remote_code=True,
            )
        call = captured[0]
        assert "-c" in call and str(cfg) in call
        assert "--dataset" not in call  # recipe drives the dataset
        assert "--trust-remote-code" in call
        assert res["status"] == "PASS"
        assert res["metrics"] == {"accuracy": 0.9}
        assert res["dataset"] == {"samples": 100}

    def test_fallback_path_uses_dataset_flags(self, run_eval, tmp_path):
        captured: list[list[str]] = []
        fake = self._fake_subprocess_writing_output(captured, {"accuracy": 0.8}, {"samples": 50})
        ds_config = {"dataset": "timm/mini-imagenet", "split": "test", "num_samples": 50}
        with patch.object(run_eval, "_run_subprocess", side_effect=fake):
            res = run_eval._run_winml_eval(
                _entry(), "npu", 300, ds_config, tmp_path, {"": "model.onnx"}, ep="openvino"
            )
        call = captured[0]
        assert "-c" not in call
        assert "--dataset" in call and "timm/mini-imagenet" in call
        assert res["status"] == "PASS"


class TestRunWinmlEvalOverwrite:
    """``_run_winml_eval`` must pass ``--overwrite`` so re-runs replace their own
    ``winml_eval_output.json`` instead of aborting.

    Regression guard: the harness owns that output file and re-runs it (plain
    re-run into an existing output dir, or ``--continue`` / ``--retry-failed``).
    Without ``--overwrite`` winml eval's ``guard_output()`` exits 1 with
    "... already exists" before the model loads, which the runner then
    misreports as ``acc=FAIL`` for a model that is actually fine.
    """

    @staticmethod
    def _capture_fake(captured):
        def _fake(args, _timeout):
            captured.append(list(args))
            out = Path(args[args.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps({"metrics": {"accuracy": 1.0}, "dataset": {"samples": 1}}),
                encoding="utf-8",
            )
            return {
                "exit_code": 0,
                "stdout": "",
                "stderr": "",
                "elapsed": 1.0,
                "timeout": False,
                "command": " ".join(args),
            }

        return _fake

    @staticmethod
    def _assert_overwrite_follows_output(call):
        assert "--output" in call, call
        idx = call.index("--output")
        # Layout is ["--output", <path>, "--overwrite"]; assert both the flag's
        # presence and that it clobbers this specific output path.
        assert call[idx + 2] == "--overwrite", call

    def test_recipe_path_adds_overwrite(self, run_eval, tmp_path):
        cfg = tmp_path / "recipe.json"
        cfg.write_text("{}", encoding="utf-8")
        # A stale output file from a prior run is exactly what used to trigger
        # the "already exists" abort; it must not change the emitted command.
        (tmp_path / "winml_eval_output.json").write_text("stale", encoding="utf-8")
        captured: list[list[str]] = []
        with patch.object(run_eval, "_run_subprocess", side_effect=self._capture_fake(captured)):
            run_eval._run_winml_eval(
                _entry(),
                "npu",
                300,
                {},
                tmp_path,
                {"": "model.onnx"},
                ep="openvino",
                recipe_config=cfg,
            )
        self._assert_overwrite_follows_output(captured[0])

    def test_fallback_path_adds_overwrite(self, run_eval, tmp_path):
        (tmp_path / "winml_eval_output.json").write_text("stale", encoding="utf-8")
        captured: list[list[str]] = []
        ds_config = {"dataset": "timm/mini-imagenet", "split": "test", "num_samples": 50}
        with patch.object(run_eval, "_run_subprocess", side_effect=self._capture_fake(captured)):
            run_eval._run_winml_eval(
                _entry(), "npu", 300, ds_config, tmp_path, {"": "model.onnx"}, ep="openvino"
            )
        self._assert_overwrite_follows_output(captured[0])


class TestCleanStrayCwdArtifacts:
    """``_clean_stray_cwd_artifacts`` sweeps UUID/sym-shape temps from the cwd."""

    def test_removes_uuid_and_sym_shape_keeps_real(self, run_eval, tmp_path):
        # Stray scratch files libraries leak into the process cwd.
        (tmp_path / "88158373-7198-11f1-ab34-2c9c5846c436.data").write_text("x")
        (tmp_path / "b305c74d-7171-11f1-9869-2c9c5846c436.onnx").write_text("x")
        (tmp_path / "c97746cf-714d-11f1-aa19-2c9c5846c436.onnx.data").write_text("x")
        # QNN EP-context dump form: <uuid>.onnx_<EP>.bin
        (tmp_path / "a1b2c3d4-1234-5678-9abc-def012345678.onnx_QNN.bin").write_text("x")
        (tmp_path / "sym_shape_infer_temp.onnx").write_text("x")
        # EP engine-compile timing dump (exact fixed name).
        (tmp_path / "timing_log.csv").write_text("x")
        # Real files that must survive (not UUID-prefixed / not the timing dump).
        (tmp_path / "README.md").write_text("x")
        (tmp_path / "model.onnx").write_text("x")
        (tmp_path / "pyproject.toml").write_text("x")
        (tmp_path / "my_timing_log.csv").write_text("x")  # similar but not exact -> keep

        removed = run_eval._clean_stray_cwd_artifacts(tmp_path)

        assert removed == 6
        survivors = sorted(p.name for p in tmp_path.iterdir())
        assert survivors == ["README.md", "model.onnx", "my_timing_log.csv", "pyproject.toml"]

    def test_does_not_recurse_into_subdirs(self, run_eval, tmp_path):
        # Only the top-level cwd is swept; a UUID dir/file one level down is left.
        sub = tmp_path / "eval_results"
        sub.mkdir()
        (sub / "88158373-7198-11f1-ab34-2c9c5846c436.data").write_text("x")
        removed = run_eval._clean_stray_cwd_artifacts(tmp_path)
        assert removed == 0
        assert (sub / "88158373-7198-11f1-ab34-2c9c5846c436.data").exists()

    def test_missing_dir_is_noop(self, run_eval, tmp_path):
        assert run_eval._clean_stray_cwd_artifacts(tmp_path / "nope") == 0


class TestRunAccuracyPhaseSchema:
    """``_run_accuracy_phase`` records facts only (no inline PyTorch baseline)."""

    def test_schema_has_metrics_and_no_baseline(self, run_eval, tmp_path):
        winml_ret = {
            "status": "PASS",
            "metric": {"metric": "accuracy", "value": 0.9, "num_samples": 100},
            "metrics": {"accuracy": 0.9},
            "dataset": {"samples": 100},
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "elapsed": 1.0,
            "timeout": False,
            "command": "winml eval ...",
        }
        with patch.object(run_eval, "_run_winml_eval", return_value=winml_ret) as mock_eval:
            acc = run_eval._run_accuracy_phase(
                _entry(),
                "npu",
                300,
                tmp_path,
                {"": "model.onnx"},
                ep="openvino",
                recipe_config=tmp_path / "r.json",
                trust_remote_code=True,
            )
        # New schema: facts only, baseline/delta removed.
        assert acc["winml_eval_status"] == "PASS"
        assert acc["metrics"] == {"accuracy": 0.9}
        assert acc["dataset"] == {"samples": 100}
        assert "pytorch_baseline_status" not in acc
        assert "delta_absolute" not in acc
        # recipe_config + trust flow through to winml eval.
        _, kwargs = mock_eval.call_args
        assert kwargs["recipe_config"] == tmp_path / "r.json"
        assert kwargs["trust_remote_code"] is True


class TestReleaseRegistry:
    @pytest.fixture
    def release_table(self, run_eval, tmp_path):
        columns = [
            "intel/OpenVINOExecutionProvider_GPU",
            "intel/DmlExecutionProvider_GPU",
            "amd/DmlExecutionProvider_GPU",
            "nvidia/DmlExecutionProvider_GPU",
            "nvidia/TRTRTXARMExecutionProvider_GPU",
            "nvidia/TRTRTXExecutionProvider_GPU",
            "intel/MLASExecutionProvider_CPU",
            "amd/MLASExecutionProvider_CPU",
            "nvidia/MLASExecutionProvider_CPU",
            "amd/MIGraphExecutionProvider_GPU",
        ]
        precisions = ["default", "fp16", "fp32", "w8a16", "w8a8"]
        entries = [
            run_eval.ModelEntry(
                hf_id=f"release-test/model-{index}",
                task=f"task-{index}",
                model_type=f"type-{index}",
                group="test-release",
                priority=list(run_eval._PRIORITY_RANK)[index % len(run_eval._PRIORITY_RANK)],
                precision="fp32",
                dataset_config={"dataset_path": f"dataset-{index}"},
                perf_args=["--warmup", str(index)],
            )
            for index in range(len(precisions))
        ]
        by_column = {
            column: [
                precisions[(index + offset) % len(precisions)] for index in range(len(entries))
            ]
            for offset, column in enumerate(columns)
        }
        rows = []
        for index, entry in enumerate(entries):
            rows.append(
                {
                    "hf_id": entry.hf_id,
                    "task": entry.task,
                    "priority": entry.priority,
                    "targets": {
                        column: {"precision": by_column[column][index]} for column in columns
                    },
                }
            )
        path = tmp_path / "models_release_validation.json"
        path.write_text(json.dumps({"schema_version": 1, "models": rows}), encoding="utf-8")
        return path, entries, by_column

    @pytest.mark.parametrize("ep", ["OPENVINO", "openvino", "OpenVINOExecutionProvider"])
    def test_target_precision_and_registry_metadata(self, run_eval, release_table, ep):
        path, registry, by_column = release_table
        loader = sys.modules["utils.registry"].load_release_registry
        entries, column = loader(path, registry, ep=ep, device="gpu")
        expected = [None if value == "default" else value for value in by_column[column]]
        assert [entry.precision for entry in entries] == expected
        assert [(entry.hf_id, entry.task) for entry in entries] == [
            (entry.hf_id, entry.task) for entry in registry
        ]
        for actual, original in zip(entries, registry, strict=True):
            assert actual is not original
            assert actual.dataset_config == original.dataset_config
            assert actual.perf_args == original.perf_args
            assert original.precision == "fp32"

    @pytest.mark.parametrize(
        ("ep", "device", "machine", "expected_column"),
        [
            ("nv_tensorrt_rtx", "gpu", None, "nvidia/TRTRTXExecutionProvider_GPU"),
            ("nvtensorrtrtx", "gpu", None, "nvidia/TRTRTXExecutionProvider_GPU"),
            (
                "NvTensorRTRTXExecutionProvider",
                "GPU",
                None,
                "nvidia/TRTRTXExecutionProvider_GPU",
            ),
            (
                "NVTENSORRTRTXEXECUTIONPROVIDER",
                "gpu",
                None,
                "nvidia/TRTRTXExecutionProvider_GPU",
            ),
            ("TRTRTXExecutionProvider", "gpu", None, "nvidia/TRTRTXExecutionProvider_GPU"),
            ("cpu", "cpu", "intel", "intel/MLASExecutionProvider_CPU"),
            ("CPUExecutionProvider", "CPU", "amd", "amd/MLASExecutionProvider_CPU"),
            ("migraphx", "gpu", None, "amd/MIGraphExecutionProvider_GPU"),
            ("MIGraphXExecutionProvider", "gpu", None, "amd/MIGraphExecutionProvider_GPU"),
        ],
    )
    def test_runtime_names_match_historical_targets(
        self, run_eval, release_table, ep, device, machine, expected_column
    ):
        path, registry, by_column = release_table
        entries, column = sys.modules["utils.registry"].load_release_registry(
            path, registry, ep=ep, device=device, machine=machine
        )
        assert column == expected_column
        assert [entry.precision or "default" for entry in entries] == by_column[column]

    def test_tensorrt_does_not_fall_back_to_arm_target(self, run_eval, release_table):
        path, registry, _ = release_table
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for model in manifest["models"]:
            del model["targets"]["nvidia/TRTRTXExecutionProvider_GPU"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="no target"):
            run_eval.load_release_registry(path, registry, ep="nv_tensorrt_rtx", device="gpu")

    def test_legacy_alias_matching_still_requires_correct_device(self, run_eval, release_table):
        path, registry, _ = release_table
        with pytest.raises(ValueError, match="no target"):
            run_eval.load_release_registry(path, registry, ep="nv_tensorrt_rtx", device="npu")

    @pytest.mark.parametrize(("ep", "device"), [("dml", "gpu"), ("cpu", "cpu")])
    def test_ambiguous_machine_requires_selection(self, run_eval, release_table, ep, device):
        path, registry, _ = release_table
        with pytest.raises(ValueError, match="output-dir"):
            sys.modules["utils.registry"].load_release_registry(
                path, registry, ep=ep, device=device
            )

    @pytest.mark.parametrize("explicit", [True, False])
    def test_machine_selection(self, run_eval, release_table, tmp_path, explicit):
        path, registry, by_column = release_table
        entries, column = sys.modules["utils.registry"].load_release_registry(
            path,
            registry,
            ep="dml",
            device="gpu",
            machine="AMD" if explicit else None,
            output_dir=tmp_path / "amd" / "DmlExecutionProvider_GPU" / "results",
        )
        assert column == "amd/DmlExecutionProvider_GPU"
        assert [entry.precision or "default" for entry in entries] == by_column[column]

    @pytest.mark.parametrize(
        ("ep", "device", "folder"),
        [("dml", "gpu", "DmlExecutionProvider_GPU"), ("cpu", "cpu", "MLASExecutionProvider_CPU")],
    )
    def test_machine_path_is_normalized_and_target_scoped(
        self, run_eval, release_table, tmp_path, ep, device, folder
    ):
        path, registry, by_column = release_table
        output = tmp_path / "intel" / "archive" / "amd" / ".." / "NVIDIA" / folder / "results"
        entries, column = run_eval.load_release_registry(
            path, registry, ep=ep, device=device, output_dir=output
        )
        assert column == f"nvidia/{folder}"
        assert [entry.precision or "default" for entry in entries] == by_column[column]

    @pytest.mark.parametrize(
        "parts",
        [
            ("intel", "archive", "results"),
            ("intel", "archive", "DmlExecutionProvider_GPU"),
            ("intel", "MLASExecutionProvider_CPU", "results"),
            ("intel", "DmlExecutionProvider_GPU", "amd", "DmlExecutionProvider_GPU"),
        ],
    )
    def test_machine_path_rejects_unrelated_or_ambiguous_components(
        self, run_eval, release_table, tmp_path, parts
    ):
        path, registry, _ = release_table
        with pytest.raises(ValueError, match="output-dir"):
            run_eval.load_release_registry(
                path, registry, ep="dml", device="gpu", output_dir=tmp_path.joinpath(*parts)
            )

    def test_cli_ep_wins_over_output_directory_name(self, run_eval, release_table, tmp_path):
        path, registry, _ = release_table
        _, column = sys.modules["utils.registry"].load_release_registry(
            path,
            registry,
            ep="openvino",
            device="gpu",
            output_dir=tmp_path / "intel" / "DmlExecutionProvider_GPU" / "results",
        )
        assert column == "intel/OpenVINOExecutionProvider_GPU"

    def test_missing_target_is_an_error(self, run_eval, release_table):
        path, registry, _ = release_table
        with pytest.raises(ValueError, match="no target"):
            sys.modules["utils.registry"].load_release_registry(
                path, registry, ep="qnn", device="npu"
            )

    def test_unknown_ep_alias_is_not_silently_accepted(self, run_eval, release_table):
        path, registry, _ = release_table
        with pytest.raises(ValueError, match="no target"):
            sys.modules["utils.registry"].load_release_registry(
                path, registry, ep="ov", device="gpu"
            )

    def test_missing_registry_entry_keeps_table_model_task(self, run_eval, release_table):
        path, registry, _ = release_table
        entries, _ = sys.modules["utils.registry"].load_release_registry(
            path, [], ep="openvino", device="gpu"
        )
        assert [(entry.hf_id, entry.task) for entry in entries] == [
            (entry.hf_id, entry.task) for entry in registry
        ]

    @pytest.mark.parametrize("problem", ["duplicate", "precision", "targets", "version", "empty"])
    def test_invalid_manifest_is_rejected(self, run_eval, release_table, problem):
        path, registry, _ = release_table
        data = json.loads(path.read_text(encoding="utf-8"))
        if problem == "duplicate":
            data["models"].append(data["models"][-1])
        elif problem == "precision":
            next(iter(data["models"][-1]["targets"].values()))["precision"] = "not-a-precision"
        elif problem == "targets":
            data["models"][-1]["targets"].popitem()
        elif problem == "version":
            data["schema_version"] += 1
        else:
            data["models"] = []
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            sys.modules["utils.registry"].load_release_registry(
                path, registry, ep="openvino", device="gpu"
            )

    @pytest.mark.parametrize("json_output", [True, False])
    @pytest.mark.parametrize(
        ("ep", "column"),
        [
            ("openvino", "intel/OpenVINOExecutionProvider_GPU"),
            ("nv_tensorrt_rtx", "nvidia/TRTRTXExecutionProvider_GPU"),
        ],
    )
    def test_explicit_release_list_uses_manifest(
        self, run_eval, release_table, tmp_path, capsys, json_output, ep, column
    ):
        path, registry, by_column = release_table
        listing = tmp_path / "list.json"
        argv = ["run_eval.py", "--release", "--ep", ep, "--device", "gpu"]
        argv += ["--list-json", str(listing)] if json_output else ["--list"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "_RELEASE_MANIFEST", path),
            patch.object(run_eval, "load_registry", return_value=registry),
            patch.object(run_eval, "register_from_registry"),
            patch.object(run_eval, "_run_build") as build,
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()
        assert exc_info.value.code == 0
        build.assert_not_called()
        if json_output:
            values = json.loads(listing.read_text(encoding="utf-8"))
            assert {row["hf_id"] for row in values} == {entry.hf_id for entry in registry}
            expected = dict(
                zip([entry.hf_id for entry in registry], by_column[column], strict=True)
            )
            for row in values:
                assert (row["precision"] or "default") == expected[row["hf_id"]]
                assert row["release_target"] == column
        else:
            output = capsys.readouterr().out
            assert column in output
            for entry, precision in zip(registry, by_column[column], strict=True):
                assert entry.hf_id in output
                assert f"[precision={precision}]" in output

    @pytest.mark.parametrize("registered", [True, False])
    def test_single_model_preserves_legacy_selection(
        self, run_eval, release_table, tmp_path, registered
    ):
        _, registry, _ = release_table
        listing = tmp_path / "filtered.json"
        custom_registry = tmp_path / "custom.json"
        hf_id = registry[-1].hf_id if registered else "release-test/not-selected"
        task = registry[-1].task if registered else "text-classification"
        argv = [
            "run_eval.py",
            "--registry",
            str(custom_registry),
            "--hf-model",
            hf_id,
            "--task",
            task,
            "--list-json",
            str(listing),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "load_registry", return_value=registry) as loader,
            patch.object(run_eval, "load_release_registry") as release_loader,
            patch.object(run_eval, "register_from_registry"),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()
        assert exc_info.value.code == 0
        loader.assert_called_once_with(custom_registry)
        release_loader.assert_not_called()
        values = json.loads(listing.read_text(encoding="utf-8"))
        assert [(row["hf_id"], row["task"]) for row in values] == [(hf_id, task)]
        assert all("release_target" not in row and "precision" not in row for row in values)

    @pytest.mark.parametrize(
        ("mode", "handler_name"),
        [("--build-only", "_run_build_only"), ("--update-baseline", "_run_update_baseline")],
    )
    def test_auxiliary_modes_preserve_automatic_target(
        self, run_eval, release_table, mode, handler_name
    ):
        _, registry, _ = release_table
        with (
            patch.object(sys, "argv", ["run_eval.py", mode]),
            patch.object(run_eval, "load_registry", return_value=registry),
            patch.object(run_eval, "load_release_registry") as release_loader,
            patch.object(run_eval, "_resolve_eval_target") as resolve_target,
            patch.object(run_eval, "register_from_registry"),
            patch.object(run_eval, handler_name) as handler,
        ):
            run_eval.main()
        release_loader.assert_not_called()
        resolve_target.assert_not_called()
        handler.assert_called_once()
        entries, args = handler.call_args.args
        assert {entry.hf_id for entry in entries} == {entry.hf_id for entry in registry}
        assert args.ep is None
        assert args.device == "auto"

    @pytest.mark.parametrize("explicit", [False, True])
    def test_priority_filtering_preserves_legacy_registry(
        self, run_eval, release_table, tmp_path, explicit
    ):
        _, registry, _ = release_table
        listing = tmp_path / "legacy.json"
        custom_registry = tmp_path / "custom.json"
        priorities = list(run_eval._PRIORITY_RANK)
        if explicit:
            priorities = priorities[:2]
        argv = ["run_eval.py", "--registry", str(custom_registry), "--list-json", str(listing)]
        if explicit:
            argv += ["--priority", *priorities]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "load_registry", return_value=registry) as loader,
            patch.object(run_eval, "load_release_registry") as release_loader,
            patch.object(run_eval, "register_from_registry"),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()
        assert exc_info.value.code == 0
        loader.assert_called_once_with(custom_registry)
        release_loader.assert_not_called()
        values = json.loads(listing.read_text(encoding="utf-8"))
        assert {row["hf_id"] for row in values} == {
            entry.hf_id for entry in registry if entry.priority in priorities
        }

    def test_release_list_continue_uses_precision_suffix(self, run_eval, release_table, tmp_path):
        path, registry, by_column = release_table
        column = "intel/OpenVINOExecutionProvider_GPU"
        labels = by_column[column]
        entry = registry[labels.index("fp16")]
        output = tmp_path / "results"
        result_path = (
            run_eval.model_result_dir(output, entry.hf_id, entry.task, "fp16") / "eval_result.json"
        )
        result_path.parent.mkdir(parents=True)
        result_path.write_text(json.dumps({"perf": {"passed": True}}), encoding="utf-8")
        listing = tmp_path / "pending.json"
        argv = [
            "run_eval.py",
            "--release",
            "--ep",
            "openvino",
            "--device",
            "gpu",
            "--output-dir",
            str(output),
            "--continue",
            "--list-json",
            str(listing),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_eval, "_RELEASE_MANIFEST", path),
            patch.object(run_eval, "load_registry", return_value=registry),
            patch.object(run_eval, "register_from_registry"),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.main()
        assert exc_info.value.code == 0
        values = json.loads(listing.read_text(encoding="utf-8"))
        assert {row["hf_id"] for row in values} == {item.hf_id for item in registry} - {entry.hf_id}


def test_checked_in_recipe_filenames_match_quant_config(run_eval):
    recipes_dir = Path(run_eval.__file__).resolve().parents[2] / "examples" / "recipes"
    recipe_module = sys.modules["utils.recipes"]
    mismatches = []
    config_paths = sorted(recipes_dir.rglob("*_config*.json"))
    assert config_paths
    for config_path in config_paths:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected = (
            "fp32"
            if config["quant"] is None
            else run_eval._precision_from_build_config(config_path)
        )
        assert expected is not None, f"Unknown quant configuration: {config_path}"
        group, _ = recipe_module.split_config_stem(config_path)
        _, precision = recipe_module.split_task_precision(group)
        if precision != expected:
            mismatches.append(f"{config_path.relative_to(recipes_dir)}: {precision} != {expected}")
    assert not mismatches, "\n".join(mismatches)


def test_release_keeps_renamed_recipe_configuration(run_eval, tmp_path):
    testsets = Path(run_eval.__file__).parent / "testsets"
    registry = run_eval.load_registry(testsets / "models_all.json")
    entries, _ = run_eval.load_release_registry(
        run_eval._RELEASE_MANIFEST, registry, ep="openvino", device="gpu"
    )
    entry = next(entry for entry in entries if entry.hf_id == "microsoft/resnet-50")
    jobs = run_eval._build_jobs(
        [entry],
        testsets.parents[2] / "examples" / "recipes",
        "gpu",
        ep="openvino",
        release=True,
    )
    (job,) = jobs
    assert job.precision == "fp32"
    assert job.variant is not None
    for component in job.variant.components:
        config = json.loads(component.path.read_text(encoding="utf-8"))
        assert config["quant"] is None
        assert component.path.name == "image-classification_fp32_config.json"

    args = argparse.Namespace(ep="openvino", device="gpu", timeout=300)
    with (
        patch.object(
            run_eval,
            "_run_subprocess",
            return_value={"exit_code": 0, "stdout": "", "stderr": ""},
        ) as subprocess_call,
        patch.object(run_eval, "_extract_onnx_path", return_value=str(tmp_path / "model.onnx")),
    ):
        result, meta_config, _ = run_eval._build_for_job(job, args, tmp_path)

    assert result["success"] is True
    assert result["precision"] == job.precision
    assert meta_config == job.variant.components[0].path
    for call in subprocess_call.call_args_list:
        command = call.args[0]
        assert command[command.index("-c") + 1] == str(job.variant.components[0].path)
        assert "--precision" not in command
        assert "--device" not in command


def test_checked_in_release_json_matches_markdown_and_job_plans(run_eval):
    testsets = Path(run_eval.__file__).parent / "testsets"
    manifest_path = testsets / "models_release_validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in manifest_path.with_suffix(".md").read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
    ]
    headers, _, *data = rows
    assert len(data) == len(manifest["models"])
    targets = list(manifest["models"][0]["targets"])
    assert set(headers[11:]) == set(targets)
    assert len({model["hf_id"] for model in manifest["models"]}) == len(data)
    for cells, model in zip(data, manifest["models"], strict=True):
        assert cells[headers.index("Model")].startswith(f"[{model['hf_id']}](")
        assert cells[headers.index("Task")] == model["task"]
        assert cells[headers.index("Priority")] == model["priority"]
        for target, values in model["targets"].items():
            assert set(values) == {"precision"}
            cell = cells[headers.index(target)]
            label, _link = cell[1:-1].split("](", 1)
            assert label == values["precision"]

    registry = run_eval.load_registry(testsets / "models_all.json")
    recipes = testsets.parents[2] / "examples" / "recipes"
    for target in targets:
        machine, ep_device = target.split("/", 1)
        ep, device = ep_device.rsplit("_", 1)
        entries, matched = run_eval.load_release_registry(
            manifest_path, registry, ep=ep, device=device.lower(), machine=machine
        )
        assert matched == target
        expected = {
            (model["hf_id"], model["task"]): model["targets"][target]["precision"]
            for model in manifest["models"]
        }
        jobs = run_eval._build_jobs(entries, recipes, device.lower(), ep=ep, release=True)
        assert len(jobs) == len(expected)
        assert {
            (job.entry.hf_id, job.entry.task): job.precision or "default" for job in jobs
        } == expected
        assert all(job.precision_locked for job in jobs)


class TestReleaseArgumentParsing:
    @pytest.mark.parametrize("values", [[], ["--release"]])
    def test_priority_defaults_are_unchanged(self, run_eval, values):
        with patch.object(sys, "argv", ["run_eval.py", *values]):
            args = run_eval.parse_args()
        assert args.priority == list(run_eval._PRIORITY_RANK)
        assert args.release is bool(values)

    def test_explicit_priorities_remain_combinable(self, run_eval):
        priorities = list(run_eval._PRIORITY_RANK)
        with patch.object(sys, "argv", ["run_eval.py", "--priority", *priorities]):
            assert run_eval.parse_args().priority == priorities

    def test_repeated_priorities_keep_last_value(self, run_eval):
        with patch.object(sys, "argv", ["run_eval.py", "--priority", "P0", "--priority", "P1"]):
            assert run_eval.parse_args().priority == ["P1"]

    def test_legacy_selection_options_remain_combinable(self, run_eval):
        argv = [
            "run_eval.py",
            "--priority",
            "P0",
            "--hf-model",
            "release-test/model",
            "--registry",
            "custom.json",
            "--task",
            "text-classification",
            "--group",
            "test",
            "--model-type",
            "bert",
        ]
        with patch.object(sys, "argv", argv):
            args = run_eval.parse_args()
        assert args.release is False
        assert args.priority == ["P0"]
        assert args.hf_model == "release-test/model"
        assert args.registry == Path("custom.json")

    @pytest.mark.parametrize(
        "values",
        [
            ["--priority", "P0", "P1", "P2", "P3"],
            ["--priority=P0"],
            ["--pri", "P0"],
            ["--hf-model", "release-test/model"],
            ["--registry", "custom.json"],
            ["--task", "text-classification"],
            ["--group", "test"],
            ["--model-type", "bert"],
            ["--build-only"],
            ["--update-baseline"],
        ],
    )
    @pytest.mark.parametrize("release_first", [True, False])
    def test_release_rejects_explicit_conflicts(self, run_eval, capsys, values, release_first):
        options = ["--release", *values] if release_first else [*values, "--release"]
        with (
            patch.object(sys, "argv", ["run_eval.py", *options]),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.parse_args()
        assert exc_info.value.code == 2
        assert "--release cannot be combined" in capsys.readouterr().err

    def test_release_accepts_execution_controls(self, run_eval, tmp_path):
        argv = [
            "run_eval.py",
            "--release",
            "--ep",
            "dml",
            "--device",
            "gpu",
            "--eval-type",
            "both",
            "--output-dir",
            str(tmp_path / "nvidia"),
            "--continue",
            "--retry-failed",
            "HF_FETCH_FAIL",
            "--timeout",
            "1200",
            "--hf-download-stall-timeout",
            "900",
            "--clean-cache",
            "winml",
            "--list",
        ]
        with patch.object(sys, "argv", argv):
            args = run_eval.parse_args()
        assert args.release is True
        assert args.continue_run is True
        assert args.retry_failed == ["HF_FETCH_FAIL"]
        assert args.timeout == 1200

    def test_release_is_not_a_priority(self, run_eval):
        with (
            patch.object(sys, "argv", ["run_eval.py", "--priority", "release"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.parse_args()
        assert exc_info.value.code == 2


class TestRetryFailedArgumentParsing:
    def test_accepts_and_normalizes_known_types(self, run_eval):
        argv = ["run_eval.py", "--retry-failed", "export_fail", "HF_FETCH_FAIL"]
        with patch.object(sys, "argv", argv):
            args = run_eval.parse_args()
        assert args.retry_failed == ["EXPORT_FAIL", "HF_FETCH_FAIL"]

    def test_accepts_empty_type_list_for_retry_all(self, run_eval):
        with patch.object(sys, "argv", ["run_eval.py", "--retry-failed"]):
            args = run_eval.parse_args()
        assert args.retry_failed == []

    def test_rejects_unknown_type(self, run_eval, capsys):
        with (
            patch.object(sys, "argv", ["run_eval.py", "--retry-failed", "EXPROT_FAIL"]),
            pytest.raises(SystemExit) as exc_info,
        ):
            run_eval.parse_args()

        assert exc_info.value.code == 2
        assert "invalid choice: 'EXPROT_FAIL'" in capsys.readouterr().err


class TestShouldSkipExistingRetry:
    """``_should_skip_existing`` retry-type matching.

    Guards the fix for the stale ``--retry-failed`` help: accuracy retry types
    are the coarse ``accuracy_status`` values (PASS/FAIL/SKIPPED/NOT_RUN), never
    the removed ``ACCURACY_*`` verdicts. Perf retry types are the failure
    classifications.
    """

    @staticmethod
    def _result(perf_passed=True, perf_stdout="", acc_status=None):
        r = {
            "perf": {
                "passed": perf_passed,
                "timeout": False,
                "stdout_output": perf_stdout,
                "stderr_output": "",
                "exit_code": 0 if perf_passed else 1,
            }
        }
        if acc_status == "PASS":
            r["accuracy"] = {"skipped": False, "winml_eval_status": "PASS", "metrics": {"a": 1}}
        elif acc_status == "FAIL":
            r["accuracy"] = {"skipped": False, "winml_eval_status": "FAIL", "metrics": None}
        elif acc_status == "SKIPPED":
            r["accuracy"] = {"skipped": True, "skip_reason": "perf_failed"}
        else:
            r["accuracy"] = None
        return r

    def test_continue_without_retry_skips_all(self, run_eval):
        # retry_types=None means plain --continue: skip every existing result.
        res = self._result(perf_passed=False, acc_status="FAIL")
        assert run_eval._should_skip_existing(res, None, "both") is True

    def test_retry_all_reruns_accuracy_fail(self, run_eval):
        # empty set = retry ALL non-PASS; an accuracy FAIL must be re-run.
        res = self._result(perf_passed=True, acc_status="FAIL")
        assert run_eval._should_skip_existing(res, set(), "both") is False

    def test_retry_all_skips_full_pass(self, run_eval):
        # empty set = retry ALL non-PASS, so a perf+acc PASS job must stay
        # skipped (--retry-failed "Implies --continue for passing jobs").
        res = self._result(perf_passed=True, acc_status="PASS")
        assert run_eval._should_skip_existing(res, set(), "both") is True

    def test_retry_fail_matches_accuracy_fail(self, run_eval):
        # The documented `--retry-failed FAIL` must actually match acc=FAIL.
        res = self._result(perf_passed=True, acc_status="FAIL")
        assert run_eval._should_skip_existing(res, {"FAIL"}, "both") is False

    def test_retry_fail_does_not_match_accuracy_pass(self, run_eval):
        res = self._result(perf_passed=True, acc_status="PASS")
        assert run_eval._should_skip_existing(res, {"FAIL"}, "both") is True

    def test_stale_accuracy_regression_matches_nothing(self, run_eval):
        # The removed verdict must never match (the bug the help fix addresses).
        res = self._result(perf_passed=True, acc_status="FAIL")
        assert run_eval._should_skip_existing(res, {"ACCURACY_REGRESSION"}, "both") is True

    def test_perf_classification_matches(self, run_eval):
        # Perf retry types are failure classifications (e.g. RUNTIME_FAIL).
        res = self._result(
            perf_passed=False, perf_stdout="RuntimeError: boom", acc_status="SKIPPED"
        )
        cls = run_eval.classify_result(res)
        assert run_eval._should_skip_existing(res, {cls}, "both") is False
        env_match = run_eval._should_skip_existing(res, {"ENVIRONMENT"}, "both")
        assert env_match is (cls != "ENVIRONMENT")

    def test_hf_fetch_retry_signal_coexists_with_primary_perf_classification(self, run_eval):
        res = self._result(
            perf_passed=False,
            perf_stdout="Exporting to ONNX... [WinError 10060] connection attempt failed",
            acc_status="SKIPPED",
        )
        assert run_eval.classify_result(res) == "EXPORT_FAIL"
        assert run_eval._should_skip_existing(res, {"HF_FETCH_FAIL"}, "both") is False
        assert run_eval._should_skip_existing(res, {"EXPORT_FAIL"}, "both") is False

    def test_hf_fetch_retry_signal_coexists_with_accuracy_failure(self, run_eval):
        res = self._result(perf_passed=True, acc_status="FAIL")
        res["accuracy"]["winml_eval_stderr"] = (
            "Thrown while requesting HEAD https://huggingface.co/datasets/org/data/file"
        )
        assert run_eval._should_skip_existing(res, {"HF_FETCH_FAIL"}, "both") is False
        assert run_eval._should_skip_existing(res, {"FAIL"}, "both") is False

    def test_hf_fetch_retry_matches_primary_hf_classification(self, run_eval):
        res = self._result(
            perf_passed=False,
            perf_stdout="huggingface_hub.utils._http",
            acc_status="SKIPPED",
        )
        assert run_eval.classify_result(res) == "HF_FETCH_FAIL"
        assert run_eval._should_skip_existing(res, {"HF_FETCH_FAIL"}, "both") is False

    def test_hf_fetch_retry_does_not_rerun_success_with_warning(self, run_eval):
        res = self._result(
            perf_passed=True,
            perf_stdout="[WinError 10060] recovered after retry",
            acc_status="PASS",
        )
        assert run_eval._should_skip_existing(res, {"HF_FETCH_FAIL"}, "both") is True


class TestAccuracyBackfill:
    """``_needs_accuracy_backfill`` + ``_should_skip_existing`` top up perf-only
    results with accuracy under ``--continue`` instead of skipping them.
    """

    @staticmethod
    def _perf_only(perf_passed=True):
        # A perf-only run: accuracy never ran (None).
        return {
            "perf": {"passed": perf_passed, "timeout": False, "exit_code": 0 if perf_passed else 1},
            "accuracy": None,
        }

    def test_backfill_both_perf_passed(self, run_eval):
        res = self._perf_only(perf_passed=True)
        assert run_eval._needs_accuracy_backfill(res, "both") is True
        # Even plain --continue (retry_types=None) must NOT skip it.
        assert run_eval._should_skip_existing(res, None, "both") is False

    def test_no_backfill_both_perf_failed(self, run_eval):
        # A failed-perf job has nothing to backfill (accuracy would be skipped).
        res = self._perf_only(perf_passed=False)
        assert run_eval._needs_accuracy_backfill(res, "both") is False
        assert run_eval._should_skip_existing(res, None, "both") is True

    def test_backfill_accuracy_mode_regardless_of_perf(self, run_eval):
        # accuracy-only mode backfills whenever accuracy is missing.
        res = self._perf_only(perf_passed=False)
        assert run_eval._needs_accuracy_backfill(res, "accuracy") is True
        assert run_eval._should_skip_existing(res, None, "accuracy") is False

    def test_no_backfill_perf_mode(self, run_eval):
        # A perf run never wants accuracy; a perf-only result is complete.
        res = self._perf_only(perf_passed=True)
        assert run_eval._needs_accuracy_backfill(res, "perf") is False
        assert run_eval._should_skip_existing(res, None, "perf") is True

    def test_no_backfill_when_accuracy_present(self, run_eval):
        # Already has accuracy -> nothing to backfill -> plain continue skips.
        res = {
            "perf": {"passed": True},
            "accuracy": {"skipped": False, "winml_eval_status": "PASS", "metrics": {"a": 1}},
        }
        assert run_eval._needs_accuracy_backfill(res, "both") is False
        assert run_eval._should_skip_existing(res, None, "both") is True

    def test_no_backfill_when_accuracy_skipped(self, run_eval):
        # perf_failed skip is a recorded outcome, not a missing accuracy.
        res = {
            "perf": {"passed": False},
            "accuracy": {"skipped": True, "skip_reason": "perf_failed"},
        }
        assert run_eval._needs_accuracy_backfill(res, "both") is False


class TestClearDiskCaches:
    """``_clear_disk_caches`` must also drop the VitisAI EP compile cache.

    The VitisAI cache lives outside the user profile (AMD's default is
    ``C:\\temp\\<user>\\vaip\\.cache``), so removing only the HuggingFace and
    WinML caches leaves compiled NPU artifacts behind. A stale entry lets a run
    load a previously compiled model instead of exercising the compile path.
    """

    def test_removes_hf_winml_and_vaip_caches(self, run_eval, tmp_path, monkeypatch):
        hf = tmp_path / "huggingface"
        winml = tmp_path / "winml"
        vaip = tmp_path / "vaip" / ".cache"
        for cache in (hf, winml, vaip):
            cache.mkdir(parents=True)
            (cache / "artifact.bin").write_bytes(b"stale")

        monkeypatch.setattr(run_eval, "_HF_CACHE", hf)
        monkeypatch.setattr(run_eval, "_WINML_CACHE", winml)
        monkeypatch.setattr(run_eval, "_VAIP_CACHE", vaip)
        # Keep the temp-file sweep away from the real TEMP directory.
        monkeypatch.setattr(run_eval, "_TEMP_DIR", tmp_path / "empty_temp")

        run_eval._clear_disk_caches()

        assert not hf.exists()
        assert not winml.exists()
        assert not vaip.exists()

    def test_skips_vaip_cache_when_unset(self, run_eval, tmp_path, monkeypatch):
        # ``_VAIP_CACHE`` is None off Windows; the sweep must not raise.
        winml = tmp_path / "winml"
        winml.mkdir()

        monkeypatch.setattr(run_eval, "_HF_CACHE", tmp_path / "missing_hf")
        monkeypatch.setattr(run_eval, "_WINML_CACHE", winml)
        monkeypatch.setattr(run_eval, "_VAIP_CACHE", None)
        monkeypatch.setattr(run_eval, "_TEMP_DIR", tmp_path / "empty_temp")

        run_eval._clear_disk_caches()

        assert not winml.exists()


class TestSingleDmlGpuPin:
    @pytest.mark.parametrize("native_count", [0, 2])
    def test_ambiguous_inventory_fails_without_selecting_an_adapter(self, run_eval, native_count):
        native = [MagicMock(device_type="GPU", luid=str(i)) for i in range(native_count)]
        with (
            patch("winml.modelkit.sysinfo.enumerate_compute_adapters", return_value=native),
            patch("winml.modelkit.session.WinMLEPRegistry.instance") as registry,
            pytest.raises(RuntimeError, match="exactly one DXCore GPU"),
        ):
            run_eval._single_physical_dml_gpu_luid()
        registry.assert_not_called()

    @pytest.mark.parametrize("advertised", [["stale"], ["stale", "physical"]])
    def test_uses_only_physical_gpu_and_requires_dml_support(self, run_eval, advertised):
        native = [MagicMock(device_type="GPU", luid="physical", name="GPU")]
        devices = [MagicMock(device_type="GPU", ort_handle=luid) for luid in advertised]
        with (
            patch("winml.modelkit.sysinfo.enumerate_compute_adapters", return_value=native),
            patch("winml.modelkit.session.WinMLEPRegistry.instance") as registry,
            patch("winml.modelkit.sysinfo.get_ep_device_luid", side_effect=lambda handle: handle),
        ):
            registry.return_value.auto_device.return_value.ep.devices = devices
            if "physical" in advertised:
                assert run_eval._single_physical_dml_gpu_luid() == "physical"
            else:
                with pytest.raises(RuntimeError, match="not advertised by DML"):
                    run_eval._single_physical_dml_gpu_luid()

    @pytest.mark.parametrize("pin", [False, True])
    @pytest.mark.parametrize("paths", [None, {"": "model.onnx"}, {"a": "a.onnx", "b": "b.onnx"}])
    def test_pin_reaches_every_perf_subprocess_only_when_enabled(
        self, run_eval, tmp_path, pin, paths
    ):
        proc = {
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "elapsed": 0,
            "timeout": False,
            "command": "winml perf",
            "result": _perf_result(),
        }
        with (
            patch.object(
                run_eval, "_single_physical_dml_gpu_luid", return_value="physical"
            ) as resolve,
            patch.object(run_eval, "_run_structured_perf", return_value=proc) as perf,
        ):
            result = run_eval.run_model(
                _entry(),
                "gpu",
                30,
                paths,
                ep="dml",
                model_dir=tmp_path,
                pin_single_dml_gpu=pin,
            )
        assert result["exit_code"] == 0
        assert resolve.call_count == int(pin)
        assert perf.call_count == (len(paths) if paths else 1)
        for call in perf.call_args_list:
            argv = call.args[0]
            assert ("--device-luid" in argv) is pin
            if pin:
                assert argv[argv.index("--device-luid") + 1] == "physical"

    @pytest.mark.parametrize(
        "extra", [[], ["--eval-type", "both"], ["--ep", "cpu"], ["--build-only"]]
    )
    def test_cli_rejects_unsupported_pin_modes(self, run_eval, extra):
        argv = ["run_eval", "--pin-single-dml-gpu"]
        if extra:
            argv += ["--ep", "dml", "--device", "gpu", *extra]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            run_eval.parse_args()
        assert exc.value.code == 2

    def test_cli_accepts_explicit_dml_perf_pin(self, run_eval):
        argv = ["run_eval", "--pin-single-dml-gpu", "--ep", "dml", "--device", "gpu"]
        with patch.object(sys, "argv", argv):
            assert run_eval.parse_args().pin_single_dml_gpu is True
