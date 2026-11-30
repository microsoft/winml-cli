# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Checks at the ORT device and session boundary of eval capture."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import onnxruntime as ort
import pytest

from winml.modelkit._ort_capture import capture_ort
from winml.modelkit.session import EPDeviceTarget, WinMLEPRegistry


@pytest.mark.parametrize(
    ("ep", "provider", "target", "fallback", "settings"),
    [
        ("dml", "DmlExecutionProvider", None, None, {}),
        (
            "winmlcg",
            "WinMLCGExecutionProvider",
            "auto",
            True,
            {
                "ep.winmlcgexecutionprovider.compile_target_flags": "0",
                "session.disable_cpu_ep_fallback": "0",
            },
        ),
        (
            "winmlcg",
            "WinMLCGExecutionProvider",
            "dml",
            False,
            {
                "ep.winmlcgexecutionprovider.compile_target_flags": "1",
                "session.disable_cpu_ep_fallback": "1",
            },
        ),
    ],
)
def test_gpu_capture_binds_device_target_and_entire_feed(
    tmp_path, ep, provider, target, fallback, settings
):
    handle = SimpleNamespace(device=SimpleNamespace(metadata={"LUID": "66"}))
    binding = SimpleNamespace(
        device=SimpleNamespace(ep_name=provider, device_type="GPU", ort_handle=handle)
    )
    luid = "0x00000000_0x00000042"
    session = Mock()
    session.get_providers.return_value = [provider, "CPUExecutionProvider"]
    session.get_inputs.return_value = [SimpleNamespace(name="X")]
    session.get_outputs.return_value = [SimpleNamespace(name="Y")]
    inputs = {"X": np.ones((3, 2), dtype="float32")}
    session.run.return_value = [inputs["X"]]
    actual = session.get_session_options.return_value
    actual.get_session_config_entry.side_effect = settings.__getitem__
    schema = {
        "input_names": ["X", "initializer"],
        "input_shapes": [[None, 2], [2]],
        "input_symbolic_shapes": [["N", 2], [2]],
    }
    model = tmp_path / "model.onnx"
    with (
        patch.object(WinMLEPRegistry, "instance") as registry,
        patch.object(ort, "SessionOptions") as make_options,
        patch.object(ort, "InferenceSession", return_value=session) as create,
        patch("winml.modelkit.onnx.get_io_config", return_value=schema),
    ):
        registry.return_value.auto_device.return_value = binding
        outputs, receipt = capture_ort(
            model,
            inputs,
            device="gpu",
            ep=ep,
            device_luid=luid,
            lowering_target=target,
            allow_cpu_fallback=fallback,
        )
    selected = registry.return_value.auto_device.call_args
    assert selected.args[0].ep == provider and selected.args[0].device == "gpu"
    assert selected.kwargs == {"device_luid": luid}
    options = make_options.return_value
    options.add_provider_for_devices.assert_called_once_with([handle], {})
    create.assert_called_once_with(str(model), sess_options=options)
    assert dict(call.args for call in options.add_session_config_entry.call_args_list) == settings
    if target is not None:
        options.add_free_dimension_override_by_name.assert_called_once_with("N", 3)
    session.disable_fallback.assert_called_once()
    session.run.assert_called_once_with(["Y"], inputs)
    assert outputs["Y"] is inputs["X"]
    assert receipt["providers"] == [provider, "CPUExecutionProvider"]
    assert receipt["device_luid"] == luid
    assert receipt["session_config"] == settings
    assert receipt.get("cgc_lowering_target") == target


def test_gpu_capture_rejects_mismatched_adapter_before_opening_model(tmp_path):
    handle = SimpleNamespace(device=SimpleNamespace(metadata={"LUID": "1"}))
    binding = SimpleNamespace(
        device=SimpleNamespace(ep_name="DmlExecutionProvider", device_type="GPU", ort_handle=handle)
    )
    with (
        patch.object(WinMLEPRegistry, "instance") as registry,
        patch.object(ort, "InferenceSession") as create,
    ):
        registry.return_value.auto_device.return_value = binding
        with pytest.raises(ValueError, match="Requested GPU"):
            capture_ort(
                tmp_path / "model.onnx",
                {},
                device="gpu",
                ep="dml",
                device_luid="0x00000000_0x00000042",
            )
    create.assert_not_called()


def test_gpu_without_ep_uses_device_resolver(tmp_path):
    model = tmp_path / "model.onnx"
    selected = EPDeviceTarget(ep="DmlExecutionProvider", device="gpu")
    session = Mock()
    session.get_providers.return_value = [selected.ep]
    session.get_inputs.return_value = session.get_outputs.return_value = []
    session.run.return_value = []
    with (
        patch("winml.modelkit.session.resolve_device", return_value=selected) as resolve,
        patch("winml.modelkit._ort_capture._gpu_session", return_value=(session, {})) as bind,
    ):
        _, receipt = capture_ort(model, {}, device="gpu", ep=None, device_luid="adapter")
    resolve.assert_called_once_with(EPDeviceTarget(ep="auto", device="gpu"))
    bind.assert_called_once_with(model, {}, selected.ep, "adapter", None, None)
    assert receipt["providers"] == [selected.ep]


@pytest.mark.parametrize(
    ("device", "ep", "target", "fallback", "match"),
    [
        ("gpu", "cpu", None, None, "dml or winmlcg"),
        ("gpu", "dml", "auto", None, "CGC lowering targets"),
        ("cpu", "dml", None, None, "CPU capture"),
        ("gpu", "winmlcg", "other", None, "Unsupported CGEP"),
        ("gpu", "dml", None, False, "CPU fallback option"),
    ],
)
def test_capture_rejects_incompatible_targets(tmp_path, device, ep, target, fallback, match):
    with patch.object(ort, "InferenceSession") as create, pytest.raises(ValueError, match=match):
        capture_ort(
            tmp_path / "model.onnx",
            {},
            device=device,
            ep=ep,
            lowering_target=target,
            allow_cpu_fallback=fallback,
        )
    create.assert_not_called()
