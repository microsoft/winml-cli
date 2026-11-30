# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""One untimed inference using the selected ORT execution provider and device."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._tensor_inputs import validate_input_names
from .utils.constants import normalize_ep_name


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import onnxruntime as ort


def _gpu_session(
    model: Path,
    inputs: dict[str, np.ndarray],
    provider: str,
    device_luid: str | None,
    lowering_target: str | None,
    allow_cpu_fallback: bool | None,
) -> tuple[ort.InferenceSession, dict[str, Any]]:
    import onnxruntime as ort

    from .session import EPDeviceTarget, WinMLEPRegistry, resolve_device
    from .sysinfo import get_ep_device_luid

    if provider not in ("DmlExecutionProvider", "WinMLCGExecutionProvider"):
        raise ValueError("ORT GPU capture requires the dml or winmlcg execution provider.")
    if lowering_target is not None and provider != "WinMLCGExecutionProvider":
        raise ValueError("CGC lowering targets require the WinMLCG execution provider.")
    if allow_cpu_fallback is not None and provider != "WinMLCGExecutionProvider":
        raise ValueError("The CPU fallback option requires the WinMLCG execution provider.")
    if lowering_target not in (None, "auto", "dml", "disable-d3d12"):
        raise ValueError(f"Unsupported CGEP lowering target: {lowering_target!r}.")

    target = resolve_device(EPDeviceTarget(ep=provider, device="gpu"))
    binding = WinMLEPRegistry.instance().auto_device(target, device_luid=device_luid)
    device = binding.device
    luid = get_ep_device_luid(device.ort_handle)
    if device.ep_name != provider or device.device_type != "GPU" or not luid:
        raise ValueError(f"Cannot verify a physical GPU binding for {provider}.")
    if device_luid is not None and luid.casefold() != device_luid.casefold():
        raise ValueError(f"Requested GPU {device_luid}, but {provider} bound {luid}.")

    options = ort.SessionOptions()
    settings = {}
    if provider == "WinMLCGExecutionProvider":
        from .onnx import get_io_config
        from .session.runtime_session import _symbolic_dimensions_for_inputs

        schema = get_io_config(model)
        # Older ONNX graphs may list constant initializers as graph inputs. Only the
        # supplied feed can specialize a symbolic axis. ORT's required inputs are
        # checked against the actual session below.
        supplied = [i for i, name in enumerate(schema["input_names"]) if name in inputs]
        schema = {
            key: [schema[key][i] for i in supplied]
            for key in ("input_names", "input_shapes", "input_symbolic_shapes")
        }
        shapes = {name: tensor.shape for name, tensor in inputs.items()}
        for name, extent in _symbolic_dimensions_for_inputs(schema, shapes).items():
            options.add_free_dimension_override_by_name(name, extent)
        if lowering_target is not None:
            settings["ep.winmlcgexecutionprovider.compile_target_flags"] = (
                "0" if lowering_target == "auto" else "1"
            )
    if allow_cpu_fallback is not None:
        settings["session.disable_cpu_ep_fallback"] = "0" if allow_cpu_fallback else "1"
    for key, value in settings.items():
        options.add_session_config_entry(key, value)
    options.add_provider_for_devices([device.ort_handle], {})
    session = ort.InferenceSession(str(model), sess_options=options)
    actual = session.get_session_options()
    for key, value in settings.items():
        if actual.get_session_config_entry(key) != value:
            raise ValueError(f"ORT session did not retain the requested setting {key}={value}.")
    binding_info: dict[str, Any] = {
        "device_luid": luid,
        "session_config": settings,
        "graph_optimization_level": actual.graph_optimization_level.name,
        "intra_op_num_threads": actual.intra_op_num_threads,
    }
    if lowering_target is not None:
        binding_info["cgc_lowering_target"] = "auto" if lowering_target == "auto" else "dml"
    return session, binding_info


def capture_ort(
    model: Path,
    inputs: dict[str, np.ndarray],
    *,
    device: str,
    ep: str | None,
    device_luid: str | None = None,
    lowering_target: str | None = None,
    allow_cpu_fallback: bool | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return every graph output and the provider/device binding for the single run."""
    import onnxruntime as ort

    if model.suffix.lower() != ".onnx":
        raise ValueError("ORT capture requires a local .onnx model.")
    ep = ep or ("cpu" if device == "cpu" else "auto")
    if device == "auto" or ep == "auto":
        from .session import EPDeviceTarget, resolve_device

        target = resolve_device(EPDeviceTarget(ep=ep, device=device))
        device, ep = target.device, target.ep
    provider = normalize_ep_name(ep)
    if device == "cpu":
        if provider != "CPUExecutionProvider" or any(
            arg is not None for arg in (device_luid, lowering_target, allow_cpu_fallback)
        ):
            raise ValueError("CPU capture requires the CPU EP and accepts no GPU options.")
        session = ort.InferenceSession(str(model), providers=[provider])
        binding: dict[str, Any] = {}
    elif device == "gpu":
        session, binding = _gpu_session(
            model, inputs, provider, device_luid, lowering_target, allow_cpu_fallback
        )
    else:
        raise ValueError("ORT capture requires CPU or a GPU with an explicit execution provider.")

    # Prevent a runtime EP failure from triggering another inference on a different EP.
    session.disable_fallback()
    providers = session.get_providers()
    expected = [[provider]]
    if device == "gpu":
        expected.append([provider, "CPUExecutionProvider"])
    if providers not in expected:
        raise ValueError(f"Requested {provider}, but ONNX Runtime bound {providers}.")
    validate_input_names(inputs, [node.name for node in session.get_inputs()])
    names = [node.name for node in session.get_outputs()]
    # The raw ORT call checks shape and dtype without casting or slicing the input arrays.
    outputs = dict(zip(names, session.run(names, inputs), strict=True))
    return outputs, {"runtime": "winml-ort", "device": device, "providers": providers, **binding}
