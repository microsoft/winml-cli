# winml capture

Use `winml capture` to save every output of a local ONNX graph after one untimed CPU inference. The archive can serve as a numerical reference or supply tensors to a downstream model. Keep any external weights at the paths referenced by the ONNX file.

## Example

```powershell
winml capture -m model.onnx --input-data inputs.npz --ep cpu -o outputs.npz
```

Each entry in `inputs.npz` must use the model input name, shape and dtype. Capture passes the entire feed to ONNX Runtime in one invocation, including the original batch dimensions. Missing or unexpected names and incompatible dtypes cause an error. Capture uses tensor arrays that NumPy can read and write with pickle disabled.

The output archive contains one array per graph output, preserving its name, shape and dtype. On success, standard output contains a JSON object with `providers` (the session's actual provider list), `output_names` and `output` (the archive path). An inference or write failure exits with an error and does not publish a partial archive.

```python
import numpy as np

with np.load("outputs.npz", allow_pickle=False) as outputs:
    for name in outputs.files:
        tensor = outputs[name]
        print(name, tensor.shape, tensor.dtype)
```

## Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-m`, `--model` | Required | Path to the local ONNX model. |
| `--input-data` | Required | NPZ archive of named input tensors. |
| `--ep` | `cpu` | Select the ONNX Runtime CPU execution provider. Accepts `cpu` or `CPUExecutionProvider`. |
| `-o`, `--output` | Required | Path for the output NPZ archive. |
| `--overwrite` | Off | Replace an existing output archive after the new capture succeeds. |
