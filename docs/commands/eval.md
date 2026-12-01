# winml eval

> Evaluate ONNX, CGC MLIR, or native Hugging Face PyTorch models.

## When to use this

Use `winml eval` to measure how accurately a model performs on real data — especially after quantization, where comparing the quantized model against the floating-point baseline reveals any accuracy regression introduced by precision reduction.

## Synopsis

```bash
$ winml eval [options]
```

## Flags

| Flag | Short | Type | Default | Description |
|---|---|---|---|---|
| `--model` | `-m` | `TEXT` | — | HuggingFace model ID, or path to a local `.onnx` or `.mlir` file. Required (unless `--model-id` is provided directly). |
| `--model-id` | | `TEXT` | — | HuggingFace model ID used for preprocessor and config resolution when `-m` points to an ONNX or MLIR file. |
| `--task` | | `TEXT` | auto-detected | Task name (e.g., `image-classification`). Auto-detected from `--model-id` when not provided. Required when `-m` is an ONNX file and the task cannot be inferred. |
| `--precision` | | `TEXT` | `auto` | Precision used when building the model from a HuggingFace ID. One of `auto`, `fp32`, `fp16`, `int8`, `int16`, or a mixed `w{x}a{y}` spec (e.g., `w8a16`). `fp16`/`fp32` skip quantization. **Ignored** when `-m` is a pre-built `.onnx` file — the precision is already baked in. |
| `--device` | | choice | `auto` | Target device. Choices: `auto`, `npu`, `gpu`, `cpu`. `auto` selects the best available device. Combined with `--precision`, this drives the build when `-m` is a HuggingFace ID. |
| `--device-luid` | | `TEXT` | — | Select a physical GPU for `--input-mode whole` or an adapter for `winml-ort` evaluation. Use the `0xHHHHHHHH_0xLLLLLLLL` value from `winml sys`. |
| `--ep` / `--execution-provider` | | `TEXT` | — | Target ONNX Runtime execution provider when finer control than `--device` is needed. Full names (e.g., `QNNExecutionProvider`, `OpenVINOExecutionProvider`, `VitisAIExecutionProvider`) and aliases (`qnn`, `ov`/`openvino`, `vitis`/`vitisai`) are accepted. |
| `--shape-config` | | `PATH` | — | JSON shape overrides used while auto-generating a Hugging Face export config, for example `{"height": 480, "width": 480}`. Applies only when `-m` is a HuggingFace ID that eval builds; **ignored for pre-built `.onnx` inputs**. |
| `--input-specs` | | `PATH` | — | JSON input tensor specs to merge into the Hugging Face export config. Symbolic string dimensions infer dynamic axes. **Ignored for pre-built `.onnx` inputs**. |
| `--export-config` | | `PATH` | — | JSON ONNX export config overrides (opset version, constant folding, etc.) to merge into the Hugging Face export config. **Ignored for pre-built `.onnx` inputs**. |
| `--dynamic-axes` | | `PATH` | — | JSON dynamic axes mapping for Hugging Face ONNX export, for example `{"input_ids": {"0": "batch", "1": "sequence"}}`. **Ignored for pre-built `.onnx` inputs**. |
| `--runtime` | | `winml-ort\|winml-runtime\|pytorch` | `winml-ort` | Evaluation runtime. `winml-ort` exports Hugging Face checkpoints to ONNX; `winml-runtime` runs ONNX or pre-built CGC MLIR; `pytorch` evaluates the original checkpoint and supports `auto`, `cpu`, or CUDA-backed `gpu` devices. |
| `--backend` | | `ort\|cgc` | `cgc` | `winml-runtime` backend for ONNX inputs. MLIR requires `cgc`. |
| `--dataset` | | `TEXT` | task default | HuggingFace dataset path (e.g., `imagenet-1k`, `nyu-mll/glue`). If omitted, a default dataset is selected based on the task. |
| `--dataset-name` | | `TEXT` | — | Dataset configuration name for multi-config datasets. |
| `--dataset-revision` | | `TEXT` | — | Git revision (branch, tag, or commit) of the dataset to load. Use `refs/convert/parquet` for HF datasets that are only served via the parquet mirror. |
| `--dataset-script` | | `TEXT` | — | Path to a Python script that builds the evaluation dataset locally. Requires `--trust-remote-code`. |
| `--trust-remote-code / --no-trust-remote-code` | | flag | `false` | Allow executing custom code from model repositories or dataset scripts. Required with `--dataset-script`. Use only with trusted sources. |
| `--samples` | | `INTEGER` | `100` | Number of dataset samples to evaluate. |
| `--split` | | `TEXT` | `validation` | Dataset split to use (e.g., `validation`, `test`, `train`). |
| `--shuffle / --no-shuffle` | | flag | `shuffle` | Shuffle the dataset before sampling. Disable with `--no-shuffle` for reproducible sample ordering. |
| `--streaming / --no-streaming` | | flag | `false` | Stream the dataset from the Hub instead of downloading the full split. Useful for large datasets. |
| `--column` | | `TEXT` (multiple) | — | Column mapping as `key=value` pairs (e.g., `--column input_column=image`). Can be specified multiple times. |
| `--label-mapping` | | `PATH` | — | Path to a JSON file mapping dataset label names to the integer class IDs the model emits: `{"label_name": id}`. |
| `--output` | `-o` | `PATH` | — | Write the evaluation result to a JSON file. |
| `--schema` | | flag | `false` | Print the expected dataset schema for the given `--task` and exit. Does not run evaluation. |
| `--mode` | | `onnx` / `compare` | `onnx` | Evaluate a task dataset or compare model output tensors. |
| `--input-data` | | `PATH` | — | Named NPZ inputs for `compare`. |
| `--input-mode` | | `samples` / `whole` | `samples` | How `compare` interprets `--input-data`. `samples` splits the leading axis using the model's batch size. `whole` submits the complete NPZ once per model with its original shapes and dtypes. |
| `--output-data` | | `PATH` | — | Save all named candidate outputs to an NPZ archive. Requires `--input-mode whole`. |
| `--allow-cpu-fallback` / `--no-allow-cpu-fallback` | | flag | ORT default | With `--input-mode whole`, set the candidate's WinMLCG session fallback policy. |
| `--reference` | | `TEXT` | — | Compare with a reference ONNX model. With `--input-mode whole`, supply a local ONNX file. ORT runs the reference on CPU by default. |
| `--reference-device` | | `cpu\|gpu\|npu\|auto` | `cpu` | Device for the reference ONNX model. With `--input-mode whole`, choose an ORT CPU or GPU device. Only valid with `--reference`. |
| `--reference-device-luid` | | `TEXT` | — | Select a physical adapter for the reference ONNX model using its LUID from `winml sys`. Only valid with `--reference`. |
| `--reference-ep` | | `TEXT` | — | Explicit execution provider used for the reference ONNX model, for example `dml`. Only valid with `--reference`. |

## Compare a whole input archive

Use `--mode compare --input-mode whole` when the NPZ represents the exact inputs to one inference. Each array must match its graph input's name, dtype and shape. A scalar stays scalar, and a dynamic batch is passed intact. The local candidate runs once. An optional local ONNX reference runs once on the same tensors. Python configuration uses `input_mode="whole"`. A JSON config accepts `"input_mode": "whole"` in its `eval` section.

Supply `--reference` to compute similarity, `--output-data` to save every named candidate output to an NPZ, or both. The JSON receipt goes to stdout and optionally to `-o`. It records output names, the selected backend and, when an NPZ is written, its SHA-256. Use `--overwrite` to replace existing artifacts.

| Candidate | Options following `winml eval --mode compare --input-mode whole` | Model passed with `-m` |
| --- | --- | --- |
| ORT CPU | `--runtime winml-ort --device cpu --ep cpu` | Source ONNX and its external weights |
| ORT DirectML | `--runtime winml-ort --device gpu --ep dml --device-luid <luid>` | Source ONNX |
| ORT WinMLCG | `--runtime winml-ort --device gpu --ep winmlcg --device-luid <luid>` | Source ONNX |
| WinML Runtime CGC, online | `--runtime winml-runtime --device gpu --backend cgc --device-luid <luid>` | Source ONNX with concrete shapes supplied by the input archive |
| WinML Runtime CGC, offline / Importer | Same Runtime options | Precompiled CGC Output IR, matching `<stem>_metadata.json` and referenced weights |

For WinMLCG, `--allow-cpu-fallback` or `--no-allow-cpu-fallback` selects an explicit ORT session policy. ORT receipts record the providers bound to the session. GPU receipts identify the physical adapter. Online Runtime CGC uses the compiler's default target selection. Precompiled Output IR retains the target chosen at compilation.

For CLI-compiled Output IR, retain its original I/O sidecar and `<stem>_compile.json`. The receipt binds the IR and sidecar hashes. For an independently compiled Output IR, the ordered I/O sidecar must bind that IR through `model_sha256`. These bindings map native output slots to logical tensor names.

To save reusable CPU reference tensors, run the following command.

```powershell
winml eval --mode compare --input-mode whole -m model.onnx --device cpu --ep cpu --input-data inputs.npz --output-data cpu.npz
```

To compare a GPU candidate with a CPU reference, supply the original ONNX file. This command writes just the comparison report.

```powershell
winml eval --mode compare --input-mode whole -m model.onnx --device gpu --ep dml --input-data inputs.npz --reference model.onnx -o comparison.json
```

Add `--output-data dml.npz` to save the GPU tensors from that same inference. To run the reference on a GPU, pass `--reference-device gpu` and an ORT provider such as `--reference-ep dml`. Use `--reference-device-luid` to select its physical GPU independently of the candidate.

With `--input-mode whole`, comparison requires matching output names, shapes and dtypes. A missing output or a non-finite tensor value fails comparison. The JSON report records `"input_mode": "whole"` and `dataset.samples` equals `1`. With a reference, `metrics` uses the usual per-output compare keys for that one invocation, including `cosine_similarity_min` and `mse_mean`. A non-finite metric, such as infinite PSNR for an exact match, is written as JSON `null`. Without a reference, `metrics` is empty.

For benchmarking, `comparison.outputs` contains the cosine for each output and `comparison.whole_model` contains the cosine over all concatenated outputs. If either vector has zero norm, its cosine with the other vector is undefined. The corresponding entry records `cosine_similarity` as `null` and sets `zero_norm` to `reference`, `candidate`, or `both`.

For compatibility with sample-based `compare`, the per-output cosine scores in `metrics` use `1` when both vectors are all zeros and `0` when exactly one vector is all zeros. With one whole input, `cosine_similarity_mean`, `cosine_similarity_min`, and `cosine_similarity_max` each equal that score, and `cosine_similarity_std` is `0`.

## How it works

For dataset evaluation, `winml eval` loads the model and runs the evaluation pipeline via the internal `evaluate` function, then pulls the requested number of samples from a HuggingFace dataset. By default, Hugging Face model IDs and local checkpoints use the `winml-ort` runtime: they are exported to ONNX and evaluated through WinML. Pre-built CGC MLIR artifacts use `winml-runtime`. With `--runtime pytorch`, the task-resolved PyTorch model and stored dtype are preserved and the same dataset preprocessing, evaluator, and metrics run directly against that model. PyTorch `auto` selects CUDA when available and otherwise CPU; `gpu` requires CUDA. The JSON report identifies the effective runtime as `winml-ort`, `winml-runtime`, or `pytorch`.

Python callers can pass an existing model directly with `evaluate(config, pytorch_model=model)`. An explicit `config.model_id` selects the tokenizer or processor; otherwise evaluation infers it from `model.config._name_or_path` and reports an error if neither source is available.

PyTorch text-generation evaluation adapts the checkpoint to the existing causal-LM evaluator contract and reports perplexity without ONNX export. Pre-built ONNX files, composite `role=path` models, GenAI bundles, compare mode, references, and tensor input archives remain on their existing WinML paths. `--runtime pytorch` rejects those forms, along with ONNX build, export, EP, precision, quantization, optimization, analysis, and cache-related options.

## Examples

Evaluate a HuggingFace model using the task-default dataset:

```bash
$ winml eval -m microsoft/resnet-50
```

Evaluate the original Hugging Face PyTorch checkpoint on CPU without ONNX export:

```bash
$ winml eval -m microsoft/resnet-50 --runtime pytorch --device cpu
```

```text
Task:     image-classification
Dataset:  timm/mini-imagenet (test, 100 samples)
Device:   auto

Accuracy: 76.00%

Results saved to: microsoft_resnet-50_eval.json
```

Evaluate a pre-exported ONNX file, providing the source model ID for preprocessing:

```bash
$ winml eval -m model.onnx --model-id microsoft/resnet-50 --dataset timm/mini-imagenet
```

Evaluate a BERT model on the MRPC paraphrase task with column remapping:

```bash
$ winml eval -m Intel/bert-base-uncased-mrpc --dataset nyu-mll/glue --dataset-name mrpc --column input_column=sentence1 --column second_input_column=sentence2 --samples 500
```

Compare an ONNX candidate against its Hugging Face reference using an NPZ archive whose keys match the candidate's input names. `--input-mode samples` is the default. A model with a dynamic batch runs one row at a time. A fixed batch groups rows by the model's batch size and drops an incomplete final batch with a warning.

```bash
$ winml eval --mode compare --input-mode samples -m model.onnx --model-id microsoft/resnet-50 --input-data inputs.npz
```

Compare two ONNX files directly (e.g. an fp32 baseline vs a quantized build), reporting per-output tensor-similarity metrics on identical random inputs — no `--model-id` or dataset needed:

```bash
$ winml eval --mode compare -m quantized.onnx --reference baseline.onnx
```

Compare a candidate running on DML with an ONNX reference running on CPU:

```bash
$ winml eval --mode compare -m candidate.onnx --device gpu --ep dml --reference baseline.onnx
```

Select a specific DML GPU for the candidate using its LUID from `winml sys`:

```bash
$ winml eval --mode compare -m candidate.onnx --device gpu --ep dml \
    --device-luid 0x00000000_0x00012C8B --reference baseline.onnx
```

The LUID pins only the candidate model. The reference continues to use
`--reference-device`, `--reference-device-luid`, and `--reference-ep`. If a
selected adapter cannot initialize, eval fails instead of silently retrying
that model on CPU.

Pin the candidate and reference to different physical GPUs:

```bash
$ winml eval --mode compare -m candidate.onnx --device gpu --ep dml \
    --device-luid 0x00000000_0x00012C8B --reference baseline.onnx \
    --reference-device gpu --reference-ep dml \
    --reference-device-luid 0x00000000_0x00015A31
```

Check what dataset columns are expected before running, then remap them to match your dataset:

```bash
$ winml eval --schema --task text-classification
```

```text
Input schema for text-classification models
==================================================

--column option schema

Evaluating needs a dataset with the following columns:
  input_column
      input text (default: text)
  label_column
      class label (ClassLabel or integer) (default: label)
  second_input_column
      second text for sentence-pair tasks (optional) (default: None)

Override any default with --column:
  --column input_column=<your_text_column>
  --column label_column=<your_label_column>
  --column second_input_column=<your_pair_column>
```

The GLUE SST-2 dataset uses `sentence` instead of the default `text` column, so remap it with a single `--column` override:

```bash
$ winml eval -m distilbert/distilbert-base-uncased-finetuned-sst-2-english --dataset nyu-mll/glue --dataset-name sst2 --column input_column=sentence --samples 500
```

Evaluate against a custom dataset whose label names differ from the model's class IDs. The `--label-mapping` flag points to a JSON file whose **keys are the label name strings as they appear in the dataset** and whose **values are the integer class IDs the model emits**. For example, ResNet-50 outputs ImageNet-1k class IDs (`0`–`999`), so if your custom dataset uses readable strings like `"tabby cat"` or `"golden retriever"`, `labels.json` translates each dataset label to the corresponding ImageNet ID the model predicts:

```json
{
  "tabby cat": 281,
  "Egyptian cat": 285,
  "golden retriever": 207
}
```

```bash
$ winml eval -m microsoft/resnet-50 --dataset my-org/my-pets-dataset --label-mapping labels.json -o results/resnet_eval.json
```

Evaluate a composite model from pre-exported ONNX files. Some tasks (e.g., `image-to-text`, encoder-decoder, dual-encoder) split the model across multiple ONNX files, one per role. Pass `-m` once per role as `<role>=<path>.onnx` and supply `--model-id` so the preprocessor and tokenizer can be resolved. Run `winml eval --schema --task image-to-text` to see the expected roles for a task:

```bash
$ winml eval -m encoder=encoder.onnx -m decoder=decoder.onnx --model-id microsoft/trocr-base-printed
```

## Model build cache

Evaluation reuses persistent model build artifacts by default. Pass
`--no-use-cache` for a fresh build in a temporary directory, or `--rebuild` for
a fresh build that replaces the persistent cache entry.

For a pre-built ONNX input, cache controls apply only when
`--no-skip-build` is set. The CLI warns when an explicit cache control has no
effect because no model build runs. GenAI's runtime `_compiled/` artifacts are
a separate cache and are not currently governed by these model build cache
controls. Explicit build
or cache controls on a GenAI bundle produce a warning that distinguishes the
model-build pipeline from the runtime compilation cache.

## Common pitfalls

- **Dataset evaluation requires a model ID for a local ONNX.** Supply `--model-id` for preprocessing and label vocabulary. Runs with `--input-mode whole` and direct two-ONNX comparisons use the model's tensor inputs and outputs directly.
- **The task-default dataset may not match every model.** A default dataset cannot fit every model. Classification and detection models in particular need a dataset whose label space and domain match what the model was trained on — using the default may produce misleadingly low scores, missing-label errors, or a dataset-schema error. Always pass `--dataset` (and `--label-mapping` if needed) when evaluating a model whose label space or domain differs from the task default.
- **Some dataset requires Hub credentials for gated datasets.** Some datasets (e.g., `imagenet-1k`) require a HuggingFace account with accepted terms of use. Log in with `huggingface-cli login` before running eval on gated data.
- **`--shuffle` is on by default.** The random 100-sample slice changes between runs unless you pass `--no-shuffle`. Use `--no-shuffle` when comparing two model variants to ensure they see identical samples.
- **`--streaming` skips the local cache.** Streaming mode avoids downloading the full split but prevents random shuffling on large datasets. For reproducible evaluation, download the split once and omit `--streaming`.
- **Export overrides only apply when eval builds from a HuggingFace ID.** `--shape-config`, `--input-specs`, `--export-config`, and `--dynamic-axes` shape the ONNX export that `eval` generates when `-m` is a HuggingFace model ID. When `-m` is a pre-built `.onnx` file, there is no export step, so these flags are ignored and the command prints a warning.
- **The PyTorch runtime accepts only Hugging Face checkpoints.** `--runtime pytorch` cannot be combined with ONNX files, composite models, GenAI bundles, compare/reference/input-data modes, EP or adapter LUID selection, or ONNX build/export controls. Use `--device cpu`, `--device gpu` with CUDA, or `--device auto`.
- **Column names vary across datasets.** If the evaluator raises a missing-column error, run `winml eval --schema --task <task>` to inspect the expected schema and use `--column` to remap dataset field names to the expected names.

## See also

- [winml perf](perf.md) — measure latency and throughput on the same model
- [winml build](build.md) — produce the quantized artifact to evaluate
- [Quantization & QDQ](../concepts/quantization.md) — why accuracy validation after quantization matters
- [ONNX & Execution Providers](../concepts/eps-and-devices.md) — understand the `--device` option
