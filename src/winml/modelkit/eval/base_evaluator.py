# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Base WinML evaluator class."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from ..utils.eval_utils import DatasetValidationError, validate_dataset_columns


if TYPE_CHECKING:
    from datasets import Dataset
    from transformers.pipelines.base import Pipeline

    from .config import DatasetConfig, WinMLEvaluationConfig

logger = logging.getLogger(__name__)


def _load_local_split(path: str, split: str) -> Dataset:
    """Load a saved dataset, selecting the requested split from a DatasetDict."""
    from datasets import DatasetDict, load_from_disk

    dataset = load_from_disk(path)
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise DatasetValidationError(
                f"Local dataset has no split {split!r}; available splits: {sorted(dataset)}."
            )
        dataset = dataset[split]
    return cast("Dataset", dataset)


def _ensure_evaluate_transformers_compat() -> None:
    """Restore the TensorFlow model marker expected by ``evaluate``."""
    import transformers

    if hasattr(transformers, "TFPreTrainedModel"):
        return

    class TFPreTrainedModel:
        pass

    lazy_objects = getattr(transformers, "_objects", None)
    if isinstance(lazy_objects, dict):
        lazy_objects["TFPreTrainedModel"] = TFPreTrainedModel
    else:
        transformers.__dict__["TFPreTrainedModel"] = TFPreTrainedModel


class WinMLEvaluator:
    """Base evaluator. Loads dataset, creates pipeline, runs HF evaluator."""

    # Custom scoring loops can skip rows or consume token blocks instead of samples.
    _evaluated_samples: int | None = None

    def __init__(
        self,
        config: WinMLEvaluationConfig,
        model: Any,
    ) -> None:
        self.model = model
        self.config = config
        self.data = self.prepare_data()
        self.pipe = self.prepare_pipeline()

    def compute(self) -> dict[str, Any]:
        """Run evaluation and return metrics."""
        import inspect

        _ensure_evaluate_transformers_compat()
        from evaluate import evaluator

        logger.info("Running evaluation...")
        task_evaluator = evaluator(self.config.task)

        kwargs: dict[str, Any] = {
            "model_or_pipeline": self.pipe,
            "data": self.data,
            "label_mapping": getattr(self.model.config, "label2id", None),
            **self.config.dataset.columns_mapping,
        }

        sig = inspect.signature(task_evaluator.compute)
        has_var_keyword = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_var_keyword:
            supported = set(sig.parameters)
            for key in set(kwargs) - supported:
                if key in self.config.dataset.columns_mapping:
                    logger.warning(
                        "Column mapping '%s' not supported by %s evaluator; ignoring.",
                        key,
                        self.config.task,
                    )
                kwargs.pop(key)

        metrics = task_evaluator.compute(**kwargs)
        self._evaluated_samples = len(self.data)
        return cast("dict[str, Any]", metrics)

    def prepare_data(self) -> Dataset:
        """Load dataset, shuffle, sample, and align labels."""
        from pathlib import Path

        from datasets import Dataset, load_dataset

        ds = self.config.dataset
        logger.info(
            "Loading dataset: %s (name=%s, split=%s, samples=%s)",
            ds.path,
            ds.name,
            ds.split,
            ds.samples,
        )
        try:
            ds_path = Path(ds.path).expanduser() if ds.path else None
            if ds_path and ds_path.is_dir():
                dataset = _load_local_split(str(ds_path), ds.split)
            else:
                dataset = load_dataset(
                    ds.path,
                    name=ds.name,
                    split=ds.split,
                    streaming=ds.streaming,
                    revision=ds.revision,
                )
        except Exception as e:
            raise DatasetValidationError(
                f"Failed to load dataset '{ds.path}' (name={ds.name!r}, split='{ds.split}'): {e}",
            ) from e

        if ds.shuffle:
            dataset = dataset.shuffle(seed=ds.seed)
        # Saved splits are indexable even when streaming is requested. Their take() can overrun.
        if ds.streaming and not isinstance(dataset, Dataset):
            dataset = Dataset.from_list(list(dataset.take(ds.samples)), features=dataset.features)
        else:
            actual_samples = min(ds.samples, len(dataset))
            if actual_samples < ds.samples:
                logger.warning(
                    "Requested %d samples but dataset has %d. Using all.",
                    ds.samples,
                    len(dataset),
                )
            dataset = dataset.select(range(actual_samples))

        assert self.config.task is not None, "config.task is required for evaluation"
        validate_dataset_columns(
            dataset,
            self.config.task,
            self.config.dataset.columns_mapping,
        )
        return self.align_labels(dataset, ds)

    def prepare_pipeline(self) -> Pipeline:
        """Create HF pipeline for inference. Subclasses override to configure."""
        from ..inference.pipeline import create_pipeline

        assert self.config.task is not None, "config.task is required to build pipeline"
        return cast(
            "Pipeline",
            create_pipeline(
                self.config.task,
                self.model,
                self.config.model_id,
                device=self.config.pipeline_device,
                trust_remote_code=self.config.trust_remote_code,
            ),
        )

    def _fixed_seq_length(self) -> int | None:
        """Return the model's fixed sequence length, or ``None`` if dynamic.

        Scan for a 2-D input with an integer sequence dimension, matching
        the shared pipeline factory. Ignore image tensors and other ranks
        so an unrelated input axis cannot become the tokenizer length.
        """
        io_config = getattr(self.model, "io_config", None) or {}
        shapes = io_config.get("input_shapes") or [[]]
        for shape in shapes:
            if len(shape) == 2 and isinstance(shape[1], int):
                return shape[1]
        return None

    def _pad_or_truncate(self, encoding: Any, tokenizer: Any) -> Any:
        """Resize tokenized inputs to the model's fixed sequence length.

        No-op for dynamic-shape models. Otherwise truncates over-length
        tensors and delegates padding to the tokenizer.
        """
        seq_len = self._fixed_seq_length()
        if seq_len is None:
            return encoding
        for key, tensor in list(encoding.items()):
            if hasattr(tensor, "shape") and tensor.dim() >= 2 and tensor.shape[1] > seq_len:
                encoding[key] = tensor[:, :seq_len]
        return tokenizer.pad(
            encoding,
            padding="max_length",
            max_length=seq_len,
            return_tensors="pt",
        )

    def align_labels(self, dataset: Dataset, ds_config: DatasetConfig) -> Dataset:
        """Align dataset labels and filter unsupported IDs.

        Label mapping priority: user-provided > known dataset > model.label2id.
        Only applies to ClassLabel columns (not Sequence or dict).
        Derived classes can override for task-specific behavior.
        """
        try:
            label_column = ds_config.columns_mapping.get("label_column", "label")
            if label_column not in dataset.column_names:
                return dataset

            from datasets import ClassLabel

            if not isinstance(dataset.features[label_column], ClassLabel):
                return dataset

            label_map = self._get_label_mapping(ds_config)
            if not label_map:
                return dataset

            dataset = dataset.align_labels_with_mapping(
                label_map,
                label_column,
            )
            logger.info("Dataset labels aligned for %s.", ds_config.path)
            return self._filter_unsupported_labels(dataset, label_column)
        except (ValueError, KeyError) as e:
            raise DatasetValidationError(
                f"label alignment failed for dataset '{ds_config.path}': {e}",
            ) from e

    def _get_label_mapping(self, ds_config: DatasetConfig) -> dict | None:
        """Resolve label mapping: user-provided > known dataset > model.label2id."""
        from ..datasets.label_utils import get_label_mapping, should_align_labels

        if ds_config.label_mapping:
            return ds_config.label_mapping
        if ds_config.path and should_align_labels(ds_config.path):
            return get_label_mapping(ds_config.path)
        return getattr(self.model.config, "label2id", None)

    def _filter_unsupported_labels(self, dataset: Dataset, label_column: str) -> Dataset:
        """Filter rows whose label ID is not in model's id2label."""
        id2label = getattr(self.model.config, "id2label", None)
        if not id2label:
            return dataset

        supported_ids = {int(k) for k in id2label}
        original_count = len(dataset)
        dataset = dataset.filter(lambda row: row[label_column] in supported_ids)

        if len(dataset) == 0:
            raise DatasetValidationError(
                "No samples remain after label filtering. "
                "Dataset and model labels have no overlap.",
            )

        if len(dataset) < original_count:
            logger.warning(
                "Filtered %d → %d rows (unsupported label IDs removed).",
                original_count,
                len(dataset),
            )
        return dataset
