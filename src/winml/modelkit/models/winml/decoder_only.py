# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""WinML Decoder-Only composite model.

Class hierarchy::

    WinMLCompositeModel(PreTrainedModel)          — multi-component base
      └─ WinMLDecoderOnlyModel(GenerationMixin)  — prefill + gen with WinMLCache
           └─ WinMLQwen3Model                    — Qwen3 tasks + generation config

How it works:

1. ``@register_composite_model("qwen3", "text-generation")`` hooks into
   ``winml config`` so that ``winml config -m Qwen/Qwen3-0.6B --task text-generation``
   generates ``qwen_decoder_prefill.json`` + ``qwen_decoder_gen.json``.

2. ``from_pretrained()`` builds each component via ``WinMLAutoModel``
   independently.  Sub-models are registered as ``WinMLModelForGenericTask``
   (via ``register_specialization``) so their raw ONNX outputs (logits + KV)
   are returned as-is — task-specific wrappers like
   ``WinMLModelForFeatureExtraction`` would discard the KV outputs.

3. ``forward()`` is called by ``GenerationMixin.generate()`` on each step:

   - **Prefill** (``input_ids`` has multiple tokens): chunks into
     ``prefill_seq_len`` pieces and runs the prefill ONNX model in a loop.
     Pads the first chunk when safe and writes only real tokens' KV
     into the cache. Returns logits for ALL real
     positions ``[1, seq_len, vocab]`` — matches HF convention, enabling
     both generation (last-token selection) and perplexity evaluation
     (shifted cross-entropy over all positions).

   - **Generation** (``input_ids`` has 1 token): runs the gen ONNX model
     with the single token + full KV cache buffer as input.

4. KV cache is cache-agnostic — ``WinMLDecoderOnlyModel`` delegates mask
   construction, position encoding, and cache writes to the ``WinMLCache``
   subclass.  Two implementations ship:
   ``WinMLStaticCache`` (ScatterElements/``index_copy_``) and
   ``WinMLSlidingWindowCache`` (Slice+Concat FIFO).  ``WinMLQwen3Model``
   selects the sliding-window variant.  The cache persists across
   ``generate()`` steps via ``CausalLMOutputWithPast.past_key_values``.

5. ``prepare_inputs_for_generation()`` handles a subtle interaction with
   ``GenerationMixin``: on the FIRST call, GenerationMixin may pass an
   auto-created ``DynamicCache`` (empty).  We detect this (not a
   ``WinMLCache`` or empty) and pass the full prompt through for prefill
   rather than trimming to the last token.  On subsequent calls with a
   populated ``WinMLCache``, we trim to the last token as usual.

Design principles (same as composite_model.py):

- ONNX I/O names and shapes are read from ``io_config``, never hardcoded.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import torch
from optimum.utils.input_generators import DummyInputGenerator
from transformers.generation.utils import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .composite_model import WinMLCompositeModel


if TYPE_CHECKING:
    from transformers import Cache, PretrainedConfig

    from .kv_cache import WinMLCache

logger = logging.getLogger(__name__)


# =========================================================================
# DecoderOnlyInputGenerator — shared dummy input generator
# =========================================================================


class DecoderOnlyInputGenerator(DummyInputGenerator):  # type: ignore[misc]  # optimum/transformers base is untyped
    """Generates base inputs for decoder-only models with static KV cache.

    Produces ``input_ids``, ``attention_mask``, ``position_ids``, and
    ``cache_position``.  Reads ``vocab_size``, ``max_cache_len``, and
    ``seq_len`` from the ``NormalizedConfig``.

    ``seq_len`` controls the input token count and is read from
    ``normalized_config.seq_len`` (falls back to ``_default_seq_len``).
    Subclasses override the default for prefill vs generation:

    - ``DecoderOnlyPrefillInputGenerator``: ``_default_seq_len = 64``
    - ``DecoderOnlyInputGenerator`` (base / gen): ``_default_seq_len = 1``

    To override at config time, set ``config.seq_len = N`` on the HF config.
    """

    SUPPORTED_INPUT_NAMES = (
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache_position",
        "position_id",
    )

    _default_seq_len: int = 1

    def __init__(
        self,
        task: str,
        normalized_config: Any,
        batch_size: int = 1,
        seq_len: int | None = None,
        max_cache_len: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.batch_size = batch_size
        self.vocab_size = normalized_config.vocab_size
        self.max_cache_len = max_cache_len or normalized_config.max_cache_len
        self.seq_len: int = seq_len or cast(
            "int", getattr(normalized_config, "seq_len", self._default_seq_len)
        )

    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ) -> torch.Tensor:
        """Generate a dummy tensor for the given input name."""
        if input_name == "input_ids":
            # optimum's DummyInputGenerator is untyped, so random_int_tensor returns Any.
            return cast(
                "torch.Tensor",
                self.random_int_tensor(
                    (self.batch_size, self.seq_len),
                    max_value=self.vocab_size,
                    framework=framework,
                    dtype=int_dtype,
                ),
            )
        if input_name == "attention_mask":
            mask = torch.zeros(self.batch_size, self.max_cache_len, dtype=torch.int64)
            mask[:, : self.seq_len] = 1
            return mask
        if input_name == "position_ids":
            return torch.arange(self.seq_len, dtype=torch.int64).unsqueeze(0)
        if input_name == "cache_position":
            return torch.arange(self.seq_len, dtype=torch.int64)
        if input_name == "position_id":
            return torch.arange(self.seq_len, dtype=torch.int64)
        raise ValueError(f"Unknown input: {input_name}")


class DecoderOnlyPrefillInputGenerator(DecoderOnlyInputGenerator):
    """Prefill variant with ``_default_seq_len = 64``."""

    _default_seq_len: int = 64


# =========================================================================
# WinMLDecoderOnlyModel — prefill + gen with WinMLCache
# =========================================================================


class WinMLDecoderOnlyModel(WinMLCompositeModel, GenerationMixin):
    """Decoder-only composite model with HF GenerationMixin support.

    Expects sub-components ``"decoder_prefill"`` and ``"decoder_gen"`` in
    ``_SUB_MODEL_CONFIG``.  Provides the full interface required by
    ``GenerationMixin.generate()`` for decoder-only models with static KV cache.

    Input/output names and shapes are read from ONNX I/O metadata.
    """

    main_input_name = "input_ids"
    base_model_prefix = ""
    _is_stateful = False
    _supports_cache_class = False

    def __init__(
        self,
        sub_models: dict[str, Any],
        config: PretrainedConfig,
        device: str = "cpu",
    ) -> None:
        super().__init__(sub_models, config, device)
        self._prefill_model = sub_models["decoder_prefill"]
        self._gen_model = sub_models["decoder_gen"]

        # Build {name: shape} lookups from ONNX I/O metadata
        prefill_io = self._prefill_model.io_config
        self._prefill_expected = dict(
            zip(
                prefill_io.get("input_names", []),
                prefill_io.get("input_shapes", []),
                strict=False,
            )
        )
        gen_io = self._gen_model.io_config
        self._gen_expected = dict(
            zip(gen_io.get("input_names", []), gen_io.get("input_shapes", []), strict=False)
        )

        # Cache geometry from gen model's KV input shape
        self._max_cache_len = self._gen_expected["past_0_key"][2]
        self._num_kv_heads = self._gen_expected["past_0_key"][1]
        self._head_dim = self._gen_expected["past_0_key"][3]
        self._num_kv_layers = sum(
            1 for n in self._gen_expected if n.startswith("past_") and n.endswith("_key")
        )
        # Resolve KV cache dtype from ONNX input types (fp32 or fp16)
        gen_type_map = dict(
            zip(gen_io.get("input_names", []), gen_io.get("input_types", []), strict=False)
        )
        import numpy as np

        if "past_0_key" not in gen_type_map:
            raise KeyError(
                "'past_0_key' is missing from the decoder ONNX input type map; "
                "cannot derive KV cache dtype. Verify the decoder ONNX was built with "
                "PastKeyValueInputGenerator."
            )
        _np_dtype = gen_type_map["past_0_key"]
        self._kv_dtype = torch.from_numpy(np.zeros(1, dtype=_np_dtype)).dtype

        # Prefill chunk size
        self._prefill_seq_len = self._prefill_expected["input_ids"][1]

    # ----- Cache + GenerationMixin interface -----

    @classmethod
    def get_cache_class(cls) -> type[WinMLCache]:
        """Return the WinMLCache subclass. Subclasses must override."""
        raise NotImplementedError

    def _resolve_cache(self, past_key_values: Any) -> Any:
        """Unwrap or create WinMLCache for this generation step.

        1. Unwrap EncoderDecoderCache wrapper (GenerationMixin may add it even for
           decoder-only models in rare paths; handled here for symmetry with
           encoder_decoder.py).
        2. If already a WinMLCache, return directly.
        3. Otherwise create a fresh one and reset it.
        """
        from .kv_cache import WinMLCache

        # (1) Unwrap EncoderDecoderCache — never received by decoder-only models
        # under the current GenerationMixin flow, but mirroring encoder_decoder.py's
        # defensive unwrap keeps the two _resolve_cache paths symmetric.
        if hasattr(past_key_values, "self_attention_cache"):
            past_key_values = past_key_values.self_attention_cache

        # (2) Already our cache — return as-is
        if isinstance(past_key_values, WinMLCache):
            return past_key_values

        kv_shape = [1, self._num_kv_heads, self._max_cache_len, self._head_dim]
        cache = self.get_cache_class().create(self.config, kv_shape, self._kv_dtype)
        cache.reset()
        return cache

    def can_generate(self) -> bool:  # noqa: D102
        return True

    def prepare_inputs_for_generation(  # type: ignore[override]  # GenerationMixin's base signature differs; static-cache flow
        self,
        input_ids: torch.LongTensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build inputs for each generate() step."""
        from .kv_cache import WinMLCache

        if isinstance(past_key_values, WinMLCache) and past_key_values.get_seq_length() > 0:
            input_ids = cast("torch.LongTensor", input_ids[:, -1:])
        else:
            past_key_values = None
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
        }

    # ----- Forward -----

    def forward(  # type: ignore[override]  # HF-pipeline base uses generic **kwargs; task-specific signature
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Run prefill or gen with static KV cache.

        Called by ``GenerationMixin.generate()`` on each step:
        - First call: ``input_ids`` is the full prompt → prefill (chunked).
        - Subsequent calls: ``input_ids`` is 1 token → gen.

        Args:
            input_ids: Token IDs ``[batch, seq_len]``.
            past_key_values: ``WinMLCache`` from previous step (None on first call).
            attention_mask: Not used directly — rebuilt from cache occupancy.
            **kwargs: Absorbed for GenerationMixin compatibility.

        Returns:
            CausalLMOutputWithPast with logits and updated ``WinMLCache``.
        """
        cache = self._resolve_cache(past_key_values)

        seq_len = input_ids.shape[1]
        if seq_len > 1:
            logits = self._run_prefill(input_ids, cache)
        else:
            logits = self._run_gen(input_ids, cache)

        # transformers' Output fields are annotated FloatTensor (legacy, over-narrow);
        # the ONNX session returns a real float Tensor.
        return CausalLMOutputWithPast(
            logits=cast("torch.FloatTensor", logits),
            past_key_values=cache,
        )

    # ----- Prefill (chunked) -----

    def _run_prefill(self, input_ids: torch.Tensor, cache: Any) -> torch.Tensor:
        """Run prefill model in a loop over chunks of ``prefill_seq_len``.

        Returns logits for ALL real input positions ``[1, seq_len, vocab_size]``.
        """
        from .kv_cache import WinMLStaticCache

        seq_len = input_ids.shape[1]
        all_logits: list[torch.Tensor] = []

        # Put the short chunk first. Static caches can right-pad it whenever
        # the full write fits. FIFO left padding would separate existing history
        # from the new tokens, so it is safe only on an empty cache.
        width = self._prefill_seq_len
        available = max(0, self._max_cache_len - cache.step)
        prefill_len = min(seq_len, available)
        if available < width or (cache.step and not isinstance(cache, WinMLStaticCache)):
            prefill_len -= prefill_len % width
        first = prefill_len % width or width
        for end in range(first, prefill_len + 1, width):
            start = max(0, end - width)
            chunk_len = end - start

            padded_ids, position_ids, pad_len = cache.prepare_prefill_chunk(
                input_ids[:, start:end],
                cache.step,
                width,
            )
            attn_mask = cache.build_decoder_mask(self._max_cache_len, chunk_len)

            feeds: dict[str, Any] = {
                "input_ids": padded_ids,
                "attention_mask": attn_mask,
                "position_ids": position_ids,
            }
            # NOTE: currently dead for Qwen3 (cache_position is not in the Qwen
            # prefill ONNX inputs). Kept defensively for future decoder-only
            # models whose OnnxConfig declares cache_position; see the
            # StaticCache switching instructions at the top of hf/qwen.py for
            # the position-alignment caveat before activating this branch.
            if "cache_position" in self._prefill_expected:
                feeds["cache_position"] = position_ids.squeeze(0)
            for i in range(self._num_kv_layers):
                feeds[f"past_{i}_key"] = cache.layers[i].keys.detach()
                feeds[f"past_{i}_value"] = cache.layers[i].values.detach()

            outputs = self._prefill_model(**feeds)

            # Slice out padding — real tokens are at [pad_len : pad_len+chunk_len]
            real = slice(pad_len, pad_len + chunk_len)
            all_logits.append(outputs["logits"][:, real, :])

            # Strip padding KV before updating cache so step advances by
            # chunk_len (not prefill_seq_len).
            real_outputs = {k: v for k, v in outputs.items() if not k.startswith("present_")}
            for k, v in outputs.items():
                if k.startswith("present_"):
                    t = v if isinstance(v, torch.Tensor) else torch.tensor(v)
                    real_outputs[k] = t[:, :, real, :]
            cache.update_all_layers(real_outputs)

        # Append remaining tokens individually when a full write would exceed
        # capacity or displace history needed by earlier queries in the chunk.
        all_logits.extend(
            self._run_gen(input_ids[:, i : i + 1], cache) for i in range(prefill_len, seq_len)
        )

        return torch.cat(all_logits, dim=1)

    # ----- Generation (single token) -----

    def _run_gen(self, input_ids: torch.Tensor, cache: Any) -> torch.Tensor:
        """Run gen model for a single token. Returns logits ``[1, 1, vocab_size]``."""
        fc = cache.step
        attn_mask = cache.build_decoder_mask(self._max_cache_len)

        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "position_ids": torch.tensor([[fc]], dtype=torch.int64),
        }
        # NOTE: see the matching note in `_run_prefill` above. Currently dead
        # for Qwen3 (cache_position is not in the gen ONNX inputs). Kept for
        # future decoder-only models that declare cache_position in their
        # OnnxConfig; activate with care re: the position-alignment caveat.
        if "cache_position" in self._gen_expected:
            feeds["cache_position"] = feeds["position_ids"].squeeze(0)
        for i in range(self._num_kv_layers):
            feeds[f"past_{i}_key"] = cache.layers[i].keys.detach()
            feeds[f"past_{i}_value"] = cache.layers[i].values.detach()

        outputs = self._gen_model(**feeds)
        cache.update_all_layers(outputs)

        return cast("torch.Tensor", outputs["logits"])
