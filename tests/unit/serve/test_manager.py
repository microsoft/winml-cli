# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Test idle timer ownership in the multi-model manager."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from winml.modelkit.serve import manager


@pytest.mark.parametrize("removal", ["unload", "lru"])
def test_old_idle_timer_cannot_evict_reloaded_model(
    monkeypatch: pytest.MonkeyPatch, removal: str
) -> None:
    monkeypatch.setattr(manager, "InferenceEngine", lambda: Mock(memory_mb=1))

    async def exercise() -> None:
        waiting = asyncio.Event()
        cancelled = asyncio.Event()
        expire = asyncio.Event()

        async def wait_for_expiry(delay: float) -> None:
            waiting.set()
            try:
                await expire.wait()
            except asyncio.CancelledError:
                # Deliver a late timeout even after cancellation to check ownership.
                cancelled.set()
                await expire.wait()

        monkeypatch.setattr(manager.asyncio, "sleep", wait_for_expiry)
        slots = manager.ModelSlotManager(memory_budget_mb=1, idle_timeout_sec=10)
        async with slots.borrow("a") as original:
            pass
        old_timer = slots._slots["a"].expiry_task
        assert old_timer is not None
        await waiting.wait()
        try:
            if removal == "unload":
                await slots.unload_model("a")
            else:
                await slots.load_model("b")
            assert slots.get_engine("a") is None
            await slots.load_model("a")
            replacement = slots.get_engine("a")
            assert replacement is not None and replacement is not original
        finally:
            expire.set()
        await old_timer
        assert slots.get_engine("a") is replacement
        assert cancelled.is_set()

        # The replacement's own timer must still expire it normally.
        async with slots.borrow("a", load_if_missing=False):
            pass
        current_timer = slots._slots["a"].expiry_task
        assert current_timer is not None
        await current_timer
        assert slots.get_engine("a") is None

    asyncio.run(exercise())
