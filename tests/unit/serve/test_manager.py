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
        old_expiry = asyncio.Event()
        new_expiry = asyncio.Event()

        async def wait_for_expiry(delay: float) -> None:
            if waiting.is_set():
                await new_expiry.wait()
                return
            waiting.set()
            try:
                await old_expiry.wait()
            except asyncio.CancelledError:
                # Deliver a late timeout even after cancellation to check ownership.
                cancelled.set()
                await old_expiry.wait()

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
            async with slots.borrow("a", load_if_missing=False) as replacement:
                assert replacement is not original
            current_timer = slots._slots["a"].expiry_task
            assert current_timer is not None
        finally:
            old_expiry.set()
        await old_timer
        assert slots.get_engine("a") is replacement
        assert not current_timer.done()
        assert cancelled.is_set()

        # The replacement's own timer must still expire it normally.
        new_expiry.set()
        await current_timer
        assert slots.get_engine("a") is None

    asyncio.run(exercise())


def test_late_release_cannot_start_idle_timer_on_active_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import AsyncExitStack

    monkeypatch.setattr(manager, "InferenceEngine", lambda: Mock(memory_mb=1))

    async def exercise() -> None:
        started = asyncio.Event()
        resume = asyncio.Event()

        async def load(_executor, callback) -> None:
            if not started.is_set():
                started.set()
                await resume.wait()
            callback()

        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", load)
        slots = manager.ModelSlotManager(idle_timeout_sec=10)
        explicit_load = asyncio.create_task(slots.load_model("a"))
        await started.wait()
        async with AsyncExitStack() as earlier:
            original = await earlier.enter_async_context(slots.borrow("a"))
            resume.set()
            await explicit_load
            async with slots.borrow("a", load_if_missing=False) as replacement:
                assert original is not replacement
                await earlier.aclose()
                assert slots._slots["a"].expiry_task is None
                with pytest.raises(RuntimeError, match="in use"):
                    await slots.unload_model("a")
        await slots.unload_model("a")

    asyncio.run(exercise())
