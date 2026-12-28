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
            assert slots._slots["a"].expiry_task is None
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


@pytest.mark.parametrize(
    "borrow_replacement, timeout, release_early",
    [(True, 10, False), (False, 10, False), (False, 0, False), (False, 10, True)],
)
def test_racing_release_preserves_replacement_timer_and_refcount(
    monkeypatch: pytest.MonkeyPatch, borrow_replacement: bool, timeout: int, release_early: bool
) -> None:
    from contextlib import AsyncExitStack

    monkeypatch.setattr(manager, "InferenceEngine", lambda: Mock(memory_mb=1))

    async def exercise() -> None:
        started = asyncio.Event()
        resume = asyncio.Event()
        expire = asyncio.Event()

        async def wait_for_expiry(delay: float) -> None:
            assert delay == timeout
            await expire.wait()

        async def load(_executor, callback) -> None:
            if not started.is_set():
                started.set()
                await resume.wait()
            callback()

        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", load)
        monkeypatch.setattr(manager.asyncio, "sleep", wait_for_expiry)
        slots = manager.ModelSlotManager(idle_timeout_sec=timeout)
        explicit_load = asyncio.create_task(slots.load_model("a"))
        await started.wait()
        async with AsyncExitStack() as earlier, AsyncExitStack() as current:
            original = await earlier.enter_async_context(slots.borrow("a"))
            if release_early:
                await earlier.aclose()
                old_timer = slots._slots["a"].expiry_task
                assert old_timer is not None
            resume.set()
            await explicit_load
            replacement = slots._slots["a"]
            assert original is not replacement.engine
            initial_timer = replacement.expiry_task
            if release_early:
                assert old_timer is not initial_timer
                assert old_timer.cancelling() or old_timer.done()
            if borrow_replacement:
                await current.enter_async_context(slots.borrow("a", load_if_missing=False))
            await earlier.aclose()
            if borrow_replacement:
                assert replacement.refcount == 1
                assert replacement.expiry_task is None
                with pytest.raises(RuntimeError, match="in use"):
                    await slots.unload_model("a")
            else:
                assert replacement.expiry_task is initial_timer

        assert replacement.refcount == 0
        if timeout:
            assert replacement.expiry_task is not None
            expire.set()
            await replacement.expiry_task
        else:
            assert replacement.expiry_task is None
            await slots.unload_model("a")
        assert slots.get_engine("a") is None

    asyncio.run(exercise())


def test_lazy_publication_retires_explicit_replacement_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(manager, "InferenceEngine", lambda: Mock(memory_mb=1))

    async def exercise() -> None:
        slots = manager.ModelSlotManager(idle_timeout_sec=300)
        pending: asyncio.Queue[asyncio.Event] = asyncio.Queue()

        async def load(_executor, callback) -> None:
            resume = asyncio.Event()
            pending.put_nowait(resume)
            await resume.wait()
            callback()

        async def borrow() -> None:
            async with slots.borrow("a"):
                assert slots._slots["a"].refcount == 1
                assert slots._slots["a"].expiry_task is None

        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", load)
        lazy = asyncio.create_task(borrow())
        resume_lazy = await pending.get()
        first = asyncio.create_task(slots.load_model("a"))
        resume_first = await pending.get()
        second = asyncio.create_task(slots.load_model("a"))
        resume_second = await pending.get()

        resume_first.set()
        await first
        async with slots.borrow("a"):
            resume_second.set()
            await second
            replaced_timer = slots._slots["a"].expiry_task
            assert replaced_timer is not None and not replaced_timer.done()
            resume_lazy.set()
            await lazy

        current_timer = slots._slots["a"].expiry_task
        assert current_timer is not None and not current_timer.done()
        assert replaced_timer is not current_timer
        assert replaced_timer.cancelling() or replaced_timer.done()
        slots.shutdown()
        await asyncio.sleep(0)
        assert replaced_timer.done()
        assert current_timer.done()

    asyncio.run(exercise())
