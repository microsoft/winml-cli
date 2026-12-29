# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Test idle timer ownership in the multi-model manager."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import Mock, PropertyMock

import httpx
import pytest

from winml.modelkit.serve import create_app, manager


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
        explicit_load = asyncio.create_task(slots.load_model("a", alias="chosen", ep="cpu"))
        await started.wait()
        async with AsyncExitStack() as earlier, AsyncExitStack() as current:
            original = await earlier.enter_async_context(slots.borrow("a"))
            if release_early:
                await earlier.aclose()
                old_timer = slots._slots["a"].expiry_task
                assert old_timer is not None
            else:
                # A second borrow can already hold a lease while awaiting the slot lock.
                queued = await slots._acquire_slot("a", load_if_missing=False)
            resume.set()
            await explicit_load
            replacement = slots._slots["a"]
            assert original is not replacement.engine
            assert replacement.alias == "chosen"
            replacement.engine.load.assert_called_once_with("a", task=None, device="auto", ep="cpu")
            initial_timer = replacement.expiry_task
            if release_early:
                assert old_timer is not initial_timer
                assert old_timer.cancelling() or old_timer.done()
                original.unload.assert_called_once_with()
            if borrow_replacement:
                await current.enter_async_context(slots.borrow("a", load_if_missing=False))
            await earlier.aclose()
            if not release_early:
                original.unload.assert_not_called()
                await slots._release_slot(queued)
            original.unload.assert_called_once_with()
            replacement.engine.unload.assert_not_called()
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


def test_cancelled_queued_prediction_releases_slot_without_running(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release_worker = threading.Event()
        submitted = asyncio.Event()
        submit = loop.run_in_executor
        busy = submit(None, release_worker.wait, 10)

        def enqueue(*args):
            future = submit(*args)
            submitted.set()
            return future

        slots = manager.ModelSlotManager(idle_timeout_sec=0)
        slot = manager.ModelSlot("a", Mock(user_input_schema=None))
        slots._publish_slot(slot)
        app = create_app(model_path=None, mode="multi")
        app.state.manager = slots
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            monkeypatch.setattr(loop, "run_in_executor", enqueue)
            pending = asyncio.create_task(client.post("/v1/predict", json={"inputs": {}}))
            try:
                await asyncio.wait_for(submitted.wait(), timeout=3)
                assert slot.lock.locked()
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(pending), timeout=2)
                assert not slot.lock.locked()
                assert slot.refcount == 0
            finally:
                release_worker.set()
                await busy
        await submit(None, lambda: None)
        slot.engine.predict.assert_not_called()
        slots.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("endpoint", ["/v1/predict", "/v1/predict/file"])
@pytest.mark.parametrize("worker_fails", [False, True])
def test_cancelled_prediction_holds_displaced_slot_until_worker_finishes(
    endpoint: str, worker_fails: bool
) -> None:
    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        finish = threading.Event()

        def predict(**kwargs) -> None:
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(timeout=10)
            if worker_fails:
                raise RuntimeError("prediction failed")

        slots = manager.ModelSlotManager(idle_timeout_sec=0)
        original = manager.ModelSlot("a", Mock(user_input_schema=None))
        original.engine.predict.side_effect = predict
        slots._publish_slot(original)
        app = create_app(model_path=None, mode="multi")
        app.state.manager = slots
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            if endpoint.endswith("/file"):
                request = client.post(endpoint, files={"file": ("input", endpoint.encode())})
            else:
                request = client.post(endpoint, json={"inputs": {}})
            pending = asyncio.create_task(request)
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                async with slots._lock:
                    slots._publish_slot(manager.ModelSlot("a", Mock()))
                for _ in range(2):
                    pending.cancel()
                    await asyncio.sleep(0)
                    assert original.lock.locked()
                    assert original.refcount == 1
                    original.engine.unload.assert_not_called()
            finally:
                finish.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert not original.lock.locked()
        assert original.refcount == 0
        original.engine.unload.assert_called_once_with()
        assert not slots._retired
        slots.shutdown()

    asyncio.run(exercise())


def test_displaced_lease_shares_process_rss_and_survives_shutdown(monkeypatch) -> None:
    rss = PropertyMock(return_value=1)

    def make_engine():
        engine = Mock()
        type(engine).memory_mb = rss
        return engine

    monkeypatch.setattr(manager, "InferenceEngine", make_engine)

    async def exercise() -> None:
        slots = manager.ModelSlotManager(memory_budget_mb=2, idle_timeout_sec=0)
        async with slots.borrow("a") as original:
            replacement = make_engine()
            async with slots._lock:
                slots._publish_slot(manager.ModelSlot("a", replacement))
            await slots.load_model("b")
            rss.assert_called_once_with()
            replacement.unload.assert_not_called()
            slots.shutdown()
            replacement.unload.assert_called_once_with()
            original.unload.assert_not_called()
        original.unload.assert_called_once_with()
        assert not slots._retired

    asyncio.run(exercise())


def test_lru_resamples_process_rss_after_each_eviction() -> None:
    async def exercise() -> None:
        slots = manager.ModelSlotManager(memory_budget_mb=2, idle_timeout_sec=0)
        engines = [Mock() for _ in range(3)]
        rss = PropertyMock(side_effect=lambda: sum(not e.unload.called for e in engines))
        for i, engine in enumerate(engines):
            type(engine).memory_mb = rss
            slots._publish_slot(manager.ModelSlot(str(i), engine, last_used=i))

        await slots._maybe_evict(exclude="_")

        assert rss.call_count == len(engines)
        assert slots.get_all_engines() == engines[-1:]
        slots.shutdown()

    asyncio.run(exercise())


@pytest.mark.parametrize("cleanup", ["success", "failure", "cancel"])
def test_late_lazy_loader_reuses_explicit_replacement_and_retires_timer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cleanup: str
) -> None:
    duplicate, original, selected = (Mock(memory_mb=1) for _ in range(3))
    monkeypatch.setattr(
        manager, "InferenceEngine", Mock(side_effect=[duplicate, original, selected])
    )

    async def exercise() -> None:
        slots = manager.ModelSlotManager(idle_timeout_sec=300)
        pending: asyncio.Queue[asyncio.Event] = asyncio.Queue()

        async def load(_executor, callback) -> None:
            resume = asyncio.Event()
            pending.put_nowait(resume)
            await resume.wait()
            callback()

        async def borrow() -> None:
            async with slots.borrow("a") as active:
                assert active is selected
                assert slots._slots["a"].refcount == 1
                assert slots._slots["a"].expiry_task is None

        def unload_duplicate() -> None:
            assert not slots._lock.locked()
            if cleanup != "success":
                raise RuntimeError("duplicate unload failed")

        duplicate.unload.side_effect = unload_duplicate
        with monkeypatch.context() as loading:
            loading.setattr(asyncio.get_running_loop(), "run_in_executor", load)
            lazy = asyncio.create_task(borrow())
            resume_lazy = await pending.get()
            first = asyncio.create_task(slots.load_model("a"))
            resume_first = await pending.get()
            second = asyncio.create_task(
                slots.load_model(
                    "a", alias="chosen", description="explicit model", device="gpu", ep="dml"
                )
            )
            resume_second = await pending.get()

        resume_first.set()
        await first
        async with slots.borrow("a") as first_engine:
            assert first_engine is original
            resume_second.set()
            await second
            replaced_timer = slots._slots["a"].expiry_task
            assert replaced_timer is not None and not replaced_timer.done()
            if cleanup == "cancel":
                queued = []

                def defer(executor, callback):
                    worker = asyncio.create_task(load(executor, callback))
                    queued.append(worker)
                    return worker

                with monkeypatch.context() as unloading:
                    unloading.setattr(asyncio.get_running_loop(), "run_in_executor", defer)
                    resume_lazy.set()
                    resume_unload = await pending.get()
                    lazy.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await lazy
                    slot = slots._slots["a"]
                    assert slot.refcount == 0
                    assert slot.expiry_task is not None and slot.expiry_task is not replaced_timer
                    assert not slot.expiry_task.done()
                    resume_unload.set()
                    await asyncio.wait(queued)
                assert "duplicate unload failed" in caplog.text
            elif cleanup == "failure":
                resume_lazy.set()
                with pytest.raises(RuntimeError, match="duplicate unload failed"):
                    await lazy
            else:
                resume_lazy.set()
                await lazy

        duplicate.unload.assert_called_once_with()
        original.unload.assert_called_once_with()
        selected.unload.assert_not_called()
        selected.load.assert_called_once_with("a", task=None, device="gpu", ep="dml")
        assert slots.get_engine("a") is selected
        assert slots._slots["a"].refcount == 0
        assert slots._slots["a"].description == "explicit model"
        assert await slots._resolve("_", "chosen") == "a"
        current_timer = slots._slots["a"].expiry_task
        assert current_timer is not None and not current_timer.done()
        assert replaced_timer is not current_timer
        assert replaced_timer.cancelling() or replaced_timer.done()
        slots.shutdown()
        await asyncio.sleep(0)
        assert replaced_timer.done()
        assert current_timer.done()

    asyncio.run(exercise())
