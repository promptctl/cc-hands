"""References held by thread work are released at their lifetime boundaries."""

import asyncio
import threading
from collections.abc import Callable
from contextlib import aclosing
from functools import partial
from weakref import ref

import pytest

from hands import threads
from hands.threads import SerialThread, Serving, ThreadsafeQueue


async def test_an_idle_serial_worker_releases_completed_work_without_a_new_submission() -> None:
    class Samples(bytearray):
        pass

    async with SerialThread("model audio") as serial:
        captured = Samples(1024 * 1024)
        decoded = serial.call(partial(Samples, captured))
        assert decoded == captured
        input_ref, result_ref = ref(captured), ref(decoded)
        del captured, decoded

        serial.drain()
        assert serial.serving() == Serving(1, False, 0)
        assert (input_ref() is None, result_ref() is None) == (True, True)


async def test_closing_the_consumer_releases_a_queue_while_a_producer_is_waking_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Item:
        pass

    queue = ThreadsafeQueue[Item]()
    loop = asyncio.get_running_loop()
    waking: asyncio.Future[None] = loop.create_future()
    resume = threading.Event()
    notify = threads.tell

    def held(target: asyncio.AbstractEventLoop, callback: Callable[[], object]) -> bool:
        _ = loop.call_soon_threadsafe(waking.set_result, None)
        _ = resume.wait()
        return notify(target, callback)

    queue.put(Item())
    async with aclosing(queue.consume()) as items:
        _ = await anext(items)
        waiting = Item()
        queued = ref(waiting)
        queue.put(waiting)
        del waiting
        monkeypatch.setattr(threads, "tell", held)
        producing = threading.Thread(target=queue.put, args=(Item(),))
        producing.start()
        try:
            await waking
            await items.aclose()
            assert queued() is None
        finally:
            resume.set()
            producing.join()
