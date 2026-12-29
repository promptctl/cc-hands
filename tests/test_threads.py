"""A serial thread: its work runs one piece at a time, in order, and a close ends the thread once all of it has run. A
thread-safe queue: what any thread puts is received on the loop, in the order put."""

import asyncio
import concurrent.futures
import threading
from collections.abc import Callable, Generator
from contextlib import aclosing, contextmanager
from functools import partial
from typing import override
from weakref import ref

import pytest
from breakoff import BrokenOff
from conftest import logged, settled, taken

from hands import threads
from hands.sessions.audit import Logged
from hands.threads import SerialThread, Serving, ThreadsafeQueue, serial_threads, settles_off_loop, tell


def named(name: str) -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == name]


class Untimed(asyncio.SelectorEventLoop):
    """A loop a test runs itself, whose scheduler reads no clock: what it runs waits on no time, so it needs none, and a
    loop's own reads the machine's, which tests/clockwatch.py holds every test to."""

    @override
    def time(self) -> float:
        return 0.0


async def test_a_close_returns_once_everything_given_before_it_has_run_and_the_thread_has_ended() -> None:
    serial, ran = SerialThread("closing"), list[int]()
    for piece in range(3):
        serial.give(lambda piece=piece: ran.append(piece))
    await serial.close()
    assert ran == [0, 1, 2]
    assert named("closing") == []


async def test_work_given_to_a_closed_thread_is_refused_rather_than_never_run() -> None:
    serial = SerialThread("closed")
    await serial.close()
    with pytest.raises(RuntimeError, match="closed is closed"):
        serial.give(lambda: None)


async def test_a_second_close_returns_at_once_and_leaves_the_thread_idle() -> None:
    serial = SerialThread("closed twice")
    await serial.close()
    await serial.close()
    assert (named("closed twice"), serial.idle()) == ([], True)


def test_a_call_is_answered_once_everything_given_before_it_has_run() -> None:
    serial, ran = SerialThread("calling"), list[int]()
    for piece in range(2):
        serial.give(lambda piece=piece: ran.append(piece))
    assert serial.call(lambda: list(ran)) == [0, 1]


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


def test_work_that_raises_raises_on_the_thread_that_called_for_it_and_the_thread_runs_on() -> None:
    serial = SerialThread("raising")

    def fails() -> None:
        raise ValueError("no weights")

    with pytest.raises(ValueError, match="no weights"):
        serial.call(fails)
    assert serial.call(lambda: "after") == "after"


@contextmanager
def interrupted_wait() -> Generator[Callable[[], None]]:
    """Raise in the caller's wait once the worker is held at the chosen piece of work."""
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        held.set()
        release.wait()

    # [LAW:no-ambient-temporal-coupling] Sending a signal as wait begins can miss the
    # blocking syscall. Drive the exception here, keeping the real queue and future.
    def interrupt(_futures: object) -> None:
        held.wait()
        raise BrokenOff

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(concurrent.futures, "wait", interrupt)
            yield hold
    finally:
        release.set()


def test_a_call_broken_off_before_its_work_begins_never_runs_it_and_the_work_behind_it_does() -> None:
    serial, ran = SerialThread("broken off waiting"), list[str]()
    with interrupted_wait() as hold:
        serial.give(hold)
        with pytest.raises(BrokenOff):
            serial.call(lambda: ran.append("broken off"))
    serial.call(lambda: ran.append("behind"))
    assert ran == ["behind"]


def test_a_call_broken_off_while_its_work_runs_lets_it_finish_and_says_the_failure_nobody_reads(
    errors: list[str],
) -> None:
    serial = SerialThread("broken off running")
    with interrupted_wait() as hold:

        def fails() -> None:
            hold()
            raise ValueError("no weights")

        with pytest.raises(BrokenOff):
            serial.call(fails)
    serial.drain()
    assert taken(errors) == ["work on broken off running failed with nothing waiting for its outcome"]


def test_an_executors_future_cancelled_once_its_work_runs_says_the_failure_nobody_reads(errors: list[str]) -> None:
    # As asyncio cancels one when the task awaiting `run_in_executor` is cancelled: Pipecat's Smart Turn verdicts.
    serial, running, let_go = SerialThread("executor"), threading.Event(), threading.Event()

    def fails() -> None:
        running.set()
        let_go.wait()
        raise ValueError("no weights")

    submitted = serial.submit(fails)
    running.wait()
    assert not submitted.cancel()
    let_go.set()
    serial.drain()
    assert taken(errors) == ["work on executor failed with nothing waiting for its outcome"]


def test_a_serial_thread_says_how_many_pieces_it_has_begun_whether_the_last_runs_and_how_many_wait() -> None:
    serial, running, let_go = SerialThread("serving"), threading.Event(), threading.Event()
    assert serial.serving() == Serving(0, False, 0)

    def held() -> None:
        running.set()
        let_go.wait()

    serial.give(held)
    try:
        running.wait()
        serial.give(lambda: None)
        assert serial.serving() == Serving(1, True, 1)
    finally:
        let_go.set()
    # A piece runs until its waiter is told, so a drained line runs none.
    serial.drain()
    assert serial.serving() == Serving(2, False, 0)


def test_work_given_with_nothing_waiting_that_fails_is_said_and_the_thread_runs_on(errors: list[str]) -> None:
    serial = SerialThread("given")

    def fails() -> None:
        raise ValueError("no weights")

    serial.give(fails)
    assert serial.call(lambda: "after") == "after"
    assert taken(errors) == ["work on given failed with nothing waiting for its outcome"]


def test_every_serial_thread_alive_is_found_by_its_threads_and_a_drained_one_has_run_all_it_was_given() -> None:
    serial, let_go = SerialThread("found"), threading.Event()
    _ = serial.submit(let_go.wait)
    serial.give(lambda: None)
    assert (serial in serial_threads(), serial.idle()) == (True, False)
    let_go.set()
    serial.drain()
    assert (serial.idle(), serial.serving()) == (True, Serving(2, False, 0))


def test_work_that_calls_for_more_work_on_its_own_thread_is_refused_rather_than_waiting_for_ever() -> None:
    serial = SerialThread("itself")
    with pytest.raises(RuntimeError, match="work on itself called for more work on itself"):
        serial.call(lambda: serial.call(lambda: None))


def test_the_work_waiting_is_what_was_given_behind_the_work_running() -> None:
    serial, running, let_go = SerialThread("waiting"), threading.Event(), threading.Event()

    def held() -> None:
        running.set()
        let_go.wait()

    serial.give(held)
    try:
        running.wait()
        serial.give(lambda: None)
        serial.give(lambda: None)
        assert serial.serving().waiting == 2
    finally:
        let_go.set()
    serial.call(lambda: None)
    assert serial.serving().waiting == 0


def test_work_submitted_and_cancelled_before_its_turn_never_runs_and_the_work_behind_it_does() -> None:
    serial, let_go, ran = SerialThread("cancelled"), threading.Event(), list[str]()
    serial.submit(let_go.wait)
    try:
        # As an executor's work is, when the task awaiting it is cancelled: Pipecat's verdicts are given this way.
        cancelled = serial.submit(lambda: ran.append("cancelled"))
        behind = serial.submit(lambda: ran.append("behind"))
        assert cancelled.cancel()
    finally:
        let_go.set()
    behind.result()
    assert (ran, cancelled.cancelled()) == (["behind"], True)


def test_only_the_thread_itself_is_here() -> None:
    serial = SerialThread("here")
    assert (serial.here(), serial.call(serial.here)) == (False, True)


def test_work_asked_to_settle_where_no_loop_runs_is_refused_before_it_is_queued() -> None:
    serial, ran = SerialThread("loopless"), list[str]()
    with pytest.raises(RuntimeError, match="no running event loop"):
        serial.settles(lambda: ran.append("settled"))
    # Work given after it runs once everything given before it has.
    serial.call(lambda: None)
    assert ran == []


async def test_work_that_fails_once_nobody_waits_for_it_says_so(errors: list[str]) -> None:
    serial, let_go = SerialThread("abandoned"), threading.Event()

    def fails() -> None:
        let_go.wait()
        raise ValueError("no weights")

    waited = serial.settles(fails)
    waited.cancel()
    let_go.set()
    # What is given after it settles after it, so its failure has been said by then.
    await serial.settles(lambda: None)
    assert taken(errors) == ["work on abandoned failed with nothing waiting for its outcome"]


async def test_what_threads_put_is_consumed_on_the_loop_in_the_order_put_before_the_consumer_began_and_after() -> None:
    queue = ThreadsafeQueue[int]()
    queue.put(0)
    async with aclosing(queue.consume()) as items:
        assert await anext(items) == 0
        for item in (1, 2):
            # [LAW:no-ambient-temporal-coupling] the consumer is waiting, with nothing left, before the other thread puts:
            # only that put's wake can bring it the item, so a lost wake holds the test until the suite's bound fails it.
            waiting = asyncio.ensure_future(anext(items))
            await settled()
            assert not waiting.done()
            putting = threading.Thread(target=queue.put, args=(item,))
            putting.start()
            putting.join()
            assert await waiting == item


async def test_a_second_consumer_is_refused_and_the_first_consumes_on() -> None:
    """[LAW:single-enforcer] two consumers would each wait on puts that woke the other, and neither would receive them."""
    queue = ThreadsafeQueue[int]()
    async with aclosing(queue.consume()) as first:
        queue.put(0)
        assert await anext(first) == 0
        with pytest.raises(RuntimeError, match="consumed once"):
            await anext(queue.consume())
        queue.put(1)
        assert await anext(first) == 1


async def test_a_consumer_after_the_first_has_closed_is_refused() -> None:
    """[LAW:one-source-of-truth] an item is read in the context of every item before it: a consumer that began partway
    through would read the rest against a start it never saw."""
    queue = ThreadsafeQueue[int]()
    async with aclosing(queue.consume()) as items:
        queue.put(0)
        assert await anext(items) == 0
    queue.put(1)
    with pytest.raises(RuntimeError, match="consumed once"):
        await anext(queue.consume())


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


async def test_a_callback_told_from_another_thread_runs_on_the_loop() -> None:
    ran = asyncio.Event()
    on = list[threading.Thread]()

    def callback() -> None:
        on.append(threading.current_thread())
        ran.set()

    told = threading.Thread(target=tell, args=(asyncio.get_running_loop(), callback))
    told.start()
    told.join()
    await ran.wait()
    assert on == [threading.main_thread()]


def test_a_callback_told_to_a_loop_that_has_closed_is_let_go_of_and_its_teller_is_told_so() -> None:
    """Only the teller knows what its callback carried, so the hop says nothing of its own: a failure is its teller's to
    say, and news that came after the run ended goes with the run."""
    loop, ran = asyncio.new_event_loop(), list[str]()
    loop.close()
    with logged() as lines:
        told = tell(loop, ran.append, "a key pressed as the run ended")
    assert (told, ran, lines) == (False, [], [])


def test_work_off_the_loop_that_fails_after_its_loop_has_closed_says_so_with_what_it_raised() -> None:
    """No copy onto the loop runs to say it, as one does for a waiter gone."""
    loop, let_go = Untimed(), threading.Event()

    def fails() -> None:
        let_go.wait()
        raise ValueError("no weights")

    async def started() -> asyncio.Future[None]:
        return settles_off_loop(fails, "orphaned")

    waited = loop.run_until_complete(started())
    loop.close()
    [orphaned] = named("orphaned")
    with logged() as lines:
        let_go.set()
        # The thread that ran the work said what became of it before it ended.
        orphaned.join()
    assert not waited.done()
    [line] = lines
    assert isinstance(line, Logged)
    assert (line.level, "orphaned" in line.message, "no weights" in line.message) == ("error", True, True)
