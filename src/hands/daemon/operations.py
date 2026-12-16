"""App-owned operations. Only the serial Settings callback consumes their results."""

import asyncio
import threading
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import Executor, Future
from dataclasses import dataclass

from hands.threads import tell


class Stopped(Exception):
    """The owner withdrew this operation."""


class Cancellation:
    """One worker, including the intervals before and between its network calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stopped = False
        self._running: asyncio.Task[object] | None = None

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    def check(self) -> None:
        if self.stopped:
            raise Stopped

    def stop(self) -> None:
        with self._lock:
            if not self._stopped and (task := self._running):
                _ = tell(task.get_loop(), task.cancel)
            self._stopped = True

    def run[T](self, request: Callable[[], Awaitable[T]]) -> T:
        async def perform() -> T:
            # [LAW:no-ambient-temporal-coupling] Admission and interrupt share one lock.
            with self._lock:
                if self._stopped:
                    raise Stopped
                self._running = asyncio.current_task()
            try:
                return await request()
            finally:
                with self._lock:
                    self._running = None

        task: Coroutine[object, object, T] = perform()
        try:
            return asyncio.run(task)
        except asyncio.CancelledError as error:
            if not self.stopped:
                raise
            raise Stopped from error


@dataclass(frozen=True)
class Failure:
    message: str


class Operation[T]:
    """[LAW:types-are-the-program] A single outstanding result of a specific kind, independent of navigation."""

    def __init__(self, worker: Executor) -> None:
        self.worker = worker
        self.pending: Future[T] | None = None

    @property
    def busy(self) -> bool:
        return self.pending is not None

    def begin(self, work: Callable[[], T]) -> None:
        if self.busy:
            raise RuntimeError("This operation is already in progress.")
        self.pending = self.worker.submit(work)

    def take(self) -> T | Failure | None:
        task = self.pending
        if task is None or not task.done():
            return None
        self.pending = None
        try:
            return task.result()
        except (Exception, asyncio.CancelledError) as error:
            return Failure(str(error) or type(error).__name__)
