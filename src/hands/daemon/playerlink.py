"""One Mini Player attached to the voice child the hand is following."""

import ssl
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from functools import partial

import aiohttp

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.daemon.operations import Cancellation, Failure, Operation
from hands.daemon.service import Observed
from hands.sessions.home import Home
from hands.voice.bearerroute import Body
from hands.voice.longpoll import WAIT_SECONDS
from hands.voice.phoneaddress import phone_token
from hands.voice.playerpage import PATH, VERSION


@dataclass(frozen=True)
class Update:
    version: str
    view: bytes


async def request(
    clock: Clock, home: Home, started: str, seen: str | None, action: str | None,
) -> Update:
    headers = {"Authorization": bearer(phone_token(clock, home)), "Hands-Run": started}
    context = ssl.create_default_context(cafile=home.phone / "own.crt")
    timeout = aiohttp.ClientTimeout(total=5 if action else WAIT_SECONDS + 5)
    async with (
        aiohttp.ClientSession(timeout=timeout) as client,
        client.request(
            "POST" if action else "GET", f"https://127.0.0.1:{home.phone_port}{PATH}",
            headers=headers, ssl=context, allow_redirects=False,
            json={"action": action} if action else None, params={"seen": seen} if seen and not action else None,
        ) as response,
    ):
        response.raise_for_status()
        body: Body = response
        return Update(response.headers[VERSION], await body.read())


class PlayerLink:
    """Only the serial app callback starts work and consumes results. The worker never touches AppKit."""

    def __init__(
        self, worker: Executor, fetch: Callable[[str, str | None, str | None], Awaitable[Update]],
        publish: Callable[[bytes | None], None], failed: Callable[[str], None],
    ) -> None:
        self._fetch = fetch
        self._publish = publish
        self._failed = failed
        self._worker = worker
        self._owner: Observed | None = None
        self._seen: str | None = None
        self._actions: deque[str] = deque()
        self._pending: Operation[Update] = Operation(worker)
        self._cancel = Cancellation()

    def _discard(self) -> None:
        self._cancel.stop()
        self._pending = Operation(self._worker)

    def _start(self, owner: Observed) -> None:
        self._cancel = Cancellation()
        action = self._actions[0] if self._actions else None
        work = partial(self._fetch, owner.verdict.status.started_at.isoformat(), self._seen, action)
        self._pending.begin(partial(self._cancel.run, work))

    def choose(self, action: str) -> None:
        if self._owner is None:
            return
        self._actions.append(action)
        if len(self._actions) == 1:
            # [LAW:no-ambient-temporal-coupling] Supersede even an already answered read.
            # A second click waits for the first's applied state, never for the long poll.
            self._discard()
            self._start(self._owner)

    def follow(self, owner: Observed | None) -> None:
        if self._owner is not None and (owner is None or not self._owner.same_run(owner)):
            self._discard()
            self._actions.clear()
            self._seen = None
            self._publish(None)
        self._owner = owner
        if owner is None:
            return
        if (result := self._pending.take()) is not None:
            changed = bool(self._actions)
            if changed:
                _ = self._actions.popleft()
            if isinstance(result, Failure):
                # A lost reply may follow an applied toggle. Read back instead of replaying it.
                self._failed(result.message)
                self._seen = None
                self._publish(None)
            # Publish only the last click's answer. Hide is immediate in AppKit, so even
            # Hide followed by Show with the same final version must redraw the panel.
            elif not self._actions and (changed or result.version != self._seen):
                self._seen = result.version
                self._publish(result.view)
        if not self._pending.busy:
            self._start(owner)
