"""A page's route that answers only a request carrying the phone's token, each request one unit of work.

The pages beside the phone's (`hands.voice.conversationpage`, `hands.voice.backlogpage`) are open to anyone who can
reach the port; what they read and change is not.
"""

from collections.abc import Awaitable, Callable
from typing import Protocol

from aiohttp import web

from hands.clock import Clock
from hands.core.bearer import bears
from hands.sessions.audit import Record
from hands.sessions.wide import begun, fail, unit
from hands.voice.pairing import RESCAN, Grant, Pairing

PAIRING = web.AppKey("pairing", Pairing)

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]

NO_TOKEN = "this page's address is missing the phone's token; open it from the address `hands phone` prints"


# Why such a request was refused, as each record of a refusal says it: [LAW:one-source-of-truth] one wording, whichever
# route refused it.
REFUSED = "sent without the phone's token"


class Body(Protocol):
    def read(self) -> Awaitable[bytes]: ...


def paired(request: web.Request) -> Grant | None:
    pairing = request.app.get(PAIRING)
    grant = pairing.grant if pairing else None
    return grant if grant and bears(request.headers.get("Authorization", ""), grant.token) else None


def refusal(request: web.Request, token: str, *, local: bool = False) -> web.Response | None:
    """The answer to a page's request that does not carry the phone's token, a 401; None to one that does.

    [LAW:single-enforcer] the one place a page's request is held to the phone's token, and the one refusal of one
    without it.
    """
    authorization = request.headers.get("Authorization", "")
    if bears(authorization, token) or (not local and paired(request)):
        return None
    message = RESCAN if authorization.startswith("Bearer phone.") else NO_TOKEN
    return web.Response(status=401, text=message)


def bearer_only(
    clock: Clock, event: str, record: Record, token: str, counts: tuple[str, ...] = (), *, local: bool = False
) -> Callable[[Handler], Handler]:
    """`handler` run as the unit of work `event` for a request that carries the phone's token; one that does not is
    given its `refusal`, and its event says so."""

    def wrapped(handler: Handler) -> Handler:
        async def handled(request: web.Request) -> web.StreamResponse:
            with unit(event, record, begun(clock), counts):
                if (refused := refusal(request, token, local=local)) is not None:
                    fail(REFUSED)
                    return refused
                if request.method == "POST" and (grant := paired(request)) is not None:
                    # aiohttp caches read(). No control can act on a body still arriving at disconnect.
                    body: Body = request
                    _ = await body.read()
                    if not grant.active:
                        fail("phone disconnected")
                        return web.Response(status=401, text=RESCAN)
                answer = await handler(request)
                # A long poll can outlive the phone that asked for its contents.
                if (refused := refusal(request, token, local=local)) is not None:
                    fail("phone disconnected")
                    return refused
                return answer

        return handled

    return wrapped
