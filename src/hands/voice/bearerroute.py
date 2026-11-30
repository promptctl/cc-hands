"""A page's route that answers only a request carrying the phone's token, each request one unit of work.

The pages beside the phone's (`hands.voice.conversationpage`, `hands.voice.backlogpage`) are open to anyone who can
reach the port; what they read and change is not.
"""

from collections.abc import Awaitable, Callable

from aiohttp import web

from hands.clock import Clock
from hands.core.bearer import bears
from hands.sessions.audit import Record
from hands.sessions.wide import begun, fail, unit

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]

NO_TOKEN = "this page's address is missing the phone's token; open it from the address `hands phone` prints"


# Why such a request was refused, as each record of a refusal says it: [LAW:one-source-of-truth] one wording, whichever
# route refused it.
REFUSED = "sent without the phone's token"


def refusal(request: web.Request, token: str) -> web.Response | None:
    """The answer to a page's request that does not carry the phone's token, a 401; None to one that does.

    [LAW:single-enforcer] the one place a page's request is held to the phone's token, and the one refusal of one
    without it.
    """
    return None if bears(request.headers.get("Authorization", ""), token) else web.Response(status=401, text=NO_TOKEN)


def bearer_only(
    clock: Clock, event: str, record: Record, token: str, counts: tuple[str, ...] = ()
) -> Callable[[Handler], Handler]:
    """`handler` run as the unit of work `event` for a request that carries the phone's token; one that does not is
    given its `refusal`, and its event says so."""

    def wrapped(handler: Handler) -> Handler:
        async def handled(request: web.Request) -> web.StreamResponse:
            with unit(event, record, begun(clock), counts):
                if (refused := refusal(request, token)) is not None:
                    fail(REFUSED)
                    return refused
                return await handler(request)

        return handled

    return wrapped
