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


def bearer_only(
    clock: Clock, event: str, record: Record, token: str, counts: tuple[str, ...] = ()
) -> Callable[[Handler], Handler]:
    """`handler` run as the unit of work `event` for a request that carries the phone's token; one that does not is
    refused with a 401, and its event says so.

    [LAW:single-enforcer] the one place a page's route checks the token.
    """

    def wrapped(handler: Handler) -> Handler:
        async def handled(request: web.Request) -> web.StreamResponse:
            with unit(event, record, begun(clock), counts):
                if not bears(request.headers.get("Authorization", ""), token):
                    fail("asked without the phone's token")
                    return web.Response(status=401, text=NO_TOKEN)
                return await handler(request)

        return handled

    return wrapped
