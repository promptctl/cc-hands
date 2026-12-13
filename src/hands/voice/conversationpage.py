"""The conversation page: the conversation with hands as the audit log holds it, what the user said, what hands said, and
each tool hands called, with a box to type to hands in.

It is served beside the phone's page, on its port and its addresses (`hands.voice.phonepage`), so a phone or the desk's
browser opens it from the address `hands phone` prints with `conversation` on its path. The page is open to anyone who
can reach the port; what it reads and sends is not: each request carries the phone's token, which the page takes from its
address's fragment as the phone's page does.

[LAW:one-source-of-truth] the conversation is the log's, folded into moments as `hands recall` folds it
(`hands.sessions.recall`); nothing here keeps a record of its own. Words typed are a clip of their own in the voice's
pipeline (`hands.voice.turnstop.Typed`), so they reach hands as words said do, and come back here as the log's.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from functools import partial
from importlib import resources
from pathlib import Path

from aiohttp import web

from hands.clock import Clock
from hands.core.place import ClientCall
from hands.sessions.audit import Record, past
from hands.sessions.payload import Payload, Rejected
from hands.sessions.recall import Moment, Moments, Reading
from hands.sessions.wide import annotate, count, fail
from hands.voice.bearerroute import bearer_only
from hands.voice.longpoll import page_left, waited
from hands.voice.turnstop import Typed

# How many of the newest moments a page is given: an hour's talk and more, never the whole log.
NEWEST = 200


class Conversation:
    """The log's moments, folded as far as the log has been read, for every page that reads them."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._moments = Moments(NEWEST)
        self._reading = Reading()
        # The log offset the next read begins at: 0 is the oldest segment kept, wherever retention has left it.
        self._offset = 0
        # [LAW:no-shared-mutable-globals] one read of the log at a time folds into the one set of moments.
        self._folding = asyncio.Lock()

    async def caught_up(self) -> tuple[int, list[Moment]]:
        """Fold in every line the log has gained since it was last read, off the loop; how many changes the moments have
        had, which moves whenever they do, and the moments as they stand at that count."""
        async with self._folding:
            await asyncio.to_thread(self._catch_up)
            # Read under the lock: another read's fold, on its thread, would change them while they are read.
            return self._moments.changes, self._moments.moments()

    def _catch_up(self) -> None:
        try:
            while True:
                lines, offset = past(self._directory, self._offset)
                for entry in self._reading.entries(lines):
                    self._moments.take(entry)
                # A segment read to its end that a later one follows goes on at the later one; one that does not is the end.
                moved, self._offset = offset != self._offset, offset
                if not moved:
                    return
        except Exception:
            # [LAW:no-silent-failure] a line the fold cannot take fails the read that met it, and the fold begins again at
            # the log's start, so no line taken before it is taken twice by the next read.
            self._moments, self._reading, self._offset = Moments(NEWEST), Reading(), 0
            raise


def parse_seen(query: str | None) -> int | None:
    """The changes a page has seen, as its read says them; None for a page that has seen none, whose read waits for nothing."""
    match query:
        case None:
            return None
        case digits if digits.isdecimal():
            return int(digits)
        case _:
            raise Rejected("seen is the changes a page was last given, a whole number")


def parse_typed(body: bytes) -> tuple[str, str | None]:
    """The words a page sent, as its request's body; raises Rejected naming what is wrong with them."""
    try:
        sent: object = json.loads(body)
    except ValueError as error:
        # Not JSON, or not text at all: JSONDecodeError and UnicodeDecodeError are both ValueErrors.
        raise Rejected(f"words typed are JSON: {error}") from error
    payload = Payload.of(sent, "words typed")
    text = payload.text("text").strip()
    if not text:
        raise Rejected("words typed are {text}, with something in it")
    if "call" not in payload.fields:
        return text, None
    call = payload.text("call")
    if not call:
        raise Rejected("a call identifier must be nonempty")
    return text, call


def conversation_routes(
    clock: Clock,
    conversation: Conversation,
    typed: Callable[[Typed], Awaitable[None]],
    token: str,
    record: Record,
    call_for: Callable[[str], ClientCall | None],
) -> list[web.RouteDef]:
    """The page, the read of the conversation, and the words typed into it.

    [LAW:nothing-unseen] each read is one `conversation.read` event, how long it waited and how many moments it gave;
    each send one `conversation.typed`, how much was typed; each refused says why.
    """
    page = resources.files("hands.voice").joinpath("conversation.html").read_text()

    # The conversation as the page draws it, versioned by how many changes its moments have had.
    async def look() -> tuple[int, dict[str, list[dict[str, str]]]]:
        changes, moments = await conversation.caught_up()
        return changes, {"moments": [_shown(moment) for moment in moments]}

    async def shown(_request: web.Request) -> web.Response:
        return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"})

    @bearer_only(clock, "conversation.read", record, token, counts=("moments",))
    async def read(request: web.Request) -> web.Response:
        try:
            seen = parse_seen(request.query.get("seen"))
        except Rejected as error:
            fail(str(error))
            return web.Response(status=400, text=str(error))
        read = await waited(clock, look, seen, partial(page_left, request))
        annotate(changes=read["seen"])
        count(moments=len(read["shown"]["moments"]))
        return web.json_response(read)

    @bearer_only(clock, "conversation.typed", record, token)
    async def sent(request: web.Request) -> web.Response:
        try:
            data = parse_typed(await request.read())
            words, call_id = data
        except Rejected as error:
            fail(str(error))
            return web.Response(status=400, text=str(error))
        annotate(chars=len(words))
        call = call_for(call_id) if call_id is not None else None
        if call_id is not None and call is None:
            fail("the originating call has ended")
            return web.Response(status=409, text="the originating call has ended")
        await typed(Typed(text=words, call=call))
        return web.Response(status=202)

    return [
        web.get("/conversation", shown),
        web.get("/conversation/moments", read),
        web.post("/conversation/typed", sent),
    ]


def _shown(moment: Moment) -> dict[str, str]:
    return {"at": moment.at.isoformat(), "kind": moment.kind, "heading": moment.heading, "text": moment.text}
