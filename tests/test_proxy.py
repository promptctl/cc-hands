"""The proxy: the client gets the API's bytes unchanged, the API gets the client's request unchanged, and each exchange is one record."""

import asyncio
import contextlib
import gzip
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, override

import aiohttp
import brotli
import pytest
import zstandard
from aiohttp import web
from conftest import patiently
from loguru import logger

from hands.brain.usage import InContext, Spent, Tally, Usage
from hands.clock import SYSTEM, Clock
from hands.core.session import SessionId
from hands.core.trace import Span
from hands.core.wire import (
    Answered,
    Answering,
    Auxiliary,
    CountTokens,
    Exchanged,
    Garbled,
    Heard,
    MainTurn,
    Message,
    Observed,
    Reached,
    Received,
    Route,
    Send,
    Sent,
    Synthesize,
    Synthetic,
    Tail,
    Text,
    TextDelta,
    Unfinished,
    Unkept,
    Unreached,
    UsageLimitReached,
    Written,
    assemble,
    frames,
    parse,
)
from hands.daemon.run import wire_to
from hands.sessions import proxy
from hands.sessions.audit import Entry, Logged, encoded, logged_to
from hands.sessions.bound import bound
from hands.sessions.proxy import Proxy, serve_proxy
from hands.sessions.replies import sent_of, spent
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock

REQUEST = (
    b'{"model": "claude-opus-5-5", "tools": [{"name": "Read"}], "stream": true, "messages": '
    b'[{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}'
)
HEADERS = {
    "Authorization": "Bearer the-clients-own",
    "X-Claude-Code-Session-Id": "s1",
    "Content-Type": "application/json",
}


def sse(event: str, data: str) -> bytes:
    return f"event: {event}\ndata: {data}\n\n".encode()


STREAM = [
    sse("message_start", '{"type":"message_start","message":{"id":"msg_1","model":"m","usage":{"input_tokens":2}}}'),
    sse("content_block_start", '{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}'),
    sse(
        "content_block_delta", '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello "}}'
    ),
    sse(
        "content_block_delta",
        '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"from the wire"}}',
    ),
    sse("content_block_stop", '{"type":"content_block_stop","index":0}'),
    sse("message_delta", '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}'),
    sse("message_stop", '{"type":"message_stop"}'),
]


@dataclass
class Upstream:
    """A stand-in for the API: what it was asked, and a handler per path."""

    url: str
    asked: list[tuple[str, dict[str, str], bytes]] = field(default_factory=lambda: [])


def forward(_sent: Sent) -> Route:
    return Send(span=root(SYSTEM))


@dataclass
class Wire:
    proxy: Proxy
    seen: list[Observed]
    exchanged: asyncio.Event
    # What the proxy recorded beside what it saw, as it recorded it: the event of each CONNECT it answered.
    recorded: asyncio.Queue[Entry]
    # Where each request goes; a test that holds one sets it before the request is sent.
    route: Callable[[Sent], Route] = forward


Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


class Ticking(VirtualClock):
    """A wall clock one second later each time it is read, from the Unix epoch."""

    def __init__(self) -> None:
        super().__init__(epoch=datetime.fromtimestamp(0, UTC))

    @override
    def wall(self) -> datetime:
        read = super().wall()
        self.advance(1.0)
        return read


Serve = Callable[[Handler], Awaitable[tuple[Upstream, Wire]]]


@contextlib.asynccontextmanager
async def serving(tmp_path: Path, clock: Clock) -> AsyncGenerator[Serve]:
    """Starts, for each handler, a stand-in for the API answering by it and a proxy on `clock` forwarding to it; stops
    them all at the end."""
    cleanups: list[Callable[[], Awaitable[None]]] = []

    async def start(handler: Handler) -> tuple[Upstream, Wire]:
        runner = web.AppRunner(web.Application())
        upstream = Upstream(url="")

        async def recorded(request: web.Request) -> web.StreamResponse:
            upstream.asked.append((request.rel_url.raw_path_qs, dict(request.headers), await request.read()))
            return await handler(request)

        runner.app.router.add_route("*", "/{path:.*}", recorded)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        upstream.url = f"http://127.0.0.1:{bound(runner)[0][1]}"
        seen: list[Observed] = []
        exchanged = asyncio.Event()

        def observe(observed: Observed) -> None:
            seen.append(observed)
            if isinstance(observed, Exchanged):
                exchanged.set()

        def route(sent: Sent) -> Route:
            return made.route(sent)

        entries: asyncio.Queue[Entry] = asyncio.Queue()
        proxy = await serve_proxy(upstream.url, observe, route, clock, {}, tmp_path / "trusted.pem", entries.put_nowait)
        cleanups.extend([proxy.close, runner.cleanup])
        made = Wire(proxy, seen, exchanged, entries)
        return upstream, made

    try:
        yield start
    finally:
        for cleanup in cleanups:
            await cleanup()


@pytest.fixture
async def serve(tmp_path: Path) -> AsyncIterator[Serve]:
    async with serving(tmp_path, Ticking()) as start:
        yield start


async def streamed(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "request-id": "req_1"})
    await response.prepare(request)
    for chunk in STREAM:
        # Each frame split in two, so the proxy reads frames across chunk boundaries as the API sends them.
        await response.write(chunk[:10])
        await response.write(chunk[10:])
    await response.write_eof()
    return response


def admitted(proxy: Proxy, headers: dict[str, str] = HEADERS) -> dict[str, str]:
    """`headers` with the run's credential, as every request posted to the proxy's own origin presents it."""
    return {**headers, "Proxy-Authorization": proxy.through.authorization}


async def post(
    proxy: Proxy, body: bytes = REQUEST, path: str = "/v1/messages?beta=true", headers: dict[str, str] = HEADERS
) -> tuple[int, dict[str, str], bytes]:
    async with (
        aiohttp.ClientSession(auto_decompress=False) as client,
        client.post(proxy.through.origin + path, data=body, headers=admitted(proxy, headers)) as response,
    ):
        return response.status, dict(response.headers), await response.read()


def only_exchange(wire: Wire) -> Exchanged:
    exchanges = [seen for seen in wire.seen if isinstance(seen, Exchanged)]
    assert len(exchanges) == 1
    return exchanges[0]


@pytest.mark.outside
async def test_a_stream_passes_byte_for_byte_and_is_one_classified_timed_exchange(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    status, headers, body = await post(wire.proxy)

    assert (status, body, headers["request-id"]) == (200, b"".join(STREAM), "req_1")
    [(path, asked_headers, asked_body)] = upstream.asked
    # The request goes on as it came: its path, its body, and the client's own credentials for its own request.
    assert (path, asked_body, asked_headers["Authorization"]) == (
        "/v1/messages?beta=true",
        REQUEST,
        "Bearer the-clients-own",
    )
    exchange = only_exchange(wire)
    assert (exchange.session, exchange.kind, exchange.method, exchange.path, exchange.request_bytes) == (
        SessionId("s1"),
        MainTurn(None),
        "POST",
        "/v1/messages?beta=true",
        len(REQUEST),
    )
    assert isinstance(exchange.reply, Reached)
    assert exchange.reply.status == 200
    assert exchange.reply.reply_bytes == len(body)
    assert exchange.requested_at < exchange.sent_at < exchange.reply.first_byte_at < exchange.reply.last_byte_at
    assert isinstance(exchange.reply.body, Written)
    assert exchange.reply.body.message.content == (Text("hello from the wire"),)


@pytest.mark.outside
async def test_an_exchange_records_the_class_claude_code_named_it_beside_the_kind_read(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # A loop-shaped body Claude Code names auxiliary: what it was named, and what hands read it as, are both on the record.
    _, wire = await serve(streamed)
    await post(wire.proxy, headers={**HEADERS, "x-claude-code-request-class": "auxiliary"})
    exchange = only_exchange(wire)
    assert isinstance(wire.seen[0], Sent)
    assert wire.seen[0].named == "auxiliary"
    assert (exchange.named, exchange.kind) == ("auxiliary", Auxiliary("claude-opus-5-5"))


@pytest.mark.outside
async def test_the_request_is_heard_before_the_reply_and_text_as_it_arrives(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    _, wire = await serve(streamed)
    await post(wire.proxy)
    assert isinstance(wire.seen[0], Sent)
    assert wire.seen[0].kind == MainTurn(None)
    texts = [seen.event.text for seen in wire.seen if isinstance(seen, Heard) and isinstance(seen.event, TextDelta)]
    assert texts == ["hello ", "from the wire"]
    assert isinstance(wire.seen[-1], Exchanged)


@pytest.mark.outside
async def test_a_message_sent_whole_is_heard_as_the_message_it_is(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # Claude Code asks again without streaming once a stream fails, and is answered one whole message.
    usage = {"input_tokens": 7, "cache_read_input_tokens": 90, "output_tokens": 3}
    message = {
        "type": "message",
        "id": "msg_2",
        "model": "m",
        "role": "assistant",
        "content": [{"type": "text", "text": "said whole"}],
        "stop_reason": "end_turn",
        "usage": usage,
    }
    answer = json.dumps(message).encode()

    async def whole(_request: web.Request) -> web.Response:
        return web.Response(body=answer, headers={"Content-Type": "application/json"})

    _, wire = await serve(whole)
    assert (await post(wire.proxy))[::2] == (200, answer)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert reply.body == Written(Message("msg_2", "m", (Text("said whole"),), "end_turn", usage), False)
    texts = [seen.event.text for seen in wire.seen if isinstance(seen, Heard) and isinstance(seen.event, TextDelta)]
    assert texts == ["said whole"]
    assert isinstance(wire.seen[-1], Exchanged)
    # The turn counts toward what the conversation holds, as a streamed one does.
    heard = Usage(lambda: SessionId("s1"))
    for seen in wire.seen:
        heard.hear(seen)
    reading = heard.reading()
    assert reading == Tally(InContext("m", 100), Spent(97, 3, 1))


@pytest.mark.outside
async def test_a_message_sent_whole_is_heard_before_the_client_has_a_byte_of_it(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # Claude Code runs a whole reply's tool call once it has parsed it, and hands' tools read what the wire heard.
    answer = json.dumps(
        {
            "type": "message",
            "id": "msg_3",
            "model": "m",
            "content": [{"type": "text", "text": "in two parts"}],
            "stop_reason": "end_turn",
        }
    ).encode()

    async def halves(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        await response.prepare(request)
        await response.write(answer[:10])
        # Long enough for a proxy that relays as it reads to pass the first half on before the second comes.
        await asyncio.sleep(0.05)
        await response.write(answer[10:])
        await response.write_eof()
        return response

    _, wire = await serve(halves)
    async with (
        aiohttp.ClientSession() as client,
        client.post(
            wire.proxy.through.origin + "/v1/messages?beta=true", data=REQUEST, headers=admitted(wire.proxy)
        ) as response,
    ):
        first = await response.content.readany()
        texts = [seen.event.text for seen in wire.seen if isinstance(seen, Heard) and isinstance(seen.event, TextDelta)]
        assert texts == ["in two parts"]
        assert first + await response.read() == answer


@pytest.mark.outside
async def test_a_compressed_answer_reaches_the_client_compressed_and_is_read_decompressed(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    packed = gzip.compress(b'{"input_tokens": 5583}')

    async def counted(_request: web.Request) -> web.Response:
        return web.Response(body=packed, headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})

    _, wire = await serve(counted)
    status, headers, body = await post(wire.proxy, path="/v1/messages/count_tokens?beta=true")
    assert (status, body, headers["Content-Encoding"]) == (200, packed, "gzip")
    exchange = only_exchange(wire)
    assert exchange.kind == CountTokens()
    assert isinstance(exchange.reply, Reached)
    assert exchange.reply.body == Answered({"input_tokens": 5583})


def zstd_frames(data: bytes) -> bytes:
    """The reply flushed as two zstd frames, as a stream can be."""
    return zstandard.ZstdCompressor().compress(data[:50]) + zstandard.ZstdCompressor().compress(data[50:])


@pytest.mark.outside
@pytest.mark.parametrize(("encoding", "pack"), [("br", brotli.compress), ("zstd", zstd_frames)])
async def test_every_encoding_claude_code_asks_for_is_read(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]], encoding: str, pack: Callable[[bytes], bytes]
) -> None:
    packed = pack(b"".join(STREAM))

    async def compressed(_request: web.Request) -> web.Response:
        return web.Response(body=packed, headers={"Content-Type": "text/event-stream", "Content-Encoding": encoding})

    _, wire = await serve(compressed)
    assert (await post(wire.proxy))[::2] == (200, packed)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Written)
    assert reply.body.message.content == (Text("hello from the wire"),)


@pytest.mark.outside
async def test_a_reply_hands_cannot_read_still_reaches_the_client_whole(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # A frame that is not UTF-8 breaks hands' reading of the stream, and nothing of the client's.
    sent = [*STREAM[:2], b"event: content_block_delta\ndata: \xff\xfe\n\n", *STREAM[2:]]

    async def unreadable(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in sent:
            await response.write(chunk)
        await response.write_eof()
        return response

    _, wire = await serve(unreadable)
    assert (await post(wire.proxy))[::2] == (200, b"".join(sent))
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert reply.body.reason.startswith("hands could not read it: UnicodeDecodeError")


@pytest.mark.outside
async def test_no_header_the_client_left_out_is_added_on_the_way_up(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    async with (
        aiohttp.ClientSession(skip_auto_headers=("Accept-Encoding", "User-Agent", "Content-Type")) as client,
        client.post(
            wire.proxy.through.origin + "/v1/messages", data=REQUEST, headers=admitted(wire.proxy, {})
        ) as response,
    ):
        await response.read()
    [(_, asked_headers, _)] = upstream.asked
    assert {"Accept-Encoding", "User-Agent", "Content-Type"}.isdisjoint(asked_headers)


@pytest.mark.outside
async def test_an_error_status_passes_through_with_its_body_read(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    error = b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'

    async def overloaded(_request: web.Request) -> web.Response:
        return web.Response(status=529, body=error, headers={"Content-Type": "application/json"})

    _, wire = await serve(overloaded)
    assert (await post(wire.proxy))[::2] == (529, error)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert (reply.status, reply.body) == (
        529,
        Answered({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
    )


@pytest.mark.outside
async def test_a_reply_from_elsewhere_than_the_model_s_endpoint_reaches_the_client_whole_and_is_kept_as_its_size_alone(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    hello = b'{"ok": true}'

    async def answered(_request: web.Request) -> web.Response:
        return web.Response(body=hello, headers={"Content-Type": "application/json"})

    _, wire = await serve(answered)
    assert (await post(wire.proxy, path="/api/hello"))[::2] == (200, hello)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert (reply.reply_bytes, reply.body) == (len(hello), Unkept())


@pytest.mark.outside
async def test_an_api_that_cannot_be_reached_is_a_502_and_an_unreached_exchange(tmp_path: Path) -> None:
    seen: list[Observed] = []
    # A port just released, so nothing listens on it.
    probe = web.AppRunner(web.Application())
    await probe.setup()
    await web.TCPSite(probe, "127.0.0.1", 0).start()
    dead = f"http://127.0.0.1:{bound(probe)[0][1]}"
    await probe.cleanup()
    proxy = await serve_proxy(
        dead,
        seen.append,
        forward,
        VirtualClock(epoch=datetime.fromtimestamp(7.0, UTC)),
        {},
        tmp_path / "trusted.pem",
        lambda _: None,
    )
    try:
        status, _, body = await post(proxy)
    finally:
        await proxy.close()
    assert status == 502
    assert dead.encode() in body
    [exchange] = [observed for observed in seen if isinstance(observed, Exchanged)]
    assert isinstance(exchange.reply, Unreached)
    assert exchange.reply.failed_at == 7.0


OVERLOADED = b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
FAILED = b'{"type":"error","error":{"type":"api_error","message":"Internal server error"}}'


@pytest.mark.outside
@pytest.mark.parametrize(
    ("refusal", "status", "retry", "said", "final"),
    [
        # Asked again by its status.
        ("final", 500, None, FAILED, True),
        ("final", 429, None, FAILED, True),
        ("final", 408, None, FAILED, True),
        ("final", 409, None, FAILED, True),
        # An overload Claude Code asks again after whatever the header says.
        ("final", 529, None, OVERLOADED, True),
        ("final", 529, "false", OVERLOADED, True),
        ("final", 503, "false", OVERLOADED, True),
        # Asked again because the API said so, or not because it said not.
        ("final", 400, "true", FAILED, True),
        ("final", 503, "false", FAILED, False),
        # Not asked again anyway; asking again after a 401 is how the client refreshes its login, and that stays its own.
        ("final", 400, None, FAILED, False),
        ("final", 401, None, FAILED, False),
        ("final", 401, "true", FAILED, False),
        ("final", 200, "true", b"{}", False),
        ("retried", 529, None, OVERLOADED, False),
    ],
)
async def test_a_refusal_routed_final_is_the_proxys_own_502_the_client_does_not_ask_again_after(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
    refusal: Literal["retried", "final"],
    status: int,
    retry: str | None,
    said: bytes,
    final: bool,
) -> None:
    async def answered(_request: web.Request) -> web.Response:
        told = {} if retry is None else {"X-Should-Retry": retry}
        return web.Response(
            status=status, body=said, headers={"Content-Type": "application/json", "request-id": "req_9", **told}
        )

    _, wire = await serve(answered)
    wire.route = lambda _sent: Send(refusal=refusal, span=root(SYSTEM))
    got, headers, body = await post(wire.proxy)
    told = {name.lower(): value for name, value in headers.items()}.get("x-should-retry")
    if final:
        # Nothing of the API's answer that Claude Code would ask again after reaches it; what it was, and its id, do.
        assert (got, told, b"overloaded_error" in body, f"{status}".encode() in body, b"req_9" in body) == (
            502,
            "false",
            False,
            True,
            True,
        )
    else:
        assert (got, told, body) == (status, retry, said)
    # The record is the API's answer, whatever the client was told.
    exchange = only_exchange(wire)
    assert isinstance(exchange.reply, Reached)
    assert (
        exchange.reply.status,
        exchange.reply.reply_bytes,
        exchange.final,
    ) == (status, len(said), final)


SPENT = b'{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}'


@pytest.mark.outside
@pytest.mark.parametrize(
    ("refusal", "retry", "final"),
    [
        # Claude Code would wait out the reset and continue the task, hours on, with nobody asking it (hands-wire-zi2).
        ("final", None, True),
        ("final", "false", True),
        ("retried", None, False),
    ],
)
async def test_a_spent_usage_limit_routed_final_reaches_the_client_as_nothing_it_waits_out(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
    refusal: Literal["retried", "final"],
    retry: str | None,
    final: bool,
) -> None:
    limited = {"anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-reset": "1790791200"}

    async def answered(_request: web.Request) -> web.Response:
        told = {} if retry is None else {"X-Should-Retry": retry}
        return web.Response(status=429, body=SPENT, headers={"Content-Type": "application/json", **limited, **told})

    _, wire = await serve(answered)
    wire.route = lambda _sent: Send(refusal=refusal, span=root(SYSTEM))
    got, headers, body = await post(wire.proxy)
    named = {name.lower(): value for name, value in headers.items()}
    if final:
        # No limit for Claude Code to arm its continue on: neither the status, nor the headers, nor the error it reads.
        assert (got, named.get("x-should-retry"), b"rate_limit_error" in body, limited.keys() & named.keys()) == (
            502,
            "false",
            False,
            set(),
        )
    else:
        assert (got, named.get("anthropic-ratelimit-unified-status"), body) == (429, "rejected", SPENT)
    # Heard as the limit it is, whatever the client was told.
    [answering] = [seen for seen in wire.seen if isinstance(seen, Answering)]
    assert (answering.limit, only_exchange(wire).final) == (UsageLimitReached(RESETS), final)


@pytest.mark.outside
@pytest.mark.parametrize(("refusal", "final"), [("final", True), ("retried", False)])
async def test_an_api_that_cannot_be_reached_is_final_when_routed_so(
    refusal: Literal["retried", "final"], final: bool, tmp_path: Path
) -> None:
    seen: list[Observed] = []
    probe = web.AppRunner(web.Application())
    await probe.setup()
    await web.TCPSite(probe, "127.0.0.1", 0).start()
    dead = f"http://127.0.0.1:{bound(probe)[0][1]}"
    await probe.cleanup()
    proxy = await serve_proxy(
        dead,
        seen.append,
        lambda _sent: Send(refusal=refusal, span=root(SYSTEM)),
        VirtualClock(epoch=datetime.fromtimestamp(7.0, UTC)),
        {},
        tmp_path / "trusted.pem",
        lambda _: None,
    )
    try:
        status, headers, _ = await post(proxy)
    finally:
        await proxy.close()
    assert (status, headers.get("x-should-retry")) == (502, "false" if final else None)
    [exchange] = [observed for observed in seen if isinstance(observed, Exchanged)]
    assert isinstance(exchange.reply, Unreached)
    assert exchange.final is final


@pytest.mark.outside
async def test_a_client_that_hangs_up_mid_stream_ends_the_upstream_reply_and_is_recorded(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream_ended = asyncio.Event()

    async def endless(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(STREAM[0])
        try:
            while True:
                await response.write(sse("ping", '{"type":"ping"}'))
                await asyncio.sleep(0.01)
        except ConnectionError:
            upstream_ended.set()
        return response

    _, wire = await serve(endless)
    async with (
        aiohttp.ClientSession() as client,
        client.post(wire.proxy.through.origin + "/v1/messages", data=REQUEST, headers=admitted(wire.proxy)) as response,
    ):
        await response.content.readany()
    # The hang-up is the only way the rest stops coming, so both ends are waited on rather than timed.
    await asyncio.wait_for(asyncio.gather(wire.exchanged.wait(), upstream_ended.wait()), timeout=10)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert reply.body == Garbled("the proxy stopped reading the reply: its client hung up or hands stopped")


@pytest.mark.outside
async def test_a_client_that_hangs_up_before_the_api_answers_ends_its_exchange_unfinished(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    asked = asyncio.Event()
    released = asyncio.Event()

    async def silent(request: web.Request) -> web.StreamResponse:
        asked.set()
        await released.wait()
        return web.Response()

    _, wire = await serve(silent)
    posting = asyncio.create_task(post(wire.proxy))
    await asyncio.wait_for(asked.wait(), timeout=10)
    posting.cancel()
    try:
        await asyncio.wait_for(wire.exchanged.wait(), timeout=10)
    finally:
        released.set()
    reply = only_exchange(wire).reply
    assert isinstance(reply, Unfinished)
    assert reply.reason == "cancelled before the API answered: its client hung up or hands stopped"
    # Every Sent has its Exchanged, so nothing that holds an exchange from one to the other keeps it.
    assert [seen.exchange for seen in wire.seen if isinstance(seen, Sent)] == [
        seen.exchange for seen in wire.seen if isinstance(seen, Exchanged)
    ]


@pytest.mark.outside
async def test_a_request_upstream_that_raises_ends_its_exchange_naming_the_error_and_still_raises(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream, wire = await serve(streamed)

    async def broken(*_args: object, **_kwargs: object) -> aiohttp.ClientResponse:
        raise RuntimeError("the client broke")

    monkeypatch.setattr(wire.proxy.client, "request", broken)
    status, _, _ = await post(wire.proxy)
    # The handler raised, so aiohttp answered its own 500: the error was not swallowed.
    assert (status, upstream.asked) == (500, [])
    reply = only_exchange(wire).reply
    assert isinstance(reply, Unfinished)
    assert reply.reason == "RuntimeError: the client broke"


@pytest.mark.outside
async def test_a_route_change_that_cannot_be_made_ends_its_exchange_naming_the_error(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Send((Tail("a note"),), span=root(SYSTEM))

    def broken(*_args: object) -> object:
        raise KeyError("messages")

    monkeypatch.setattr(proxy, "edited", broken)
    status, _, _ = await post(wire.proxy)
    assert (status, upstream.asked) == (500, [])
    reply = only_exchange(wire).reply
    assert isinstance(reply, Unfinished)
    assert reply.reason == "KeyError: 'messages'"


@pytest.mark.outside
async def test_closing_the_proxy_mid_stream_stops_at_once_and_records_the_reply(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    async def endless(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(STREAM[0])
        # Pings until the proxy lets go of the reply, which a write then finds.
        with contextlib.suppress(ConnectionError, aiohttp.ClientConnectionResetError):
            while True:
                await response.write(sse("ping", '{"type":"ping"}'))
                await asyncio.sleep(0.01)
        return response

    _, wire = await serve(endless)
    async with (
        aiohttp.ClientSession() as client,
        client.post(wire.proxy.through.origin + "/v1/messages", data=REQUEST, headers=admitted(wire.proxy)) as response,
    ):
        await response.content.readany()
        # A stop does not wait on a reply that may stream for minutes.
        await asyncio.wait_for(wire.proxy.close(), timeout=5)
    reply = only_exchange(wire).reply
    assert isinstance(reply, Reached)
    assert reply.body == Garbled("the proxy stopped reading the reply: its client hung up or hands stopped")


@pytest.mark.outside
async def test_a_chunk_is_heard_before_the_client_can_have_it(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # Whatever the client does once it has the bytes, its result line on stdout included, comes after hands heard them.
    rest = asyncio.Event()

    async def paused(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in STREAM[:3]:
            await response.write(chunk)
        await rest.wait()
        for chunk in STREAM[3:]:
            await response.write(chunk)
        await response.write_eof()
        return response

    _, wire = await serve(paused)
    async with (
        aiohttp.ClientSession() as client,
        client.post(wire.proxy.through.origin + "/v1/messages", data=REQUEST, headers=admitted(wire.proxy)) as response,
    ):
        got = b""
        while not got.endswith(STREAM[2]):
            got += await response.content.readany()
        heard = [seen.event for seen in wire.seen if isinstance(seen, Heard)]
        assert TextDelta(0, "hello ") in heard
        rest.set()
        await response.read()


RESETS = datetime(2026, 9, 30, 18, 0, tzinfo=UTC).timestamp()


@pytest.mark.parametrize(
    ("status", "headers", "limit"),
    [
        # As the API refuses a subscription whose limit is spent, and as Claude Code reads it (hands-wire-6ic.gfq).
        (
            429,
            {"anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-reset": "1790791200"},
            UsageLimitReached(RESETS),
        ),
        (429, {"Anthropic-Ratelimit-Unified-Status": "rejected"}, UsageLimitReached(None)),
        # A reset no clock can show, not in seconds or not a number: the limit is still said, without when it lifts.
        (
            429,
            {"anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-reset": "soon"},
            UsageLimitReached(None),
        ),
        (
            429,
            {"anthropic-ratelimit-unified-status": "rejected", "anthropic-ratelimit-unified-reset": "1790791200000000"},
            UsageLimitReached(None),
        ),
        # A throttle, not a spent limit, and an answer the limiter let through.
        (429, {"anthropic-ratelimit-unified-status": "allowed"}, None),
        (429, {}, None),
        (
            200,
            {"anthropic-ratelimit-unified-status": "allowed", "anthropic-ratelimit-unified-reset": "1790791200"},
            None,
        ),
    ],
)
def test_a_spent_usage_limit_is_read_from_the_answers_head(
    status: int, headers: dict[str, str], limit: UsageLimitReached | None
) -> None:
    assert spent(status, headers) == limit


@pytest.mark.outside
async def test_a_spent_usage_limit_is_heard_from_the_answers_head_before_the_client_can_have_any_of_it(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    # Claude Code ends the turn in StopFailure once it has the refusal, so why it failed must already be heard.
    rest = asyncio.Event()
    refusal = b'{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}'

    async def refused(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            status=429,
            headers={
                "Content-Type": "application/json",
                "anthropic-ratelimit-unified-status": "rejected",
                "anthropic-ratelimit-unified-reset": "1790791200",
            },
        )
        await response.prepare(request)
        await rest.wait()
        await response.write(refusal)
        await response.write_eof()
        return response

    _, wire = await serve(refused)
    asked = asyncio.create_task(post(wire.proxy))
    await patiently(lambda: any(isinstance(seen, Answering) for seen in wire.seen), moved=lambda: len(wire.seen))
    [answering] = [seen for seen in wire.seen if isinstance(seen, Answering)]
    assert (answering.status, answering.limit, asked.done()) == (429, UsageLimitReached(RESETS), False)
    rest.set()
    status, _, body = await asked
    assert (status, body) == (429, refusal)
    assert answering.exchange == only_exchange(wire).exchange


@pytest.mark.outside
async def test_a_held_request_never_reaches_the_api_and_is_answered_with_the_routes_words(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Synthesize("(stayed silent)", root(SYSTEM))
    status, headers, body = await post(wire.proxy)
    assert upstream.asked == []
    assert status == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    # A whole message with the one text block, ended, as the API would have streamed it.
    whole, rest = frames(body)
    assert rest == b""
    reply = assemble([parse(frame) for frame in whole], streamed=True)
    assert isinstance(reply, Written)
    assert (reply.message.model, reply.message.content, reply.message.stop_reason) == (
        "claude-opus-5-5",
        (Text("(stayed silent)"),),
        "end_turn",
    )
    # Recorded with the message the bytes the client got carry.
    exchange = only_exchange(wire)
    assert exchange.kind == MainTurn(None)
    assert isinstance(exchange.reply, Synthetic)
    assert exchange.reply.written == reply
    assert [type(seen) for seen in wire.seen] == [Sent, Received, Exchanged]
    # Received as the client sent it: the bytes it posted and its own credentials.
    received = wire.seen[1]
    assert isinstance(received, Received)
    assert (received.path, received.body) == ("/v1/messages?beta=true", REQUEST)
    assert ("Authorization", "Bearer the-clients-own") in received.headers


@pytest.mark.outside
async def test_an_appended_request_reaches_the_api_with_the_tail_after_its_newest_block_and_says_so(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Send((Tail("[hands] how they stand"),), span=root(SYSTEM))
    status, _, body = await post(wire.proxy)
    assert (status, body) == (200, b"".join(STREAM))
    [(_, _, asked_body)] = upstream.asked
    came = json.loads(REQUEST)
    [newest] = came["messages"]
    assert json.loads(asked_body) == {
        **came,
        "messages": [{**newest, "content": [*newest["content"], {"type": "text", "text": "[hands] how they stand"}]}],
    }
    exchange = only_exchange(wire)
    # [LAW:verifiable-goals] Sent is what the brain supplied. Received
    # must hold the actual bytes read by the upstream after routing.
    [sent] = [event for event in wire.seen if isinstance(event, Sent)]
    [received] = [event for event in wire.seen if isinstance(event, Received)]
    assert (sent.exchange, sent.body) == (exchange.exchange, came)
    assert (received.exchange, received.body) == (exchange.exchange, asked_body)
    assert isinstance(exchange.reply, Reached)
    # The line says what was added and how big the request was as the client sent it.
    assert (exchange.changes, exchange.request_bytes) == ((Tail("[hands] how they stand"),), len(REQUEST))


UNIT = Span("4bf92f3577b34da6a3ce929d0e0e4736", "1111111111111111", "00f067aa0ba902b7")


@pytest.mark.outside
@pytest.mark.parametrize("route", [Send(span=UNIT), Synthesize("(stayed silent)", UNIT)], ids=["sent", "synthetic"])
async def test_a_request_is_recorded_with_the_span_its_route_chose_sent_or_synthesized(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]], route: Route
) -> None:
    _, wire = await serve(streamed)
    wire.route = lambda _sent: route
    await post(wire.proxy)
    assert only_exchange(wire).span == UNIT


@pytest.mark.outside
async def test_a_request_the_tail_cannot_be_appended_to_goes_on_as_it_came(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Send((Tail("tail"),), span=root(SYSTEM))
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        status, _, _ = await post(wire.proxy, body=b"not json")
    finally:
        logger.remove(sink)
    [(_, _, asked_body)] = upstream.asked
    assert (status, asked_body, only_exchange(wire).changes) == (200, b"not json", ())
    assert [error.startswith("the proxy could not change exchange") for error in errors] == [True]


@pytest.mark.outside
async def test_a_request_holding_a_string_cut_mid_emoji_still_goes_on_with_the_tail(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Send((Tail("tail"),), span=root(SYSTEM))
    # JSON.stringify writes half a surrogate pair as its escape; parsed, it is a lone surrogate UTF-8 cannot encode.
    cut = REQUEST.replace(b'"text": "hi"', b'"text": "hi \\ud83d"')
    status, _, _ = await post(wire.proxy, body=cut)
    [(_, _, asked_body)] = upstream.asked
    [newest] = json.loads(asked_body)["messages"]
    assert (status, newest["content"][0]["text"], newest["content"][-1], only_exchange(wire).changes) == (
        200,
        "hi \ud83d",
        {"type": "text", "text": "tail"},
        (Tail("tail"),),
    )


@pytest.mark.outside
async def test_a_held_request_that_did_not_ask_for_a_stream_is_answered_whole(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)
    wire.route = lambda _sent: Synthesize("(interrupted)", root(SYSTEM))
    status, headers, body = await post(wire.proxy, REQUEST.replace(b'"stream": true', b'"stream": false'))
    assert upstream.asked == []
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    answer = json.loads(body)
    assert (answer["content"], answer["stop_reason"], answer["model"]) == (
        [{"type": "text", "text": "(interrupted)"}],
        "end_turn",
        "claude-opus-5-5",
    )


@pytest.mark.outside
async def test_a_route_that_raises_is_logged_and_the_request_goes_on_as_it_came(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
) -> None:
    upstream, wire = await serve(streamed)

    def broken(_sent: Sent) -> Route:
        raise RuntimeError("the stage fell over")

    wire.route = broken
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        status, _, body = await post(wire.proxy)
    finally:
        logger.remove(sink)
    assert (status, body) == (200, b"".join(STREAM))
    assert len(upstream.asked) == 1
    assert [error.startswith("the proxy's route failed") for error in errors] == [True]
    # Routed by nobody, it is made for no unit of work: the root of a trace of its own, at the sizes OTLP carries.
    span = only_exchange(wire).span
    assert span.parent_id is None
    assert (len(span.trace_id), len(span.span_id)) == (32, 16)


def test_the_daemon_keeps_one_audit_line_per_exchange_and_nothing_per_event() -> None:
    lines: list[Entry] = []
    observe = wire_to(lines.append)
    exchange = Exchanged(
        "e1",
        None,
        MainTurn(None),
        None,
        "POST",
        "/v1/messages",
        1,
        (),
        1.0,
        2.0,
        Unreached("refused", 3.0),
        False,
        root(SYSTEM),
    )
    observe(Sent("e1", None, MainTurn(None), None, None))
    observe(Heard("e1", TextDelta(0, "hi")))
    observe(exchange)
    assert lines == [exchange]
    failure = Answered({"error": {"message": "Login expired · private@example.org"}})
    rejected = replace(exchange, reply=Reached(401, 2.0, 3.0, 42, failure))
    observe(rejected)
    assert lines[-1] == replace(exchange, reply=Reached(401, 2.0, 3.0, 42, Unkept()))
    assert "private@example.org" not in json.dumps(encoded(lines[-1]))
    assert rejected.reply == Reached(401, 2.0, 3.0, 42, failure)
    observe(replace(exchange, reply=Reached(200, 2.0, 3.0, 42, failure)))
    assert lines[-1] == replace(exchange, reply=Reached(200, 2.0, 3.0, 42, Unkept()))
    count = replace(exchange, kind=CountTokens())
    observe(
        replace(count, reply=Reached(200, 2.0, 3.0, 42, Answered({"input_tokens": 10, "extra": "private@example.org"})))
    )
    assert lines[-1] == replace(count, reply=Reached(200, 2.0, 3.0, 42, Answered({"input_tokens": 10})))


def test_a_request_hands_cannot_read_is_warned_about_with_all_it_said() -> None:
    logged: list[str] = []
    sink = logger.add(lambda message: logged.append(message.record["message"]), level="WARNING")
    try:
        body = b'{"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "what is this"}]}'
        sent_of(SYSTEM, {"x-claude-code-request-class": "dreaming"}, "/v1/messages", body)
    finally:
        logger.remove(sink)
    assert len(logged) == 1
    assert "'dreaming', a class hands does not know" in logged[0]
    assert logged[0].endswith(body.decode())


MALFORMED = b'{"type":"error","error":{"type":"invalid_request_error","message":"private@example.org messages.0: role \'system\' must precede an \'assistant\' message or end the array"}}'
TOO_LONG = b'{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}'


@pytest.mark.outside
@pytest.mark.parametrize(
    ("route", "status", "said", "told"),
    [
        # hands changed it and the API named one of its messages: hands' bug, by index and role.
        (
            Send((Tail("tail"),), span=root(SYSTEM)),
            400,
            MALFORMED,
            "hands' bug: hands changed (1 changes) exchange req-1 and the API refused it 400 (request-id req_9): messages.0 is role 'user'; invalid_request_error",
        ),
        # hands wrote all of it: hands' bug, whether or not the 400 names a message.
        (
            Send(built=True, span=root(SYSTEM)),
            400,
            TOO_LONG,
            "hands' bug: hands built exchange req-1 and the API refused it 400 (request-id req_9): invalid_request_error",
        ),
        # A 4xx that is not a 400 (a spent limit, expired auth) says nothing of the request's shape.
        (Send(built=True, span=root(SYSTEM)), 429, TOO_LONG, None),
        # The client's own request, untouched: Claude Code's to own.
        (Send(span=root(SYSTEM)), 400, MALFORMED, None),
        # Not a 4xx at all.
        (Send((Tail("tail"),), span=root(SYSTEM)), 500, MALFORMED, None),
    ],
    ids=["changed", "built", "built-429", "untouched", "5xx"],
)
async def test_a_400_on_a_request_hands_built_or_changed_is_logged_as_hands_bug(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]],
    route: Send,
    status: int,
    said: bytes,
    told: str | None,
) -> None:
    async def refused(_request: web.Request) -> web.Response:
        return web.Response(
            status=status, body=said, headers={"Content-Type": "application/json", "request-id": "req_9"}
        )

    _, wire = await serve(refused)
    wire.route = lambda _sent: route
    entries: list[Entry] = []
    sink = logged_to(entries.append, lambda _: True)
    try:
        actual, _, body = await post(wire.proxy)
    finally:
        logger.remove(sink)
    assert (actual, body) == (status, said)
    exchange = only_exchange(wire)
    wire_to(entries.append)(exchange)
    assert "private@example.org" not in json.dumps([encoded(entry) for entry in entries])
    errors = [entry.message.replace(exchange.exchange, "req-1", 1) for entry in entries if isinstance(entry, Logged)]
    assert errors == ([] if told is None else [told])


@pytest.mark.outside
@pytest.mark.parametrize("cut", [False, True], ids=["stream-error", "interrupted-frame"])
async def test_a_failed_stream_reaches_the_client_but_keeps_account_text_out_of_the_audit(
    serve: Callable[[Handler], Awaitable[tuple[Upstream, Wire]]], cut: bool
) -> None:
    error = sse("error", '{"type":"error","error":{"type":"authentication_error","message":"private@example.org"}}')
    sent = STREAM[0] + (error.rstrip() if cut else error)

    async def refusal(_request: web.Request) -> web.Response:
        return web.Response(body=sent, content_type="text/event-stream")

    _, wire = await serve(refusal)
    entries: list[Entry] = []
    sink = logged_to(entries.append, lambda _: True)
    try:
        status, _, body = await post(wire.proxy)
    finally:
        logger.remove(sink)
    assert (status, body) == (200, sent)
    exchange = only_exchange(wire)
    wire_to(entries.append)(exchange)
    assert entries == [exchange]
    assert isinstance(exchange.reply, Reached)
    assert isinstance(exchange.reply.body, Garbled)
    assert ("mid-frame" if cut else "authentication_error") in exchange.reply.body.reason
    assert "private@example.org" not in json.dumps([encoded(entry) for entry in entries])
