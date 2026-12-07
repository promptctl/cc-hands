"""The tap: a wrapped session's exchange, copied to hands by its fritter, is read as the proxy reads the brain's."""

import asyncio
import base64
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
from aiohttp import web
from loguru import logger

from hands.clock import SYSTEM
from hands.core.events import Closed
from hands.core.session import PromptId, SessionId
from hands.core.wire import (
    Block,
    Elsewhere,
    Exchanged,
    Fork,
    Garbled,
    Heard,
    Kind,
    MainTurn,
    Message,
    Observed,
    Reached,
    Sent,
    Subagent,
    Text,
    TextDelta,
    ToolUse,
    Uncopied,
    Unkept,
    Unreached,
    Written,
)
from hands.sessions.audit import CopiesLost, Entry, level
from hands.sessions.bound import bound
from hands.sessions.replies import sent_of
from hands.sessions.tap import _copy, moves, serve_tap, tap_observer
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock

REQUEST = (
    b'{"model": "claude-opus-5-5", "tools": [{"name": "Read"}], "stream": true, "messages": '
    b'[{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}'
)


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


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def request_line(lost: int = 0) -> dict[str, object]:
    headers = [["X-Claude-Code-Session-Id", "s1"], ["Content-Type", "application/json"]]
    return {
        "kind": "request",
        "at": 100.0,
        "method": "POST",
        "path": "/v1/messages?beta=true",
        "headers": headers,
        "body": b64(REQUEST),
        "lost": lost,
    }


HEAD: Mapping[str, object] = {
    "kind": "response",
    "at": 100.5,
    "status": 200,
    "headers": [["Content-Type", "text/event-stream"]],
}
CHUNKS: list[Mapping[str, object]] = [
    {"kind": "bytes", "at": 101.0 + index, "bytes": b64(chunk)} for index, chunk in enumerate(STREAM)
]
END: Mapping[str, object] = {"kind": "end", "at": 110.0, "error": ""}


@pytest.fixture
def socket_path() -> Iterator[Path]:
    # Short on purpose: macOS caps a unix socket path near 104 bytes.
    root = Path(tempfile.mkdtemp(prefix="tap-", dir="/tmp")).resolve()
    yield root / "wire.sock"
    shutil.rmtree(root)


class Heard_:
    def __init__(self) -> None:
        self.observed: list[Observed] = []
        self.entries: list[Entry] = []
        self.done = asyncio.Event()
        self.text_seen = asyncio.Event()

    def observe(self, observed: Observed) -> None:
        self.observed.append(observed)
        if isinstance(observed, Exchanged):
            self.done.set()
        if isinstance(observed, Heard) and isinstance(observed.event, TextDelta):
            self.text_seen.set()

    def exchanged(self) -> Exchanged:
        [exchanged] = [observed for observed in self.observed if isinstance(observed, Exchanged)]
        return exchanged


@pytest.fixture
async def tap(socket_path: Path) -> AsyncIterator[Heard_]:
    heard = Heard_()
    tapped = await serve_tap(
        socket_path, heard.observe, heard.entries.append, clock=VirtualClock(epoch=datetime.fromtimestamp(999.0, UTC))
    )
    yield heard
    await tapped.close()


def encoded(lines: Sequence[Mapping[str, object]]) -> bytes:
    """Lines as a fritter writes them to its copy."""
    return b"".join(json.dumps(line).encode() + b"\n" for line in lines)


async def copy(path: Path, lines: Sequence[Mapping[str, object]], raw: bytes = b"") -> None:
    _, writer = await asyncio.open_unix_connection(str(path))
    writer.write(encoded(lines) + raw)
    await writer.drain()
    writer.close()


@pytest.mark.outside
async def test_a_copied_exchange_is_the_wire_s_values_with_the_session_s_id(tap: Heard_, socket_path: Path) -> None:
    await copy(socket_path, [request_line(), HEAD, *CHUNKS, END])
    await asyncio.wait_for(tap.done.wait(), 5)

    sent = tap.observed[0]
    assert isinstance(sent, Sent)
    assert (sent.session, sent.kind) == (SessionId("s1"), MainTurn(None))
    deltas = [
        observed.event.text
        for observed in tap.observed
        if isinstance(observed, Heard) and isinstance(observed.event, TextDelta)
    ]
    assert deltas == ["hello ", "from the wire"]
    exchanged = tap.exchanged()
    assert (exchanged.exchange, exchanged.session, exchanged.kind, exchanged.path, exchanged.changes) == (
        sent.exchange,
        SessionId("s1"),
        MainTurn(None),
        "/v1/messages?beta=true",
        (),
    )
    assert (exchanged.requested_at, exchanged.sent_at, exchanged.request_bytes) == (100.0, 100.0, len(REQUEST))
    match exchanged.reply:
        case Reached(
            status=200, first_byte_at=101.0, last_byte_at=107.0, reply_bytes=size, body=Written(message=message)
        ):
            assert size == sum(len(chunk) for chunk in STREAM)
            assert message.content == (Text("hello from the wire"),)
            assert message.stop_reason == "end_turn"
        case other:
            pytest.fail(f"the reply was read as {other!r}")
    assert tap.entries == []
    # A wrapped session's exchange is made for no unit of hands' work: the root of a trace of its own.
    assert exchanged.span.parent_id is None
    assert (len(exchanged.span.trace_id), len(exchanged.span.span_id)) == (32, 16)


@pytest.mark.outside
async def test_a_reply_from_elsewhere_than_the_model_s_endpoint_is_kept_as_its_size_alone(
    tap: Heard_, socket_path: Path
) -> None:
    profile = b'{"account": {"email_address": "user@example.com"}, "raw_key": "sk-ant-secret"}'
    await copy(
        socket_path,
        [
            {**request_line(), "method": "GET", "path": "/api/oauth/profile", "body": None},
            {**HEAD, "headers": [["Content-Type", "application/json"]]},
            {"kind": "bytes", "at": 101.0, "bytes": b64(profile)},
            END,
        ],
    )
    await asyncio.wait_for(tap.done.wait(), 5)
    exchanged = tap.exchanged()
    assert exchanged.kind == Elsewhere("/api/oauth/profile")
    assert exchanged.reply == Reached(200, 101.0, 101.0, len(profile), Unkept(None))


WORKER_STREAM: Mapping[str, object] = {
    **request_line(),
    "method": "GET",
    "path": "/v1/code/sessions/cse_1/worker/events/stream",
    "body": None,
}


@pytest.mark.outside
async def test_a_reply_from_elsewhere_cut_short_is_unkept_with_what_cut_it_and_is_no_error(
    tap: Heard_, socket_path: Path
) -> None:
    # Remote Control's hour-long stream, which the server resets and Claude Code reopens: hands read none of it, so no
    # reading of it failed.
    await copy(
        socket_path, [WORKER_STREAM, HEAD, CHUNKS[0], {**END, "error": "the reply ended early: context canceled"}]
    )
    await asyncio.wait_for(tap.done.wait(), 5)
    exchanged = tap.exchanged()
    assert exchanged.reply == Reached(
        200, 101.0, 101.0, len(STREAM[0]), Unkept("the reply ended early: context canceled")
    )
    assert level(exchanged) == "info"


@pytest.mark.outside
async def test_a_copy_from_elsewhere_that_breaks_off_is_garbled_since_hands_could_not_read_its_own_copy(
    tap: Heard_, socket_path: Path
) -> None:
    await copy(socket_path, [WORKER_STREAM, HEAD, CHUNKS[0]])
    await asyncio.wait_for(tap.done.wait(), 5)
    exchanged = tap.exchanged()
    assert isinstance(reply := exchanged.reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert "broke off" in reply.body.reason
    assert level(exchanged) == "error"


@pytest.mark.outside
async def test_copies_lost_before_this_one_are_a_line_of_the_session_that_lost_them(
    tap: Heard_, socket_path: Path
) -> None:
    await copy(socket_path, [request_line(lost=3), HEAD, *CHUNKS, END])
    await asyncio.wait_for(tap.done.wait(), 5)
    assert tap.entries == [CopiesLost(SessionId("s1"), 3)]


@pytest.mark.outside
async def test_a_reply_cut_short_upstream_is_garbled_with_what_cut_it(tap: Heard_, socket_path: Path) -> None:
    await copy(socket_path, [request_line(), HEAD, *CHUNKS[:3], {**END, "error": "the reply ended early: EOF"}])
    await asyncio.wait_for(tap.done.wait(), 5)
    assert isinstance(reply := tap.exchanged().reply, Reached)
    assert reply.body == Garbled("the reply ended early: EOF")


@pytest.mark.outside
async def test_a_reply_hands_could_not_read_before_it_was_cut_short_is_garbled_with_what_hands_could_not_read(
    tap: Heard_, socket_path: Path
) -> None:
    unreadable = {"kind": "bytes", "at": 102.0, "bytes": b64(b"event: content_block_delta\ndata: \xff\xfe\n\n")}
    await copy(
        socket_path, [request_line(), HEAD, CHUNKS[0], unreadable, {**END, "error": "the reply ended early: EOF"}]
    )
    await asyncio.wait_for(tap.done.wait(), 5)
    assert isinstance(reply := tap.exchanged().reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert reply.body.reason.startswith("hands could not read it: UnicodeDecodeError")


@pytest.mark.outside
async def test_an_upstream_never_reached_is_unreached(tap: Heard_, socket_path: Path) -> None:
    await copy(socket_path, [request_line(), {"kind": "unreached", "at": 100.2, "error": "connection refused"}])
    await asyncio.wait_for(tap.done.wait(), 5)
    assert tap.exchanged().reply == Unreached("connection refused", 100.2)


@pytest.mark.outside
async def test_a_copy_that_breaks_off_says_how_far_it_got(tap: Heard_, socket_path: Path) -> None:
    await copy(socket_path, [request_line()])
    await asyncio.wait_for(tap.done.wait(), 5)
    assert isinstance(tap.exchanged().reply, Uncopied)

    tap.done.clear()
    tap.observed.clear()
    await copy(socket_path, [request_line(), HEAD, *CHUNKS[:2]])
    await asyncio.wait_for(tap.done.wait(), 5)
    reply = tap.exchanged().reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert "broke off" in reply.body.reason


async def test_a_copy_cut_partway_through_its_request_tells_nothing_and_is_no_error_since_its_fritter_counts_it_lost() -> (
    None
):
    # As fritter leaves one when hands has not read for its write deadline: part of the line, then the copy's end.
    heard = Heard_()
    reader = asyncio.StreamReader()
    reader.feed_data(encoded([request_line()])[:60])
    reader.feed_eof()
    await _copy(reader, heard.observe, heard.entries.append, VirtualClock(epoch=datetime.fromtimestamp(999.0, UTC)))
    assert (heard.observed, heard.entries) == ([], [])


@pytest.mark.outside
async def test_a_copy_cut_partway_through_a_line_of_its_reply_broke_off_and_is_not_a_line_hands_cannot_read(
    tap: Heard_, socket_path: Path
) -> None:
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        await copy(socket_path, [request_line(), HEAD], raw=encoded([CHUNKS[0]])[:40])
        await asyncio.wait_for(tap.done.wait(), 5)
    finally:
        logger.remove(sink)
    reply = tap.exchanged().reply
    assert isinstance(reply, Reached)
    assert reply.body == Garbled("the copy broke off: its fritter ended, or hands could not keep reading")
    assert errors == []


@pytest.mark.outside
async def test_a_line_hands_cannot_read_ends_the_copy_as_garbled_and_the_next_copy_is_read(
    tap: Heard_, socket_path: Path
) -> None:
    await copy(socket_path, [request_line(), HEAD], raw=b"not json\n")
    await asyncio.wait_for(tap.done.wait(), 5)
    reply = tap.exchanged().reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert "cannot read" in reply.body.reason

    tap.done.clear()
    tap.observed.clear()
    await copy(socket_path, [request_line(), HEAD, *CHUNKS, END])
    await asyncio.wait_for(tap.done.wait(), 5)
    assert isinstance(reply := tap.exchanged().reply, Reached)
    assert isinstance(reply.body, Written)


@pytest.mark.outside
async def test_a_line_out_of_its_order_ends_the_copy_as_broken_and_the_exchange_is_still_told(
    tap: Heard_, socket_path: Path
) -> None:
    await copy(socket_path, [request_line(), CHUNKS[0]])
    await asyncio.wait_for(tap.done.wait(), 5)
    reply = tap.exchanged().reply
    assert isinstance(reply, Uncopied)
    assert "Chunk line out of its order" in reply.reason

    tap.done.clear()
    tap.observed.clear()
    await copy(socket_path, [request_line(), HEAD, HEAD])
    await asyncio.wait_for(tap.done.wait(), 5)
    reply = tap.exchanged().reply
    assert isinstance(reply, Reached)
    assert isinstance(reply.body, Garbled)
    assert "Response line out of its order" in reply.body.reason


def fed(lines: Sequence[Mapping[str, object]]) -> asyncio.StreamReader:
    """A copy whose lines so far have come, and whose next has not: its reading waits on it."""
    reader = asyncio.StreamReader()
    reader.feed_data(encoded(lines))
    return reader


async def text_heard(heard: Heard_) -> None:
    await asyncio.wait_for(heard.text_seen.wait(), 5)


CANCELLED = Garbled("hands stopped reading the copy: cancelled, as hands stopped")


async def test_a_copy_cancelled_mid_reply_ends_its_exchange_once_and_stays_cancelled() -> None:
    heard = Heard_()
    reading = asyncio.create_task(
        _copy(
            fed([request_line(), HEAD, *CHUNKS[:3]]),
            heard.observe,
            heard.entries.append,
            VirtualClock(epoch=datetime.fromtimestamp(999.0, UTC)),
        )
    )
    await text_heard(heard)
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    [sent] = [observed for observed in heard.observed if isinstance(observed, Sent)]
    exchanged = heard.exchanged()
    assert exchanged.exchange == sent.exchange
    reply = exchanged.reply
    assert isinstance(reply, Reached)
    assert reply.body == CANCELLED


@pytest.mark.outside
async def test_a_copy_still_coming_when_the_tap_closes_has_ended_its_exchange_once_the_close_returns(
    socket_path: Path,
) -> None:
    heard = Heard_()
    tap = await serve_tap(
        socket_path, heard.observe, heard.entries.append, clock=VirtualClock(epoch=datetime.fromtimestamp(999.0, UTC))
    )
    _, writer = await asyncio.open_unix_connection(str(socket_path))
    writer.write(encoded([request_line(), HEAD, *CHUNKS[:3]]))
    await writer.drain()
    await text_heard(heard)

    await tap.close()
    reply = heard.exchanged().reply
    assert isinstance(reply, Reached)
    assert reply.body == CANCELLED
    writer.close()


async def test_a_reply_reader_that_fails_ends_its_reached_exchange_once_and_its_error_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*_: object) -> object:
        raise RuntimeError("the reader broke")

    monkeypatch.setattr("hands.sessions.tap.reply_reader", failing)
    heard = Heard_()
    with pytest.raises(RuntimeError, match="the reader broke"):
        await _copy(
            fed([request_line(), HEAD]),
            heard.observe,
            heard.entries.append,
            VirtualClock(epoch=datetime.fromtimestamp(999.0, UTC)),
        )
    # The head had come: its status is the API's answer, whatever became of hands' reading of the rest.
    assert heard.exchanged().reply == Reached(
        200, 100.5, 100.5, 0, Garbled("hands stopped reading the copy: RuntimeError: the reader broke")
    )


@pytest.mark.outside
async def test_the_socket_is_the_user_s_alone(tap: Heard_, socket_path: Path) -> None:
    assert (await asyncio.to_thread(socket_path.stat)).st_mode & 0o777 == 0o600


@pytest.mark.outside
@pytest.mark.skipif(shutil.which("curl") is None, reason="needs curl to be the session")
async def test_a_session_under_a_real_fritter_is_answered_by_the_api_and_heard_on_the_wire(
    tap: Heard_, socket_path: Path, fritter: Path
) -> None:

    async def messages(request: web.Request) -> web.StreamResponse:
        assert request.headers["X-Api-Key"] == "the-sessions-own"
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in STREAM:
            await response.write(chunk)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = bound(runner)[0]
    body = socket_path.parent / "request.json"
    body.write_bytes(REQUEST)
    session = (
        'curl -sS -X POST -H "X-Api-Key: the-sessions-own" -H "X-Claude-Code-Session-Id: s1" '
        f'--data-binary @{body} "http://{host}:{port}/v1/messages?beta=true"'
    )
    argv = [
        str(fritter),
        "--socket-dir",
        str(socket_path.parent),
        "--tap",
        f"http://{host}:{port}",
        "--tap-ca",
        "NODE_EXTRA_CA_CERTS",
        "--tap-to",
        str(socket_path),
        "--",
        "sh",
        "-c",
        session,
    ]
    controller, terminal = os.openpty()
    process = await asyncio.create_subprocess_exec(
        *argv, stdin=terminal, stdout=terminal, stderr=terminal, start_new_session=True
    )
    os.close(terminal)
    printed = b""
    loop = asyncio.get_running_loop()
    while chunk := await loop.run_in_executor(None, _read, controller):
        printed += chunk
    await process.wait()
    os.close(controller)
    await asyncio.wait_for(tap.done.wait(), 5)
    await runner.cleanup()

    assert b"".join(STREAM).decode() in printed.decode().replace("\r\n", "\n")
    exchanged = tap.exchanged()
    assert (exchanged.session, exchanged.kind) == (SessionId("s1"), MainTurn(None))
    assert isinstance(exchanged.reply, Reached)
    assert isinstance(exchanged.reply.body, Written)


def _read(fd: int) -> bytes:
    try:
        return os.read(fd, 4096)
    except OSError:  # EIO: the last process holding the terminal let go of it
        return b""


# ── What a session's exchange says of its turn ─────────────────────────────────────────────────────────────────────

TURN = PromptId("p1")


def replied(kind: Kind, stop_reason: str, *content: Block) -> Exchanged:
    message = Message("m1", "claude-opus-5-5", content, stop_reason, {})
    return Exchanged(
        "e1",
        SessionId("s1"),
        kind,
        None,
        "POST",
        "/v1/messages",
        1,
        (),
        1.0,
        1.0,
        Reached(200, 2.0, 3.0, 10, Written(message, True)),
        False,
        root(SYSTEM),
    )


def test_a_reply_that_ends_the_turn_with_text_closes_it_with_its_last_text_as_its_stop_carries_it() -> None:
    thought = replied(MainTurn(TURN), "end_turn", Text("Done."), Text("Pushed."))
    assert moves(thought) == (Closed(SessionId("s1"), TURN, "Pushed."),)


def test_a_turn_without_a_class_header_closed_by_a_system_message_closes_when_its_reply_ends_the_turn() -> None:
    def block(text: str, marked: bool = False) -> dict[str, object]:
        return {"type": "text", "text": text, **({"cache_control": {"type": "ephemeral"}} if marked else {})}

    body = {
        "model": "claude-opus-5-5",
        "system": [block("x-anthropic-billing-header: cc_version=1.0.0.a1b; cc_prompt_id=p1;")],
        "messages": [
            {"role": "user", "content": [block("hi")]},
            {"role": "assistant", "content": [block("hello")]},
            {"role": "user", "content": [block("go on", marked=True)]},
            {"role": "system", "content": [block("Stay brief.")]},
        ],
    }
    sent = sent_of(SYSTEM, {}, "/v1/messages", json.dumps(body).encode())
    assert moves(replied(sent.kind, "end_turn", Text("Pushed."))) == (Closed(SessionId("s1"), TURN, "Pushed."),)


@pytest.mark.parametrize(
    "observed",
    [
        Sent("e1", SessionId("s1"), MainTurn(TURN), None, {}),
        # Claude Code asks again after an end_turn with no text: the turn goes on.
        replied(MainTurn(TURN), "end_turn"),
        replied(MainTurn(TURN), "tool_use", Text("Reading."), ToolUse("t1", "Read", {})),
        replied(MainTurn(None), "end_turn", Text("Done.")),
        replied(Subagent(), "end_turn", Text("Found it.")),
        replied(Fork(), "end_turn", Text("An aside.")),
    ],
)
def test_what_does_not_end_a_turn_the_request_names_closes_nothing(observed: Observed) -> None:
    assert moves(observed) == ()


def test_a_tapped_exchange_is_logged_and_tells_the_registry_its_turn_closed() -> None:
    logged: list[Observed] = []
    heard: list[Closed] = []
    observe = tap_observer(logged.append, heard.append)
    request, reply = (
        Sent("e1", SessionId("s1"), MainTurn(TURN), None, {}),
        replied(MainTurn(TURN), "end_turn", Text("Pushed.")),
    )
    for observed in (request, reply):
        observe(observed)
    assert logged == [request, reply]
    assert heard == [Closed(SessionId("s1"), TURN, "Pushed.")]


def test_a_tapped_turn_s_end_reaches_the_registry_though_the_log_failed_and_the_failure_still_raises() -> None:
    def failing(_: Observed) -> None:
        raise OSError("the log is full")

    heard: list[Closed] = []
    with pytest.raises(OSError, match="the log is full"):
        tap_observer(failing, heard.append)(replied(MainTurn(TURN), "end_turn", Text("Pushed.")))
    assert heard == [Closed(SessionId("s1"), TURN, "Pushed.")]
