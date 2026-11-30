"""An exchange as hands reads it off the wire: the request classified, and the reply's bytes, decoded as their
Content-Encoding says, into typed events.

Read the same way however hands was handed the bytes: the proxy forwarding them, or fritter's copy of them.
"""

import json
import zlib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Protocol

import brotli
import zstandard
from loguru import logger

from hands.clock import Clock
from hands.core.wire import (
    Body,
    Elsewhere,
    Garbled,
    Kind,
    Observed,
    Seconds,
    Sent,
    Unkept,
    Unknown,
    UsageLimitReached,
    WireEvent,
    assemble,
    classify,
    frames,
    is_stream,
    named_class,
    parse,
    session_of,
    unstreamed,
)


def sent_of(clock: Clock, headers: Mapping[str, str], path: str, body: bytes) -> Sent:
    """A request as it leaves for the API, named as a new exchange and classified from its path and body."""
    exchange = clock.uuid()
    session = session_of(headers)
    parsed = _json(body)
    kind = classify(path, parsed, headers)
    if isinstance(kind, Unknown):
        # [LAW:no-silent-failure] a request hands cannot read is said where it will be seen, whole, so the rule it needs
        # can be written from the log alone.
        logger.warning(
            f"hands cannot tell what kind of request this is, so it will not speak the reply: {kind.shape}"
            f" ({len(body)} bytes to {path}, exchange {exchange}, session {session}); the request:\n{body.decode(errors='replace')}"
        )
    return Sent(exchange, session, kind, named_class(headers), parsed)


def shielded(observe: Callable[[Observed], None]) -> Callable[[Observed], None]:
    """What hears the wire, kept from changing it: an observer that raises loses its own event, not the exchange."""

    def tell(observed: Observed) -> None:
        # [LAW:single-enforcer] what hears the wire never changes it, however the exchange reached hands.
        try:
            observe(observed)
        except Exception:
            logger.exception(f"an observer of the wire failed on a {type(observed).__name__}")

    return tell


def _json(body: bytes) -> object:
    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


# The headers the API refuses a subscription's spent usage limit with, and the second its access returns: the body names no
# limit. Claude Code reads that same reset (hands-wire-6ic.gfq).
_LIMIT_STATUS = "anthropic-ratelimit-unified-status"
_LIMIT_RESET = "anthropic-ratelimit-unified-reset"


def spent(status: int, headers: Mapping[str, str]) -> UsageLimitReached | None:
    """The spent usage limit an answer with this status and these headers refuses under; None for any other answer."""
    named = _named(headers)
    match status, named.get(_LIMIT_STATUS):
        case 429, "rejected":
            return UsageLimitReached(_reset(named.get(_LIMIT_RESET, "")))
        case _:
            return None


def _reset(reset: str) -> Seconds | None:
    """The instant a reset header names, or None when it names none a clock can show: read before the proxy passes the
    answer on, so a header the API got wrong cannot fail the answer or the sentence that says it."""
    try:
        return datetime.fromtimestamp(int(reset), UTC).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


class Reader(Protocol):
    """A reply's bytes as they come, and its body once it has ended: read to its end when `cut` is None, and otherwise
    ended early, as `cut` says."""

    def feed(self, plain: bytes, /) -> None: ...
    # [LAW:single-enforcer] the one place that says what a reply known to have ended early is: garbled when hands was
    # reading it, unkept when it was reading none of it. The proxy cannot yet tell an early end from its own failure
    # (promptctl-warnings-2d80.sj1), so it never has a cut to pass.
    def finish(self, cut: str | None, /) -> Body: ...


class _Plain(Protocol):
    """What reads a model reply's bytes once their Content-Encoding is off; how the reply ended is `_Decoded`'s."""

    def feed(self, plain: bytes, /) -> None: ...
    def finish(self) -> Body: ...


def _named(headers: Mapping[str, str]) -> dict[str, str]:
    """Headers by lowercase name, since HTTP names are case-insensitive whatever mapping carried them."""
    return {name.lower(): value for name, value in headers.items()}


def reply_reader(kind: Kind, headers: Mapping[str, str], hear: Callable[[WireEvent], None]) -> Reader:
    """What reads the reply to a request of this kind with these headers: each event heard as its frame completes, and the
    whole at the end; nothing of a reply from elsewhere than the model's endpoint."""
    named = _named(headers)
    match kind:
        case Elsewhere():
            return _Unread()
        case _:
            return _Decoded(
                named.get("content-encoding", "identity"),
                _Events(hear) if is_stream(named.get("content-type", "")) else _Whole(hear),
            )


class _Unread:
    def feed(self, plain: bytes) -> None:
        pass

    def finish(self, cut: str | None) -> Body:
        return Unkept(cut)


class _Events:
    """A streamed reply read frame by frame, each event heard as its frame completes, and assembled at the end."""

    def __init__(self, hear: Callable[[WireEvent], None]) -> None:
        self._hear = hear
        self._pending = b""
        self._events: list[WireEvent] = []

    def feed(self, plain: bytes) -> None:
        whole, self._pending = frames(self._pending + plain)
        for frame in whole:
            event = parse(frame)
            self._events.append(event)
            self._hear(event)

    def finish(self) -> Body:
        if self._pending.strip():
            return Garbled(f"the stream ended mid-frame: {self._pending[:200]!r}")
        return assemble(self._events, streamed=True)


class _Whole:
    """Any other reply, read whole: a message sent without a stream, its events heard once it is all here, a count_tokens
    answer, or an error the API sent instead of a message."""

    def __init__(self, hear: Callable[[WireEvent], None]) -> None:
        self._hear = hear
        self._parts: list[bytes] = []

    def feed(self, plain: bytes) -> None:
        self._parts.append(plain)

    def finish(self) -> Body:
        match unstreamed(b"".join(self._parts)):
            case tuple() as events:
                # [LAW:one-source-of-truth] heard and folded as the stream it stands for, so every listener reads the
                # message the one way, however it came.
                for event in events:
                    self._hear(event)
                return assemble(events, streamed=False)
            case unread:
                return unread


class _Decoded:
    """A reader handed the reply's bytes with their Content-Encoding taken off; what cannot be read is the reply's record."""

    def __init__(self, encoding: str, reader: _Plain) -> None:
        self._decode = _decoder(encoding)
        self._reader = reader
        self._error: str | None = None

    def feed(self, chunk: bytes) -> None:
        if self._error is not None:
            return
        try:
            self._reader.feed(self._decode(chunk))
        except Exception as error:
            self._fail(error)

    def finish(self, cut: str | None) -> Body:
        # hands' reading failing comes before the reply's end, and is what the record says when both happened.
        if self._error is not None:
            return Garbled(self._error)
        if cut is not None:
            return Garbled(cut)
        try:
            return self._reader.finish()
        except Exception as error:
            return Garbled(self._fail(error))

    def _fail(self, error: Exception) -> str:
        # [LAW:single-enforcer] what hears the wire never changes it: whatever hands' reading raises, the reply still
        # reaches the client whole. [LAW:no-silent-failure] the failure is the reply's record, and its trace is logged.
        logger.opt(exception=error).warning("the proxy could not read a reply it forwarded")
        self._error = f"hands could not read it: {type(error).__name__}: {error}"
        return self._error


def _decoder(encoding: str) -> Callable[[bytes], bytes]:
    match encoding.strip().lower():
        case "" | "identity":
            return lambda chunk: chunk
        case "gzip" | "x-gzip" | "deflate":
            # 32 + 15: a gzip or zlib header, whichever the reply starts with.
            return zlib.decompressobj(32 + zlib.MAX_WBITS).decompress
        # Claude Code asks for every encoding here, so whichever the API picks is one hands reads.
        case "br":
            return brotli.Decompressor().process
        case "zstd":
            # Across frames: a streamed reply may be flushed as many.
            return zstandard.ZstdDecompressor().decompressobj(read_across_frames=True).decompress
        case other:

            def undecodable(_chunk: bytes) -> bytes:
                raise ValueError(f"Content-Encoding {other!r} is not one hands decodes")

            return undecodable
