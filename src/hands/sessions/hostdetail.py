"""A selected session as its owning host can read it now."""

import json
import re
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Literal

from loguru import logger

from hands.core.dialog import asks
from hands.core.session import Held, Permission, RequestId, Session, SessionId
from hands.core.standing import AtDialog, spoken, standing_of
from hands.core.summaries import bounded
from hands.core.turn import Budget, Said, describe
from hands.sessions.backfill import read_transcript
from hands.sessions.payload import Payload, Rejected, one_of

type DetailKind = Literal["dialog", "update", "standing", "gone"]
DETAIL_KINDS: tuple[DetailKind, ...] = ("dialog", "update", "standing", "gone")


@dataclass(frozen=True)
class Detail:
    kind: DetailKind
    text: str
    permission_request: RequestId | None = None
    membership: str | None = None


# Each link serves a bounded number of reads alongside its standing reports.
MAX_READS = 8
_MAX_DETAIL_CHARS = 64000
# A detail read returns one transcript event. Keep enough of its input and outcome to explain it.
_DETAIL = Budget(opening=1200, said=1200, input=500, result=1200, steps=1, files=0, commits=0, changes=0)


@dataclass(frozen=True)
class HostBusy:
    """All read workers on this connection are occupied. Standing reports keep flowing."""


@dataclass(frozen=True)
class ReadRequest:
    id: str
    session: SessionId

    @classmethod
    def from_fields(cls, fields: Payload) -> "ReadRequest":
        request_id = fields.text("request")
        if not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise Rejected("a detail request needs a connection-scoped request id")
        return cls(request_id, fields.session_id())

    def frame(self) -> str:
        return json.dumps({"kind": "read_detail", "request": self.id, "session_id": self.session})

    def answer(self, detail: Detail | HostBusy) -> str:
        return json.dumps(
            {
                "kind": "detail",
                "request": self.id,
                "session_id": self.session,
                **(
                    {"result": "busy"}
                    if isinstance(detail, HostBusy)
                    else {
                        "result": detail.kind,
                        "text": bounded(detail.text, _MAX_DETAIL_CHARS),
                        **({"membership": detail.membership} if detail.membership is not None else {}),
                        **(
                            {"permission_request": detail.permission_request}
                            if detail.permission_request is not None and len(detail.text) <= _MAX_DETAIL_CHARS
                            else {}
                        ),
                    }
                ),
            }
        )


def request_from(frame: str) -> ReadRequest:
    fields = Payload.parse(frame.encode())
    if fields.text("kind") != "read_detail":
        raise Rejected("this connection accepts only session detail requests")
    return ReadRequest.from_fields(fields)


def answer_from(fields: Payload) -> tuple[ReadRequest, Detail | HostBusy]:
    request = ReadRequest.from_fields(fields)
    if fields.text("result") == "busy":
        return request, HostBusy()
    kind = one_of(fields.text("result"), DETAIL_KINDS, "detail kind")
    permission = fields.optional_text("permission_request")
    if permission is not None and (kind != "dialog" or not permission):
        raise Rejected("only a held permission dialog can carry its request ID")
    return request, Detail(
        kind,
        fields.text("text"),
        RequestId(permission) if permission is not None else None,
        fields.optional_text("membership"),
    )


async def read_detail(
    find: Callable[[SessionId], Session | None],
    session_id: SessionId,
    *,
    refresh: Callable[[SessionId], Awaitable[None]] | None = None,
) -> Detail:
    """Only local membership can name the transcript. A dialog that arrived during the read takes precedence."""
    if refresh is not None:
        await refresh(session_id)
    session = find(session_id)
    if session is None:
        return Detail("gone", "This session is no longer on this host.")
    standing = standing_of(session)
    if isinstance(standing, AtDialog):
        return replace(_dialog(standing), membership=str(session.generation))

    try:
        reading = await to_thread(read_transcript, session.membership.transcript)
    except FileNotFoundError:
        latest = None
    except OSError:
        # Filesystem paths belong to the host. Record the underlying error there.
        logger.exception("Could not read the transcript of session {}", session_id)
        latest = None
    else:
        latest = None
        for step in reversed(reading.happenings):
            if isinstance(step, Said) and not step.text.strip():
                continue
            latest = step.text if isinstance(step, Said) else describe(step, _DETAIL)
            break

    if refresh is not None:
        await refresh(session_id)
    now = find(session_id)
    if now is None or now.generation != session.generation or now.membership != session.membership:
        return Detail("gone", "The session that was asked about is no longer on this host.")
    standing = standing_of(now)
    if isinstance(standing, AtDialog):
        return replace(_dialog(standing), membership=str(session.generation))
    if latest is not None:
        return Detail("update", latest, membership=str(session.generation))
    return Detail(
        "standing",
        f"The session is {spoken(standing)}. No transcript update is available.",
        membership=str(session.generation),
    )


def _dialog(standing: AtDialog) -> Detail:
    if isinstance(standing.by, Held):
        return Detail(
            "dialog",
            f"The session {asks(standing.by.on, whole_permission=True)}",
            standing.by.request if isinstance(standing.by.on, Permission) else None,
        )
    return Detail("standing", f"The session is {spoken(standing)}. Its dialog text is unavailable.")
