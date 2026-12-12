"""What an owning host can tell the hub using only its local session membership."""

from dataclasses import replace
from pathlib import Path

from hands.core.session import (
    AskedQuestion,
    Held,
    Membership,
    Permission,
    Question,
    RequestId,
    Session,
    SessionId,
    Unreported,
)
from hands.sessions.hostdetail import Detail, ReadRequest, answer_from, read_detail
from hands.sessions.payload import Payload


async def test_held_question_supersedes_transcript_even_when_the_file_is_missing(tmp_path: Path) -> None:
    member = Membership(SessionId("shared"), 12, tmp_path, tmp_path / "session.jsonl")
    local = Session(member, Unreported(), None)
    sessions = {member.id: local}
    missing = await read_detail(sessions.get, member.id)
    assert missing.kind == "standing"
    assert "No transcript update" in missing.text

    question = Question((AskedQuestion("Which branch should I use?", (), False),), {})
    sessions[member.id] = replace(local, dialogs=(Held(question, RequestId("branch"), 1.0),))
    pending = await read_detail(sessions.get, member.id)
    assert pending.kind == "dialog"
    assert "Which branch should I use?" in pending.text

    _ = member.transcript.write_text(
        '{"type":"assistant","uuid":"r1","message":{"content":[{"type":"text","text":"Built the release."}]}}\n'
    )
    assert await read_detail(sessions.get, member.id) == pending
    sessions[member.id] = local
    assert await read_detail(sessions.get, member.id) == Detail("update", "Built the release.", membership="0")
    del sessions[member.id]
    assert (await read_detail(sessions.get, member.id)).kind == "gone"


async def test_the_newest_transcript_event_can_follow_the_last_assistant_sentence() -> None:
    path = Path(__file__).parent / "fixtures/turns/waiting-on-a-choice/transcript.jsonl"
    member = Membership(SessionId("waiting"), 12, path.parent, path)
    sessions = {member.id: Session(member, Unreported(), None)}
    assert await read_detail(sessions.get, member.id) == Detail(
        "update", "The user interrupted Claude here.", membership="0"
    )


async def test_only_a_complete_permission_description_carries_the_right_to_answer_it() -> None:
    member = Membership(SessionId("shared"), 12, Path("/work"), Path("/work/transcript"))
    request = ReadRequest("a" * 32, member.id)
    for length, whole in ((1200, True), (65000, False)):
        permission = Permission("Edit", {"new_string": "x" * length + "last word"})
        local = Session(member, Unreported(), None, dialogs=(Held(permission, RequestId("held"), 1.0),))
        detail = await read_detail({member.id: local}.get, member.id)
        _, received = answer_from(Payload.parse(request.answer(detail).encode()))
        assert isinstance(received, Detail)
        assert ("last word" in received.text) == whole
        assert (received.permission_request == RequestId("held")) == whole
