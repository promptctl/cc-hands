"""What an owning host can tell the hub using only its local session membership."""

from dataclasses import replace
from pathlib import Path

from hands.core.session import AskedQuestion, Held, Membership, Question, RequestId, Session, SessionId, Unreported
from hands.sessions.hostdetail import Detail, read_detail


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
    assert await read_detail(sessions.get, member.id) == Detail("update", "The user interrupted Claude here.", membership="0")
