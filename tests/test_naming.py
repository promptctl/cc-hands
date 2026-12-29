"""The namer: after a turn, a session keeps a name that still fits its work, is given a new one when the work moves on,
and a reply that is not a name of three words at most is refused; every judging is one wide event."""

import asyncio
import json
import sys
import weakref
from collections.abc import Awaitable, Coroutine
from contextlib import suppress
from pathlib import Path

import pytest

from hands.core.session import Membership, Session, SessionId, Unreported
from hands.sessions.audit import Entry
from hands.sessions.names import Due, Finished, Names, SessionNames
from hands.sessions.spool import title
from hands.sessions.transcript import Held, Titles, TranscriptEnd
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice.naming import NAME_ASKED, Judged, NotAName, asked, judge, keep_naming, parsed
from hands.voice.summary import Summariser, SummaryFailed

SID = SessionId("s1")
PROJECT = Path("/code/cc-hands")


def member(path: Path, id: str = "s1", cwd: Path = PROJECT) -> Membership:
    return Membership(SessionId(id), pid=4242, cwd=cwd, transcript=path)


def written(*names: str) -> str:
    """A transcript Claude Code wrote, its session given each of `names` in turn."""
    records = [{"type": "ai-title", "aiTitle": "A long title Claude Code wrote that nobody sees"}]
    records += [{"type": "custom-title", "customTitle": name, "sessionId": "s1"} for name in names]
    return "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)


def transcript(tmp_path: Path, *names: str, file: str = "s1.jsonl") -> Path:
    path = tmp_path / file
    path.write_text(written(*names))
    return path


def through(*names: str) -> int:
    """How far a name decided against the transcript `written(*names)` read it: all of it."""
    return len(written(*names).encode())


def answering(reply: str, heard: list[str] | None = None) -> Summariser:
    async def name(text: str) -> str:
        if heard is not None:
            heard.append(text)
        return reply

    return name


async def judged(
    path: Path, reply: str, names: Names, heard: list[str] | None = None, beside: tuple[Membership, ...] = ()
) -> WideEvent:
    recorded: list[Entry] = []
    turn = Finished(member(path), "I fixed how sessions are named.")
    await judge(VirtualClock(), turn, names, (turn.membership, *beside), answering(reply, heard), recorded.append)
    [line] = recorded
    assert isinstance(line, WideEvent)
    assert line.event == "name.judged"
    assert line.facts["session"] == SID
    return line


def test_listing_restarts_its_title_read_on_a_replacement_transcript_of_the_same_length(tmp_path: Path) -> None:
    titles = Titles()
    first = transcript(tmp_path, "first")
    assert titles.name(first).name == "first"
    replacement = tmp_path / "new-file"
    _ = replacement.write_text(written("later"))
    _ = replacement.replace(first)
    assert titles.name(first).name == "later"


async def test_the_local_hubs_modern_hook_receives_the_same_guarded_title(tmp_path: Path) -> None:
    clock = VirtualClock()
    source = transcript(tmp_path, "original")
    membership = member(source)
    live = Session(membership, Unreported(), None, generation=1)
    spool = tmp_path / "spool"
    spool.mkdir()
    _ = (spool / f".{membership.id}.{membership.pid}.naming").write_text("newToken")
    names = SessionNames(spool, clock, lambda _sid: live, lambda: None)
    stat = source.stat()
    turn = Finished(membership, "The work changed.", "newToken", 1, TranscriptEnd(f"{stat.st_dev}:{stat.st_ino}", stat.st_size))
    missing = Finished(membership, "An older turn.", "newToken", 1)
    asked: list[str] = []
    await judge(clock, missing, names, (membership,), answering("Old name", asked), lambda _: None)
    assert not asked and not list(spool.glob("*.title"))
    await judge(clock, turn, names, (membership,), answering("Local name", []), lambda _: None)
    guarded = spool / f"{membership.id}.{membership.pid}.newToken.title"
    assert guarded.is_file() and not (spool / f"{membership.id}.title").exists()
    assert names.current(membership.id, "original") == "Local name"


async def test_a_session_whose_work_moved_on_is_given_a_new_name_at_its_next_prompt(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    heard: list[str] = []
    line = await judged(transcript(tmp_path, "auth refactor"), '"Naming fix."', names, heard)
    assert (line.outcome, line.facts["judged"], line.facts["before"], line.facts["name"]) == (
        "ok",
        Judged.RENAMED,
        "auth refactor",
        "Naming fix",
    )
    assert names.pending(SID) == Due("Naming fix", "auth refactor", through("auth refactor"))
    # The model is shown the name the session has now, and the last thing it said.
    assert heard == [asked("auth refactor", [], "I fixed how sessions are named.")]
    assert "Its name now: auth refactor" in heard[0]
    assert "I fixed how sessions are named." in heard[0]


async def test_a_session_with_no_name_yet_is_given_its_first(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    line = await judged(transcript(tmp_path), "naming fix", names)
    assert (line.facts["judged"], line.facts["before"], line.facts["name"]) == (Judged.RENAMED, None, "naming fix")
    assert names.pending(SID) == Due("naming fix", None, through())


async def test_waiting_names_release_full_replies_and_judge_the_same_excerpts_in_order(tmp_path: Path) -> None:
    class ClosingReply(str):
        pass

    membership = member(transcript(tmp_path, "original title"))
    names = Names(tmp_path / "spool")
    first_prompt, second_prompt, third_prompt = (asyncio.Future[str]() for _ in range(3))
    prompts = iter((first_prompt, second_prompt, third_prompt))
    release = asyncio.Future[str]()

    def name(prompt: str) -> Awaitable[str]:
        next(prompts).set_result(prompt)
        return release

    def finish(closing: str) -> tuple[weakref.ReferenceType[ClosingReply], str]:
        reply = ClosingReply("x" * 1_000_000 + closing)
        names.finished(Finished(membership, reply))
        return weakref.ref(reply), asked("new title", (), reply)

    naming: Coroutine[object, object, None] = keep_naming(
        VirtualClock(), names, lambda: (membership,), name, lambda _: None
    )
    worker = asyncio.create_task(naming)
    try:
        names.finished(Finished(membership, "the first turn"))
        assert await first_prompt == asked("original title", (), "the first turn")
        first, earlier = finish("the second turn")
        second, later = finish("the third turn")
        retained = sum(sys.getsizeof(reference()) for reference in (first, second) if reference() is not None)
        assert retained == 0

        release.set_result("new title")
        assert [await second_prompt, await third_prompt] == [earlier, later]
        assert names.current(SID, "original title") == "new title"
    finally:
        _ = worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


async def test_a_name_that_still_fits_is_kept_and_nothing_is_given(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    # Whoever set it: a name given at the keyboard is judged as one hands gave.
    line = await judged(transcript(tmp_path, "old name", "naming fix"), "naming fix", names)
    assert (line.outcome, line.facts["judged"], line.facts["name"]) == ("ok", Judged.KEPT, "naming fix")
    assert names.pending(SID) is None


async def test_a_reply_longer_than_three_words_is_refused_and_the_session_keeps_its_name(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    line = await judged(transcript(tmp_path, "auth refactor"), "fixing the session naming bug", names)
    assert (line.outcome, line.facts["judged"], line.facts["reply"]) == (
        "failed",
        Judged.REFUSED,
        "fixing the session naming bug",
    )
    assert "name" not in line.facts
    assert names.pending(SID) is None


async def test_a_model_that_fails_leaves_the_name_as_it_is_and_says_why(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    recorded: list[Entry] = []

    async def failing(_text: str) -> str:
        raise SummaryFailed("the model returned no summary")

    await judge(
        VirtualClock(),
        Finished(member(transcript(tmp_path, "auth refactor")), "done"),
        names,
        (),
        failing,
        recorded.append,
    )
    [line] = recorded
    assert isinstance(line, WideEvent)
    assert (line.outcome, line.facts["judged"]) == ("failed", Judged.FAILED)
    assert "no summary" in (line.error or "")
    assert names.pending(SID) is None


async def test_a_name_that_cannot_be_read_is_not_judged(tmp_path: Path) -> None:
    path = tmp_path / "s1.jsonl"
    path.write_text('{"type":"custom-title"}\n')
    heard: list[str] = []
    line = await judged(path, "naming fix", Names(tmp_path / "spool"), heard)
    assert (line.outcome, line.facts["judged"]) == ("failed", Judged.UNREAD)
    assert heard == []


async def test_a_later_name_replaces_one_not_yet_given(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    await judged(transcript(tmp_path), "first idea", names)
    await judged(transcript(tmp_path), "second idea", names)
    assert names.pending(SID) == Due("second idea", None, through())
    # The one left for the session's next prompt is the later.
    _through, _against, offered = title(tmp_path / "spool", SID).read_text().splitlines()
    assert json.loads(offered)["hookSpecificOutput"]["sessionTitle"] == "second idea"


async def test_a_name_decided_and_not_yet_given_is_the_one_judged_and_kept(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    path = transcript(tmp_path, "auth refactor")
    await judged(path, "naming fix", names)
    heard: list[str] = []
    # The session has not prompted since, so Claude Code still holds the old name; the decided one is what it will have.
    line = await judged(path, "naming fix", names, heard)
    assert (line.facts["judged"], line.facts["before"]) == (Judged.KEPT, "naming fix")
    assert "Its name now: naming fix" in heard[0]
    # Still decided against the name Claude Code holds, which is what it is taken back by if Claude Code's changes.
    assert names.pending(SID) == Due("naming fix", "auth refactor", through("auth refactor"))


async def test_a_rename_since_a_decision_is_the_name_judged(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    await judged(transcript(tmp_path, "auth refactor"), "naming fix", names)
    heard: list[str] = []
    line = await judged(transcript(tmp_path, "auth refactor", "my own name"), "my own name", names, heard)
    assert (line.facts["judged"], line.facts["before"], line.facts["pending"]) == (
        Judged.KEPT,
        "my own name",
        Due("naming fix", "auth refactor", through("auth refactor")),
    )
    assert "Its name now: my own name" in heard[0]


async def test_a_name_longer_than_three_words_the_session_already_has_is_kept(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    line = await judged(transcript(tmp_path, "auth token refresh rework"), "auth token refresh rework", names)
    assert (line.facts["judged"], line.facts["name"]) == (Judged.KEPT, "auth token refresh rework")
    assert names.pending(SID) is None


async def test_the_model_is_shown_the_names_of_the_other_sessions_in_the_project_only(tmp_path: Path) -> None:
    names = Names(tmp_path / "spool")
    names.rename(SessionId("s3"), "hook tests", Held(None, 0))
    beside = (
        member(transcript(tmp_path, "naming fix", file="s2.jsonl"), "s2"),
        member(transcript(tmp_path, file="s3.jsonl"), "s3"),
        member(transcript(tmp_path, "elsewhere", file="s4.jsonl"), "s4", cwd=Path("/code/other")),
    )
    heard: list[str] = []
    await judged(transcript(tmp_path), "naming review", names, heard, beside)
    assert "The other sessions in its project: naming fix; hook tests\n" in heard[0]


def test_the_model_is_shown_the_end_of_a_long_closing_where_the_overview_is_then_asked_for_the_name() -> None:
    shown = asked(None, [], "detail " * 400 + "Where it stands: the naming fix is merged.")
    assert shown.endswith("Where it stands: the naming fix is merged.\n</said>\n\n" + NAME_ASKED)
    assert "(the start cut)" in shown


# The last three are replies the naming model gave in the audit: two summaries of the session's closing, and its status.
@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        '""',
        "one two three four",
        "The session is fixing a bug where a landing could wind the mirror ref backward.\n\n- **Plan review:** The first reviewer raised three objections",
        "The session's work on the snapshot retention ceiling is finished and waiting on review.\n\n- **State:** PR #791 is open",
        "waiting on knq merge",
    ],
)
def test_what_is_not_a_name_of_one_to_three_words_is_refused(reply: str) -> None:
    with pytest.raises(NotAName):
        parsed(reply, "auth refactor")


def test_a_name_is_its_words_without_the_quotes_emphasis_or_stop_around_them() -> None:
    assert parsed("  'naming   fix'.\n", None) == "naming fix"
    assert parsed("**naming fix**", None) == "naming fix"
