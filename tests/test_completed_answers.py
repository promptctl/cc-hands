"""The session decisions behind questions about completed turns, without a speech pipeline."""

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Protocol, override

from pipecat.frames.frames import Frame
from test_draft_review import BILL, CORRECTED, SHOP, Conversation, call, start
from test_narrator import _prompt, _said
from test_tail import CUT_OFF_MID_TOOL

from hands.core.attention import Attention
from hands.core.delta import Delta
from hands.core.effects import Heard, Story
from hands.core.events import Joined, Prompted, StatusReported, Stopped
from hands.core.session import PromptId, RequestId, SessionId, Untold
from hands.core.status import Busy, Idle, Report, Stamp
from hands.core.stopfailure import StopFailed
from hands.sessions.delta import NoChanges
from hands.sessions.focus import focused
from hands.sessions.overlays import Overlays
from hands.sessions.tail import Tails, TurnSummary
from hands.voice.narrator import narrate
from hands.voice.utterance import Utterance, Utterances

HOW = "Use make unit. I didn't run it."
OTHER = "Billing fixed the invoice."
REQUEST = '{"type":"assistant","uuid":"cmd","message":{"content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"make unit"}}]}}'


def stop(session: SessionId, prompt: str, closing: str | None, *, again: bool = False) -> Stopped:
    return Stopped(session, closing, None, PromptId(prompt), again, Stamp(1500), RequestId(f"stop-{session}-{prompt}"))


def sample_failures() -> str:
    output = (Path(__file__).parent / "fixtures" / "testruns" / "pytest.txt").read_text()
    result = {"type": "tool_result", "tool_use_id": "t1", "content": output, "is_error": True}
    return json.dumps(
        {"uuid": "res", "type": "user", "message": {"role": "user", "content": [result]}}, separators=(",", ":")
    )


class Gate:
    def __init__(self) -> None:
        self.reached: asyncio.Future[None] = asyncio.Future()
        self.released: asyncio.Future[None] = asyncio.Future()


class Paused(NoChanges):
    def __init__(self) -> None:
        self.comparing = Gate()
        self.reading = Gate()

    @override
    async def compare(self, session: SessionId, again: bool) -> None:
        if session == SHOP and not self.comparing.reached.done():
            self.comparing.reached.set_result(None)
            await self.comparing.released

    @override
    async def taken(self, session: SessionId) -> Delta:
        if session == BILL and not self.reading.reached.done():
            self.reading.reached.set_result(None)
            await self.reading.released
        return Delta()


class Notices(Utterances):
    """A receipt for each actual delivery decision, including silence."""

    def __init__(self, desk: Conversation) -> None:
        super().__init__(desk.clock, desk.events.append)
        self.queue: asyncio.Queue[tuple[SessionId, Utterance]] = asyncio.Queue()

    @override
    def heard(self, session: SessionId, heard: Heard | Story) -> Utterance:
        notice = super().heard(session, heard)
        self.queue.put_nowait((session, notice))
        return notice


class NoticeQueue(Protocol):
    def get(self) -> Awaitable[tuple[SessionId, Utterance]]: ...


class Output(Protocol):
    def put(self, item: Frame) -> Awaitable[None]: ...


async def quiet(notices: Notices, *sessions: SessionId) -> None:
    source: NoticeQueue = notices.queue
    for expected in sessions:
        session, notice = await source.get()
        assert session == expected
        assert await notice.settled == "noted"


@asynccontextmanager
async def listening(desk: Conversation, changes: NoChanges | None = None) -> AsyncGenerator[Notices]:
    notices = Notices(desk)
    queued: asyncio.Queue[Frame] = asyncio.Queue()
    async with asyncio.TaskGroup() as group:
        sink: Output = queued
        job: Coroutine[object, object, None] = narrate(
            desk.sessions,
            notices,
            Tails(desk.sessions),
            sink.put,
            Attention,
            Overlays(desk.home),
            desk.held,
            changes,
        )
        reading = group.create_task(job)
        try:
            yield notices
            assert queued.empty()
        finally:
            _ = reading.cancel()


async def test_acceptance_precedes_comparison_and_narration_even_while_the_next_turn_works(tmp_path: Path) -> None:
    paused = Paused()
    desk = Conversation(tmp_path, changes=paused)
    await start(desk)
    await desk.focus(BILL)
    _ = await call(desk, "session_overview", include_quiet=True)
    _ = desk.shop.transcript.write_text(_prompt("p1", CORRECTED) + "\n")
    _ = desk.bill.transcript.write_text(_prompt("b", "Invoice?") + "\n")
    async with listening(desk, paused) as notices:
        await desk.sessions.apply(Prompted(SHOP, 1, None, PromptId("p1"), CORRECTED))
        shop = desk.sessions.apply(stop(SHOP, "p1", HOW))
        await paused.comparing.reached
        first = await call(desk, "follow_session", which="listed", name="Shop", question="answer")
        assert HOW in str(first["turn"])
        assert "still reading" in str(first["turn"])
        await desk.sessions.apply(Prompted(BILL, 2, None, PromptId("b"), "Invoice?"))
        await desk.sessions.apply(stop(BILL, "b", OTHER))
        await paused.reading.reached
        paused.comparing.released.set_result(None)
        await shop
        await desk.sessions.apply(Prompted(SHOP, 3, None, PromptId("p2"), "Look at documentation"))
        await desk.sessions.apply(StatusReported(SHOP, Report(Busy(), Stamp(3000)), at=3))
        latest = await call(desk, "follow_session", which="selected", question="answer")
        assert latest["turn"] == first["turn"]
        assert latest["now"] == "working"
        pending = await call(desk, "follow_session", which="selected", question="tests", answer_id=first["answer_id"])
        assert "still reading" in str(pending["error"])
        paused.reading.released.set_result(None)
        await quiet(notices, BILL, SHOP)
        ready = await call(desk, "follow_session", which="selected", question="answer")
        assert HOW in str(ready["turn"])
        assert OTHER not in str(ready)
        assert ready["answer_id"] == first["answer_id"]
        assert ready["now"] == "working"
        none = await call(desk, "follow_session", which="selected", question="tests", answer_id=first["answer_id"])
        assert "No test result" in str(none["error"])
        assert focused(desk.home) == BILL
        assert OTHER in str((await call(desk, "tell_turn", session=BILL))["turn"])
        assert ready["turn"] == (await call(desk, "tell_turn", session=SHOP))["turn"]
        assert focused(desk.home) == SHOP
        assert not desk.writes
        assert not desk.children.asked


async def test_a_repeated_stop_and_a_restart_cannot_borrow_an_old_answer(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    await desk.sessions.apply(Prompted(SHOP, 1, None, PromptId("p1"), CORRECTED))
    await desk.sessions.apply(stop(SHOP, "p1", HOW))
    first = await call(desk, "tell_turn", session=SHOP)
    await desk.sessions.apply(stop(SHOP, "p1", HOW, again=True))
    changed = await call(desk, "expand", session=SHOP, part="the tests", answer_id=first["answer_id"])
    assert "changed" in str(changed["error"])
    second = await call(desk, "tell_turn", session=SHOP)
    assert second["answer_id"] != first["answer_id"]
    await desk.sessions.apply(Joined(desk.shop, "compact"))
    assert await call(desk, "tell_turn", session=SHOP) == second
    await desk.sessions.apply(Joined(replace(desk.shop, pid=900), "resume"))
    stale = await call(desk, "follow_session", which="listed", name="Shop", question="answer")
    assert stale["kind"] == "absent"
    assert HOW not in str(stale)
    async with listening(desk) as notices:
        await quiet(notices, SHOP, SHOP)
        assert desk.held.of(SHOP) is None
        assert "error" in await call(desk, "tell_turn", session=SHOP)
        assert "error" in await call(desk, "expand", session=SHOP, part="the tests")


async def test_an_unreadable_record_an_interruption_and_a_failure_do_not_claim_a_result(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    async with listening(desk) as notices:
        await desk.sessions.apply(Prompted(SHOP, 1, None, PromptId("p0"), CORRECTED))
        await desk.sessions.apply(stop(SHOP, "p0", HOW))
        await quiet(notices, SHOP)
        missing = await call(desk, "tell_turn", session=SHOP)
        assert HOW in str(missing["turn"])
        assert "could not read" in str(missing["turn"])
        assert "could not read" in str((await call(desk, "expand", session=SHOP, part="the tests"))["error"])
        _ = desk.shop.transcript.write_text("\n".join([_prompt("p1", "Run tests"), REQUEST, CUT_OFF_MID_TOOL]) + "\n")
        await desk.sessions.apply(Prompted(SHOP, 2, None, PromptId("p1"), "Run tests"))
        await desk.sessions.apply(stop(SHOP, "p1", None))
        await quiet(notices, SHOP)
        cut = await call(desk, "tell_turn", session=SHOP)
        assert "interrupted" in str(cut["turn"])
        assert HOW not in str(cut)
        no_result = await call(desk, "expand", session=SHOP, part="the tests")
        assert "result is missing" in str(no_result["error"])
        await desk.sessions.apply(Prompted(SHOP, 3, None, PromptId("p2"), "Try again"))
        await desk.sessions.apply(replace(stop(SHOP, "p2", None), failure=StopFailed("rate_limit", None)))
        await quiet(notices, SHOP)
        failed = await call(desk, "tell_turn", session=SHOP)
        assert "could not finish" in str(failed["error"])
        assert "rate_limit" in str(failed["error"])
        assert not desk.children.asked
        assert not desk.writes


async def finish_how_to(desk: Conversation, notices: Notices) -> None:
    _ = desk.shop.transcript.write_text(_prompt("p1", CORRECTED) + "\n" + _said("reply", HOW) + "\n")
    await desk.sessions.apply(Prompted(SHOP, 1, None, PromptId("p1"), CORRECTED))
    await desk.sessions.apply(stop(SHOP, "p1", HOW))
    await quiet(notices, SHOP)


async def finish_suite(desk: Conversation, notices: Notices) -> None:
    with desk.shop.transcript.open("a") as records:
        _ = records.write("\n".join([_prompt("p2", "Run the suite"), REQUEST, sample_failures()]) + "\n")
    await desk.sessions.apply(Prompted(SHOP, 2, None, PromptId("p2"), "Run the suite"))
    await desk.sessions.apply(stop(SHOP, "p2", "Two tests failed."))
    await quiet(notices, SHOP)


async def test_only_the_new_turns_runner_can_name_the_failures(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    async with listening(desk) as notices:
        await finish_how_to(desk, notices)
        first = await call(desk, "follow_session", which="listed", name="Shop", question="answer")
        await finish_suite(desk, notices)
        stale = await call(desk, "follow_session", which="selected", question="tests", answer_id=first["answer_id"])
        assert "changed" in str(stale["error"])
        latest = await call(desk, "follow_session", which="selected", question="answer")
        assert latest["answer_id"] != first["answer_id"]
        failures = await call(desk, "follow_session", which="selected", question="tests", answer_id=latest["answer_id"])
        assert failures["answer_id"] == latest["answer_id"]
        failed = str(failures["parts"])
        assert "2 failed" in failed
        assert "test_divides" in failed
        assert "test_names" in failed
        assert HOW not in failed
        assert not desk.writes
        assert not desk.children.asked


async def test_a_stop_inherited_from_before_resume_cannot_answer_for_the_new_process(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    sessions = desk.sessions
    await sessions.apply(Prompted(SHOP, 1, None, PromptId("p1"), CORRECTED))
    await sessions.apply(StatusReported(SHOP, Report(Busy(), Stamp(1000)), at=1))
    await sessions.apply(StatusReported(SHOP, Report(Idle(), Stamp(2000)), at=2))
    assert isinstance(sessions.live_sessions()[SHOP].turn, Untold)
    await sessions.apply(Joined(replace(desk.shop, pid=700), "resume"))
    await sessions.apply(stop(SHOP, "p1", HOW))
    late = await call(desk, "tell_turn", session=SHOP)
    assert "error" in late
    assert HOW not in str(late)
    await sessions.apply(Prompted(SHOP, 3, None, PromptId("p2"), "Another question"))
    await sessions.apply(stop(SHOP, "p2", "New answer."))
    assert "New answer." in str((await call(desk, "tell_turn", session=SHOP))["turn"])


class Transcript(Protocol):
    def tell(
        self, session: SessionId, turn: PromptId | None, closing: str | None, *, current: Callable[[], bool] = ...
    ) -> Awaitable[TurnSummary | None]: ...

    def spoken(self, summary: TurnSummary, *, current: Callable[[], bool] = ...) -> Awaitable[None]: ...


async def test_a_replaced_reader_cannot_consume_the_next_sessions_steps(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    sessions = desk.sessions
    prompt = PromptId("p1")
    await sessions.apply(Prompted(SHOP, 1, None, prompt, CORRECTED))
    await sessions.apply(stop(SHOP, prompt, HOW))
    old = sessions.completed(SHOP)
    assert old is not None
    replacement = replace(desk.shop, pid=605, transcript=tmp_path / "replacement.jsonl")
    _ = replacement.transcript.write_text("\n".join([_prompt(prompt, "Run tests"), REQUEST, sample_failures()]) + "\n")
    tails: Transcript = Tails(sessions)
    await sessions.apply(Joined(replacement, "resume"))
    assert await tails.tell(SHOP, prompt, old.closing, current=lambda: sessions.owns(old)) is None
    new = await tails.tell(SHOP, prompt, None)
    assert new is not None
    await tails.spoken(new, current=lambda: sessions.owns(old))
    assert await tails.tell(SHOP, prompt, None) == new
    await tails.spoken(new)
    after = await tails.tell(SHOP, prompt, None)
    assert after is not None
    assert not after.turn.steps


async def test_repeated_stop_with_no_new_steps_gives_one_usable_reference(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    async with listening(desk) as notices:
        await finish_how_to(desk, notices)
        first = await call(desk, "tell_turn", session=SHOP)
        await desk.sessions.apply(stop(SHOP, "p1", HOW, again=True))
        await quiet(notices, SHOP)
        again = await call(desk, "tell_turn", session=SHOP)
        assert HOW in str(again["turn"])
        assert str(again["answer_id"]) in str(again["turn"])
        assert str(first["answer_id"]) not in str(again["turn"])
        detail = await call(desk, "expand", session=SHOP, part="the tests", answer_id=again["answer_id"])
        assert "No test result" in str(detail["error"])
