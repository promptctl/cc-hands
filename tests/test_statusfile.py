"""Claude Code's status of a session, read from the bytes of files it wrote, and heard each time it is set.

The fixtures are status files copied as a live session wrote them, with only the remote-control session id blanked.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import leveled, logged

from hands.core.events import Event, Joined, Located, Prompted, Stopped
from hands.core.reducer import reduce
from hands.core.session import Gone, Membership, PromptId, Registry, RequestId, Session, SessionId, Unreported
from hands.core.status import Busy, Idle, Report, Shell, Stamp, Status, Unknown, UnknownReason, Waiting
from hands.sessions.payload import Rejected
from hands.sessions.statusfile import UNREAD_SECONDS, Statuses, parse_report, status_file

FIXTURES = Path(__file__).parent / "fixtures" / "status"


def written(name: str) -> bytes:
    return (FIXTURES / f"{name}.json").read_bytes()


def edited(name: str, **fields: object) -> bytes:
    return json.dumps({**json.loads(written(name)), **fields}).encode()


def member_of(raw: bytes, config: Path = Path("/config")) -> Membership:
    record = json.loads(raw)
    session = SessionId(record["sessionId"])
    return Membership(
        session,
        pid=record["pid"],
        cwd=Path(record["cwd"]),
        transcript=config / "projects" / "-work" / f"{session}.jsonl",
    )


def report_of(member: Membership, raw: bytes) -> Report:
    match parse_report(member, raw):
        case Report() as report:
            return report
        case None:
            raise AssertionError("the file sets no status")


@pytest.mark.parametrize(
    ("name", "status"),
    [
        ("idle", Idle()),
        ("busy", Busy()),
        ("waiting-permission", Waiting("permission prompt")),
        ("waiting-input", Waiting("input needed")),
    ],
)
def test_each_status_a_session_wrote_is_read_as_itself_with_its_stamp(name: str, status: Status) -> None:
    raw = written(name)
    assert report_of(member_of(raw), raw) == Report(status, Stamp(json.loads(raw)["statusUpdatedAt"]))


def test_the_shell_status_seen_on_2_1_280_is_read_as_shell() -> None:
    raw = edited("idle", status="shell")
    assert report_of(member_of(raw), raw).status == Shell()


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"status": "dreaming"}, Unknown("dreaming")),
        ({"status": "waiting", "waitingFor": "a coffee"}, Waiting(UnknownReason("a coffee"))),
    ],
)
def test_a_status_or_reason_this_version_does_not_know_is_unknown_never_idle(
    fields: dict[str, object], status: Status
) -> None:
    raw = edited("idle", **fields)
    assert report_of(member_of(raw), raw).status == status


@pytest.mark.parametrize(
    "fields",
    [
        {"pid": 4242},  # another process's file
        {"sessionId": "another-session"},  # the process has moved on to another session
        {"status": 7},
        {"statusUpdatedAt": "soon"},
        {"status": "waiting", "waitingFor": None},
    ],
)
def test_a_file_that_is_not_this_sessions_status_is_refused(fields: dict[str, object]) -> None:
    raw = written("idle")
    with pytest.raises(Rejected):
        parse_report(member_of(raw), edited("idle", **fields))


def unset(name: str, **fields: object) -> bytes:
    """The file as Claude Code first writes it, as its session starts: no status set in it yet."""
    record = json.loads(written(name))
    return json.dumps(
        {**{key: value for key, value in record.items() if key not in ("status", "statusUpdatedAt")}, **fields}
    ).encode()


@pytest.mark.parametrize("fields", [{}, {"status": None}], ids=["absent", "null"])
def test_a_file_that_sets_no_status_yet_is_no_status_not_a_refusal(fields: dict[str, object]) -> None:
    raw = unset("idle", **fields)
    assert parse_report(member_of(raw), raw) is None


def test_the_file_is_found_in_the_config_directory_the_session_keeps_its_transcript_in(tmp_path: Path) -> None:
    raw = written("busy")
    member = member_of(raw, tmp_path / "claude-other")
    assert status_file(member) == tmp_path / "claude-other" / "sessions" / f"{member.pid}.json"


class Clock:
    """The registry's clock, moved on by hand."""

    def __init__(self) -> None:
        self.now = 5.0

    def __call__(self) -> float:
        return self.now


class Live:
    """A live session whose status file lives under tmp_path, rewritten as Claude Code rewrites it, and whose registry
    entry is moved by each report it is handed, by the reducer."""

    def __init__(self, tmp_path: Path) -> None:
        self.session = Session(member_of(written("idle"), tmp_path), Unreported(), mode=None)
        status_file(self.member).parent.mkdir(parents=True, exist_ok=True)

    @property
    def member(self) -> Membership:
        return self.session.membership

    def sets(self, name: str, stamp: int, **fields: object) -> Report:
        raw = edited(name, statusUpdatedAt=stamp, **fields)
        status_file(self.member).write_bytes(raw)
        return report_of(self.member, raw)

    def writes(self, raw: bytes) -> None:
        status_file(self.member).write_bytes(raw)

    def hears(self, event: Event) -> None:
        """The session as the reducer leaves it after the event."""
        match reduce(Registry({self.member.id: self.session}, {}), event)[0].sessions[self.member.id]:
            case Session() as session:
                self.session = session
            case Gone():
                raise AssertionError(f"{event!r} ended the session")

    def prompted(self, prompt: PromptId, at: float) -> None:
        self.hears(Prompted(self.member.id, at, mode=None, prompt=prompt, text="go on"))

    def stopped(self, prompt: PromptId) -> None:
        self.hears(
            Stopped(
                self.member.id, "Done.", mode=None, prompt=prompt, again=False, heard=Stamp(0), request=RequestId("r")
            )
        )

    def heard(self, statuses: Statuses) -> list[Report]:
        heard = list(statuses.read([self.member.id], lambda _: self.session))
        assert {reported.session for reported in heard} <= {self.member.id}
        for reported in heard:
            self.hears(reported)
        return [reported.report for reported in heard]


def test_each_time_the_stamp_moves_the_status_is_heard_once(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    busy = live.sets("busy", 1000)
    assert live.heard(statuses) == [busy]
    assert live.heard(statuses) == []
    idle = live.sets("idle", 2000)
    assert live.heard(statuses) == [idle]


def test_a_status_set_again_to_what_it_was_is_heard_because_its_stamp_moved(tmp_path: Path) -> None:
    # An idle, busy, idle between two reads leaves the file idle as it was, with a later stamp.
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    idle = live.sets("idle", 1000)
    assert live.heard(statuses) == [idle]
    again = live.sets("idle", 3000)
    assert live.heard(statuses) == [again]


def test_a_report_the_registry_does_not_hold_is_heard_again(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    idle = live.sets("idle", 1000)
    assert live.heard(statuses) == [idle]
    live.session = replace(live.session, state=Unreported())
    assert live.heard(statuses) == [idle]


def test_a_session_with_no_status_file_is_heard_once_it_has_one(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    assert live.heard(statuses) == []
    assert live.heard(statuses) == []
    idle = live.sets("idle", 1000)
    assert live.heard(statuses) == [idle]


def test_a_transcript_outside_any_config_directory_is_refused_not_raised(tmp_path: Path) -> None:
    session = Session(replace(member_of(written("idle")), transcript=Path("/s.jsonl")), Unreported(), mode=None)
    assert list(Statuses(clock=lambda: 5.0).read([session.membership.id], lambda _: session)) == []


def test_an_unreadable_status_file_is_refused_not_raised(tmp_path: Path) -> None:
    live = Live(tmp_path)
    status_file(live.member).mkdir()
    assert live.heard(Statuses(clock=lambda: 5.0)) == []


TURN, NEXT = PromptId("p1"), PromptId("p2")


def test_a_status_unread_for_unread_seconds_is_said_once_with_how_long_not_every_read(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    live.prompted(TURN, at=clock.now)
    with logged() as lines:
        _ = live.heard(statuses)
    assert lines == []
    clock.now += UNREAD_SECONDS
    with logged() as lines:
        for _ in range(3):
            _ = live.heard(statuses)
    [(level, line)] = leveled(lines)
    assert level == "error"
    assert "in 2.0s" in line
    assert "keeps no status" in line
    assert "transcript is read only when a Stop tells a turn" in line


def test_a_status_file_removed_as_its_session_exits_is_not_said(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    idle = live.sets("idle", 1000)
    assert live.heard(statuses) == [idle]
    status_file(live.member).unlink()
    with logged() as lines:
        heard = live.heard(statuses)
        clock.now += UNREAD_SECONDS
        heard += live.heard(statuses)
    assert lines == []
    assert heard == []
    busy = live.sets("busy", 2000)
    assert live.heard(statuses) == [busy]


def test_a_read_that_fails_once_is_neither_heard_again_nor_said(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    busy = live.sets("busy", 1000)
    assert live.heard(statuses) == [busy]
    live.writes(written("busy")[:40])  # caught half rewritten
    with logged() as lines:
        heard = live.heard(statuses)
        _ = live.sets("busy", 1000)
        heard += live.heard(statuses)
    assert lines == []
    assert heard == []


def test_a_status_unread_for_unread_seconds_is_said_whatever_the_reason_on_each_read(tmp_path: Path) -> None:
    """Once a status has been read, it is owed from the first read that goes without it."""
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    busy = live.sets("busy", 1000)
    assert live.heard(statuses) == [busy]
    live.writes(written("busy")[:40])
    _ = live.heard(statuses)
    clock.now += UNREAD_SECONDS
    live.writes(edited("idle", statusUpdatedAt=1000, sessionId="another-session"))
    with logged() as lines:
        _ = live.heard(statuses)
    [(level, line)] = leveled(lines)
    assert level == "error"
    assert "for session another-session now" in line


def test_a_status_read_in_between_starts_the_wait_again(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    live.prompted(TURN, at=clock.now)
    live.writes(written("busy")[:40])
    _ = live.heard(statuses)
    clock.now += UNREAD_SECONDS / 2
    _ = live.sets("busy", 1000)
    _ = live.heard(statuses)
    live.writes(written("busy")[:40])
    _ = live.heard(statuses)
    clock.now += UNREAD_SECONDS / 2
    with logged() as lines:
        _ = live.heard(statuses)
    assert lines == []


# Each way a file can go without a status as a session comes up: no file, one caught half written, one that sets none.
COMING_UP = [
    pytest.param(None, id="no file"),
    pytest.param(written("busy")[:40], id="caught half written"),
    pytest.param(unset("idle"), id="sets no status"),
]


@pytest.mark.parametrize("first", COMING_UP)
def test_a_session_coming_up_is_not_said_however_long_its_status_goes_unread_and_is_heard_once_set(
    tmp_path: Path, first: bytes | None
) -> None:
    """Before the first prompt of its process is heard, a session is one Claude Code may still be bringing up, which owes
    no status yet (status_owed)."""
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    if first is not None:
        live.writes(first)
    heard: list[Report] = []
    with logged() as lines:
        for _ in range(3):
            heard += live.heard(statuses)
            clock.now += UNREAD_SECONDS
    assert lines == []
    assert heard == []
    idle = live.sets("idle", 1000)
    assert live.heard(statuses) == [idle]


@pytest.mark.parametrize("first", COMING_UP)
def test_a_status_unread_is_said_timed_from_the_first_prompt_as_heard_whatever_was_read_before_it(
    tmp_path: Path, first: bytes | None
) -> None:
    """Timed from when the prompt was heard: not from a read before it, nor from the read that first found the session
    prompted. It runs on past the turn's Stop, so a turn whose end went unheard is said however the reads fall."""
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    if first is not None:
        live.writes(first)
    _ = live.heard(statuses)
    clock.now += 40.0
    live.writes(unset("idle"))
    live.prompted(TURN, at=clock.now)
    clock.now += UNREAD_SECONDS / 2
    with logged() as lines:
        _ = live.heard(statuses)
        live.stopped(TURN)
        clock.now += UNREAD_SECONDS / 2
        _ = live.heard(statuses)
    [(level, line)] = leveled(lines)
    assert level == "error"
    assert "in 2.0s" in line
    assert "sets no status" in line


def test_a_process_whose_file_never_sets_a_status_is_said_once_not_once_a_turn(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    live.writes(unset("idle"))
    with logged() as lines:
        for turn in (TURN, NEXT):
            live.prompted(turn, at=clock.now)
            clock.now += UNREAD_SECONDS
            _ = live.heard(statuses)
            live.stopped(turn)
            _ = live.heard(statuses)
    assert [level for level, _ in leveled(lines)] == ["error"]


def test_a_session_that_moves_into_a_worktree_is_said_once_as_the_one_process_it_is(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    live.writes(unset("idle"))
    live.prompted(TURN, at=clock.now)
    with logged() as lines:
        for transcript in ("-work-tree", "-work", "-work-tree"):
            clock.now += UNREAD_SECONDS
            _ = live.heard(statuses)
            # Claude Code moves the transcript, under the same config directory, as it enters or leaves a worktree.
            live.hears(
                Located(replace(live.member, transcript=live.member.transcript.parents[1] / transcript / "t.jsonl"))
            )
            _ = live.heard(statuses)
    assert [level for level, _ in leveled(lines)] == ["error"]


def test_a_session_resumed_in_another_process_waits_for_its_status_afresh(tmp_path: Path) -> None:
    live, clock = Live(tmp_path), Clock()
    statuses = Statuses(clock)
    live.writes(unset("idle"))
    live.prompted(TURN, at=clock.now)
    clock.now += UNREAD_SECONDS
    _ = live.heard(statuses)
    live.hears(Joined(replace(live.member, pid=live.member.pid + 1), "resume"))
    live.writes(unset("idle", pid=live.member.pid))
    with logged() as lines:
        _ = live.heard(statuses)
        live.prompted(NEXT, at=clock.now)
        clock.now += UNREAD_SECONDS
        _ = live.heard(statuses)
    assert [level for level, _ in leveled(lines)] == ["error"]


def test_a_status_this_version_does_not_know_is_passed_on_and_said(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    _ = live.sets("idle", 1000, status="dreaming")
    with logged() as lines:
        heard = live.heard(statuses)
    [(level, line)] = leveled(lines)
    assert [report.status for report in heard] == [Unknown("dreaming")]
    assert level == "warning"
    assert "'dreaming'" in line


def test_a_file_that_is_refused_is_heard_again_once_it_is_the_sessions(tmp_path: Path) -> None:
    live, statuses = Live(tmp_path), Statuses(clock=lambda: 5.0)
    live.writes(edited("idle", statusUpdatedAt=1000, sessionId="another-session"))
    assert live.heard(statuses) == []
    busy = live.sets("busy", 2000)
    assert live.heard(statuses) == [busy]


def test_each_session_is_read_only_once_the_report_before_it_is_applied(tmp_path: Path) -> None:
    """A hook applied while one session's report is (its turn's Compare awaits git) must not meet another's read before it."""
    one, two = Live(tmp_path / "one"), Live(tmp_path / "two")
    two.session = replace(two.session, membership=replace(two.member, id=SessionId("two"), pid=two.member.pid + 1))
    status_file(two.member).parent.mkdir(parents=True, exist_ok=True)
    _ = one.sets("idle", 1000)
    two.writes(edited("idle", statusUpdatedAt=1000, pid=two.member.pid, sessionId="two"))
    held = {one.member.id: one.session, two.member.id: two.session}
    reading = Statuses(clock=lambda: 5.0).read(list(held), held.get)
    assert next(reading).session == one.member.id
    # Session two's prompt is applied in the meantime: Claude Code set busy before its hook ran.
    busy = parse_report(two.member, edited("busy", statusUpdatedAt=2000, pid=two.member.pid, sessionId="two"))
    two.writes(edited("busy", statusUpdatedAt=2000, pid=two.member.pid, sessionId="two"))
    assert [reported.report for reported in reading] == [busy]


def test_a_status_is_stamped_with_when_it_was_read(tmp_path: Path) -> None:
    live = Live(tmp_path)
    _ = live.sets("idle", 1000)
    assert [
        reported.at for reported in Statuses(clock=lambda: 42.0).read([live.member.id], lambda _: live.session)
    ] == [42.0]


def test_a_session_that_ended_while_the_one_before_was_applied_is_not_read(tmp_path: Path) -> None:
    live = Live(tmp_path)
    _ = live.sets("idle", 1000)
    assert list(Statuses(clock=lambda: 5.0).read([live.member.id], lambda _: None)) == []
