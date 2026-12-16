"""Push-to-talk: Right Shift held alone opens a turn, its release sends it, and any other key is typing."""

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import override

import pytest
from conftest import patiently
from fakeindicators import FIRST
from fakeparties import main_on_fakes

from hands.clock import SYSTEM, Clock
from hands.daemon import cli
from hands.sessions import audit
from hands.sessions.home import Home
from hands.virtualclock import VirtualClock
from hands.voice import eventtap, keys
from hands.voice.floorcontrol import Move
from hands.voice.pushtotalk import (
    CommandPressed,
    CommandReleased,
    Idle,
    KeyEvent,
    LongPressed,
    OtherInput,
    Pressed,
    PushToTalk,
    Released,
    TapInterrupted,
    TimedOut,
    step,
)


def moves(events: Sequence[KeyEvent]) -> list[Move]:
    push_to_talk: PushToTalk = Idle()
    made: list[Move] = []
    for event in events:
        push_to_talk, now = step(push_to_talk, event)
        made.extend(now)
    return made


@pytest.mark.parametrize(
    ("events", "made"),
    [
        # Held alone long enough to mean talk, then released: a whole turn, sent.
        ([Pressed(1.0), LongPressed(1.0), Released()], ["arm", "start", "stop"]),
        # A quick tap opens the microphone and closes it again: no turn.
        ([Pressed(1.0), Released(), LongPressed(1.0)], ["arm", "disarm"]),
        # A capital typed with Right Shift never starts a turn, however long the key is then held.
        ([Pressed(1.0), OtherInput(), LongPressed(1.0), Released()], ["arm", "disarm"]),
        # A key, a click or a scroll during a started turn leaves it open: its release sends it, or the limit does.
        ([Pressed(1.0), LongPressed(1.0), OtherInput(), OtherInput(), Released()], ["arm", "start", "stop"]),
        ([Pressed(1.0), LongPressed(1.0), OtherInput(), TimedOut(1.0), Released()], ["arm", "start", "timeout"]),
        # A LongPressed left over from an earlier press does not open the press after it; its own LongPressed does.
        ([Pressed(1.0), Released(), Pressed(1.1), LongPressed(1.0), Released()], ["arm", "disarm", "arm", "disarm"]),
        (
            [Pressed(1.0), Released(), Pressed(1.1), LongPressed(1.0), LongPressed(1.1), Released()],
            ["arm", "disarm", "arm", "start", "stop"],
        ),
        # Right Command pressed while Right Shift is held makes it Shift, as any modifier does; its release is nothing.
        ([CommandPressed(1.0), CommandReleased(1.1)], []),
        # Typing with Right Shift up is nothing to the turn.
        ([OtherInput(), OtherInput()], []),
        # A press that finds the key already down proves a release went by unseen: an open turn is sent, as that
        # release would have sent it, and the press restarts, from Typing too.
        (
            [Pressed(1.0), LongPressed(1.0), Pressed(2.0), LongPressed(2.0), Released()],
            ["arm", "start", "stop", "arm", "start", "stop"],
        ),
        (
            [Pressed(1.0), OtherInput(), Pressed(2.0), LongPressed(2.0), Released()],
            ["arm", "disarm", "arm", "start", "stop"],
        ),
        # A turn open past the limit is sent as it stands, and the release after it, whenever it comes, sends nothing more.
        ([Pressed(1.0), LongPressed(1.0), TimedOut(1.0), Released()], ["arm", "start", "timeout"]),
        # The limit counts only for the press it was scheduled for, and a turn already sent has nothing left to send.
        (
            [Pressed(1.0), Released(), Pressed(2.0), LongPressed(2.0), TimedOut(1.0), Released()],
            ["arm", "disarm", "arm", "start", "stop"],
        ),
        ([Pressed(1.0), LongPressed(1.0), Released(), TimedOut(1.0)], ["arm", "start", "stop"]),
        # After a turn typed through, push-to-talk works again from the next press.
        (
            [Pressed(1.0), LongPressed(1.0), OtherInput(), Released(), Pressed(2.0), LongPressed(2.0), Released()],
            ["arm", "start", "stop", "arm", "start", "stop"],
        ),
    ],
)
def test_push_to_talk_moves_the_turn(events: list[KeyEvent], made: list[Move]) -> None:
    assert moves(events) == made


@pytest.mark.parametrize("reason", eventtap.SWITCHED_OFF)
def test_monitoring_breaks_before_or_after_the_real_release(reason: int) -> None:
    clock, seen, actions = VirtualClock(), list[KeyEvent](), list[str]()
    clock.advance_to(2)
    assert eventtap.resume_after_interruption(reason, clock, seen.append, None)
    assert not eventtap.resume_after_interruption(reason, clock, seen.append, lambda: actions.append("setup lost"))
    assert actions == ["setup lost"]
    [lost] = seen
    assert lost == TapInterrupted()
    hold = [Pressed(1), LongPressed(1)]
    assert moves([Pressed(1), lost, LongPressed(1), Released()]) == ["arm", "disarm"]
    assert moves([*hold, Released(), lost]) == ["arm", "start", "stop"]
    assert moves([*hold, lost, TimedOut(1), Released(), Pressed(3), LongPressed(3), Released()]) == [
        "arm", "start", "drop", "arm", "start", "stop"
    ]


KEY_DOWN = eventtap.WATCHED_KINDS[0]
SHIFT = 0x20000  # kCGEventFlagMaskShift, set by either Shift
LEFT_SHIFT_ONLY = SHIFT | 0x2  # NX_DEVICELSHIFTKEYMASK
COMMAND = 0x100000  # kCGEventFlagMaskCommand, set by either Command


@pytest.mark.parametrize(
    ("kind", "keycode", "flags", "event"),
    [
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_SHIFT, SHIFT | eventtap.RIGHT_SHIFT_DOWN, Pressed(5.0)),
        # Right Shift let go while Left Shift is still held: the Shift flag stays, Right Shift's own bit goes.
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_SHIFT, LEFT_SHIFT_ONLY, Released(5.0)),
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_SHIFT, 0, Released(5.0)),
        (eventtap.FLAGS_CHANGED, 56, LEFT_SHIFT_ONLY, OtherInput()),  # Left Shift
        (KEY_DOWN, 0, eventtap.RIGHT_SHIFT_DOWN, OtherInput()),  # A, as Shift+A
        # Right Shift pressed inside a chord, Cmd already down (Cmd+Shift+4), is Shift, not talk.
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_SHIFT, SHIFT | eventtap.RIGHT_SHIFT_DOWN | 0x100000, OtherInput(shift_chord=True)),
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_SHIFT, SHIFT | eventtap.RIGHT_SHIFT_DOWN | 0x2, OtherInput(shift_chord=True)),
        # A shift-click and a shift-scroll are Shift too.
        *((kind, 0, SHIFT | eventtap.RIGHT_SHIFT_DOWN, OtherInput()) for kind in eventtap.WATCHED_KINDS[2:]),
        # Right Command alone, down and up: its own bit and the Command mask, then neither.
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_COMMAND, COMMAND | eventtap.RIGHT_COMMAND_DOWN, CommandPressed(5.0)),
        (eventtap.FLAGS_CHANGED, eventtap.RIGHT_COMMAND, 0, CommandReleased(5.0)),
        # Right Command in a chord, with Left Command or Shift already down, is a shortcut's, not a tap.
        (
            eventtap.FLAGS_CHANGED,
            eventtap.RIGHT_COMMAND,
            COMMAND | eventtap.RIGHT_COMMAND_DOWN | eventtap.LEFT_COMMAND_DOWN,
            OtherInput(),
        ),
        (
            eventtap.FLAGS_CHANGED,
            eventtap.RIGHT_COMMAND,
            COMMAND | eventtap.RIGHT_COMMAND_DOWN | LEFT_SHIFT_ONLY,
            OtherInput(),
        ),
        (
            eventtap.FLAGS_CHANGED,
            eventtap.RIGHT_COMMAND,
            COMMAND | eventtap.RIGHT_COMMAND_DOWN | SHIFT | eventtap.RIGHT_SHIFT_DOWN,
            OtherInput(),
        ),
        # A key typed with Right Command held, as Cmd+C, is typing.
        (KEY_DOWN, 8, COMMAND | eventtap.RIGHT_COMMAND_DOWN, OtherInput()),
    ],
)
def test_each_tapped_event_is_what_it_means_to_push_to_talk(
    kind: int, keycode: int, flags: int, event: KeyEvent
) -> None:
    assert eventtap.event_of(kind, keycode, flags, 5.0) == event


async def held(
    on_move: Callable[[Move], Awaitable[None]], tap: Callable[[Clock, Callable[[KeyEvent], None]], Callable[[], None]]
) -> None:
    """Push-to-talk stepped over what the event tap hands on, each press's LongPressed and TimedOut among it, as the desk steps it."""
    heard: asyncio.Queue[KeyEvent] = asyncio.Queue()
    push_to_talk: PushToTalk = Idle()
    async with keys.tapped(SYSTEM, heard.put_nowait, tap):
        while True:
            push_to_talk, moves = step(push_to_talk, await heard.get())
            for move in moves:
                await on_move(move)


async def test_push_to_talk_opens_a_turn_once_held_and_sends_it_on_release(monkeypatch: pytest.MonkeyPatch) -> None:
    taps: list[Callable[[KeyEvent], None]] = []
    stopped: list[None] = []

    def tap(_clock: Clock, heard: Callable[[KeyEvent], None]) -> Callable[[], None]:
        taps.append(heard)
        return lambda: stopped.append(None)

    monkeypatch.setattr("hands.voice.pushtotalk.LONG_PRESS_SECONDS", 0.05)
    made: list[Move] = []
    started = asyncio.Event()

    async def on_move(move: Move) -> None:
        made.append(move)
        if move == "start":
            started.set()

    driving = asyncio.create_task(held(on_move, tap))
    await patiently(lambda: bool(taps), lambda: len(taps))
    taps[0](Pressed(asyncio.get_running_loop().time()))  # dated as the tap dates it, on the loop's clock
    await asyncio.wait_for(started.wait(), 1.0)
    taps[0](Released())
    await patiently(lambda: len(made) >= 3, lambda: len(made))
    driving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await driving
    assert made == ["arm", "start", "stop"]
    assert stopped == [None]


async def test_a_turn_held_past_the_limit_is_sent_without_a_release(monkeypatch: pytest.MonkeyPatch) -> None:
    taps: list[Callable[[KeyEvent], None]] = []

    def tap(_clock: Clock, heard: Callable[[KeyEvent], None]) -> Callable[[], None]:
        taps.append(heard)
        return lambda: None

    monkeypatch.setattr("hands.voice.pushtotalk.LONG_PRESS_SECONDS", 0.05)
    monkeypatch.setattr("hands.voice.pushtotalk.MAX_SPEECH_SECONDS", 0.1)
    made: list[Move] = []

    async def on_move(move: Move) -> None:
        made.append(move)

    driving = asyncio.create_task(held(on_move, tap))
    await patiently(lambda: bool(taps), lambda: len(taps))
    taps[0](Pressed(asyncio.get_running_loop().time()))  # and never released: a key stuck down
    async with asyncio.timeout(1.0):
        await patiently(lambda: len(made) >= 3, lambda: len(made))
    driving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await driving
    assert made == ["arm", "start", "timeout"]


def test_a_run_without_the_input_monitoring_grant_is_refused_at_the_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[None] = []
    monkeypatch.setattr(eventtap, "granted", lambda: False)
    monkeypatch.setattr(eventtap, "ask", lambda: asked.append(None))
    assert main_on_fakes(["--home", str(tmp_path), "run"], clock=SYSTEM) == 1
    assert "has no Input Monitoring grant" in capsys.readouterr().err
    assert asked == [None]
    # Refused before its first heartbeat: the one there is left to whatever wrote it, a running hands or a crash, and
    # the reason is in the audit log.
    assert not (tmp_path / "status.json").exists()
    # The run took the home first, which its hands.hold says by naming no holder, and its start was refused after.
    [took, refused] = [json.loads(line) for line in audit.tail(Home(tmp_path).audit, 10)[0]]
    assert (took["event"], took["outcome"], took["facts"]["holder"]) == ("hands.hold", "ok", None)
    assert (refused["event"], refused["outcome"]) == ("hands.start", "failed")
    assert "has no Input Monitoring grant" in refused["error"]
    # A start that failed says how big hands was as it ended, as a ready one does.
    assert refused["facts"]["footprint_mb"] > 0


def asking(home: Path, then: str) -> str:
    """Python that asks the lock for `home`, as a run that is no restart's, then runs `then` on its answer, `answer`."""
    return f"from pathlib import Path\nfrom hands.clock import SYSTEM\nfrom hands.daemon import cli\nfrom hands.sessions.home import Home\nanswer = cli.hold(SYSTEM, Home(Path({str(home)!r})), lambda event: None, restarted=False)\n{then}\n"


def holds(home: Path, said: str) -> str:
    """Python that holds `home` as a running daemon does, then prints `said`; raises, and prints nothing, where it is held."""
    return asking(home, f"assert answer is None\nprint({said!r}, flush=True)")


def holding(home: Path, then: str) -> subprocess.Popen[str]:
    """A process that holds `home` as a running daemon does, then runs the Python `then`; returned once it holds it."""
    holder = subprocess.Popen(
        [sys.executable, "-c", holds(home, "held") + then], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert holder.stdout is not None
    assert holder.stdout.readline() == "held\n"
    return holder


# To a run of its own, hands running is no fault, so the lock's answer is info and is never filed. To a restart's run,
# the process that held the home, it lost the lock, and hands ends with it: an error, filed.
@pytest.mark.outside
@pytest.mark.parametrize(
    ("run", "level", "outcome"), [(["run"], "info", "ok"), (["run", "--restarted", str(FIRST)], "error", "failed")]
)
def test_a_second_run_on_a_home_a_daemon_holds_is_refused_and_leaves_its_heartbeat(
    run: list[str], level: str, outcome: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil
    import tempfile
    from datetime import UTC, datetime, timedelta

    from hands.sessions import heartbeat

    root = Path(tempfile.mkdtemp(prefix="hands-"))
    home = Home(root)
    holder = holding(root, "import sys; sys.stdin.read()")
    try:
        heartbeat.Heart(
            home.status, holder.pid, datetime.now(UTC), timedelta(seconds=2), kick_watchdog=lambda: None, clock=SYSTEM
        ).beat("running", None, 1, listening=True, degraded=())
        live = home.status.read_bytes()
        # The ticket's repro: the second run is in a terminal without the grant, and is told the daemon runs, not
        # asked for a grant it does not need.
        asked: list[None] = []
        monkeypatch.setattr(eventtap, "granted", lambda: False)
        monkeypatch.setattr(eventtap, "ask", lambda: asked.append(None))
        assert main_on_fakes(["--home", str(root), *run], clock=SYSTEM) == 1
        assert f"hands is already running on {root}, as pid {holder.pid}" in capsys.readouterr().err
        assert asked == []
        assert home.status.read_bytes() == live
        # The lock's answer, and no start.
        [answered] = [json.loads(line) for line in audit.tail(home.audit, 10)[0]]
        assert (answered["event"], answered["level"], answered["outcome"]) == ("hands.hold", level, outcome)
        assert answered["facts"] == {
            "pid": os.getpid(),
            "restarted": "--restarted" in run,
            "holder": {"type": "Running", "pid": holder.pid},
        }
        assert answered["counts"] == {"retries": 0}
    finally:
        holder.kill()
        holder.wait()
        shutil.rmtree(root)


@pytest.mark.outside
def test_a_holder_that_lets_go_between_the_two_asks_is_asked_again_and_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hands.sessions import wide

    holder = holding(tmp_path, "import sys; sys.stdin.read()")
    try:
        # The lock refuses, and the first ask of who holds it finds no one: the holder let go between the two.
        named = cli.holder
        answers: list[int | None] = [None]

        def let_go_once(descriptor: int) -> int | None:
            return answers.pop() if answers else named(descriptor)

        monkeypatch.setattr(cli, "holder", let_go_once)
        events: list[wide.WideEvent] = []
        assert cli.hold(SYSTEM, Home(tmp_path), events.append, restarted=False) == cli.Running(holder.pid)
        [asked] = events
        assert (asked.event, asked.outcome, asked.counts) == ("hands.hold", "ok", {"retries": 1})
    finally:
        holder.kill()
        holder.wait()


@pytest.mark.outside
def test_a_restart_execd_in_the_running_daemons_process_keeps_its_home(tmp_path: Path) -> None:
    # Held, the process execs into hands again, as a restart's run does, and holds the home there too, through the one
    # descriptor it already had on the lock.
    lock = Home(tmp_path).lock
    counted = f"import os\ntarget = os.stat({str(lock)!r})\nopen_on = 0\nfor name in os.listdir('/dev/fd'):\n    try:\n        found = os.fstat(int(name))\n    except OSError:\n        continue\n    open_on += (found.st_dev, found.st_ino) == (target.st_dev, target.st_ino)\nprint(open_on, flush=True)\n"
    restarted = holds(tmp_path, "again") + counted + "import sys; sys.stdin.read()"
    holder = holding(
        tmp_path, f"import sys\nfrom hands.daemon.starting import execv\nexecv([sys.executable, '-c', {restarted!r}])"
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline() == "again\n"
        assert holder.stdout.readline() == "1\n"
        # And still holds it against every other process.
        other = subprocess.run(
            [sys.executable, "-c", asking(tmp_path, "print(answer)")], capture_output=True, text=True, check=True
        )
        assert other.stdout == f"Running(pid={holder.pid})\n"
    finally:
        holder.kill()
        holder.wait()


def test_a_unit_of_work_that_failed_is_said_on_the_terminal_and_is_one_line_in_the_log() -> None:
    import io
    from datetime import UTC, datetime

    from loguru import logger

    from hands.sessions import wide

    recorded: list[audit.Entry] = []
    record = cli.told_on_terminal(recorded.append)
    terminal = io.StringIO()
    shown = cli.to_terminal(terminal)
    failures = audit.logged_to(record, cli.on_terminal)
    try:
        with wide.unit("naming.pass", record, wide.begun(SYSTEM)):
            wide.fail("the naming model timed out\x1b[2J")
        with wide.unit("summary.pass", record, wide.begun(SYSTEM)):
            pass
        with wide.unit("brain.turn", record, wide.begun(SYSTEM)):
            wide.child("tool.call", wide.within(SYSTEM, wide.here()), datetime.now(UTC), 1.0, "failed")
        # Raised through two units, it is said by what catches it, never by each unit it passed.
        with (
            pytest.raises(OSError, match="the session is gone"),
            wide.unit("hook", record, wide.begun(SYSTEM)),
            wide.unit("applied", record, wide.begun(SYSTEM)),
        ):
            raise OSError("the session is gone")
    finally:
        for sink in (*shown, failures):
            logger.remove(sink)
    # The failed ones are said by name and error, controls made visible. The one that ended ok is not said, and
    # neither are the ones that raised.
    said = terminal.getvalue().splitlines()
    assert [line.split(" - ", 1)[1] for line in said] == [
        "naming.pass failed: the naming model timed out\\u001b[2J",
        "tool.call failed",
    ]
    assert all("| ERROR    |" in line for line in said)
    # Every event is written, and no Logged line beside the ones it says.
    assert [(entry.event, entry.outcome) for entry in recorded if isinstance(entry, wide.WideEvent)] == [
        ("naming.pass", "failed"),
        ("summary.pass", "ok"),
        ("tool.call", "failed"),
        ("brain.turn", "ok"),
        ("applied", "failed"),
        ("hook", "failed"),
    ]
    assert len(recorded) == 6


def test_a_pass_over_a_tracked_backlog_is_told_on_the_terminal_from_its_event_and_no_other_pass_is() -> None:
    import io

    from loguru import logger

    from hands.sessions import wide

    def backlog_pass(record: audit.Record, tracked: bool, failing: bool = False) -> None:
        with wide.unit(
            "summary.backlog",
            record,
            wide.begun(SYSTEM),
            ("rounds", "items", "items_said", "items_known", "items_missing"),
        ):
            wide.annotate(project="/code/p", tracked=tracked)
            if tracked:
                wide.annotate(overview="said")
                wide.count(rounds=1, items=3, items_said=2, items_known=1)
            if failing:
                wide.fail("the summariser failed on 1 things: boom")

    record = cli.told_on_terminal(lambda _entry: None)
    terminal = io.StringIO()
    shown = cli.to_terminal(terminal)

    def cut_short(error: BaseException) -> None:
        with wide.unit("summary.backlog", record, wide.begun(SYSTEM), ("rounds",)):
            wide.annotate(project="/code/p", tracked=True)
            raise error

    try:
        backlog_pass(record, tracked=True)
        backlog_pass(record, tracked=False)
        backlog_pass(record, tracked=True, failing=True)
        # One that raised before it finished counting is no line, and its error is the one that reaches its caller.
        with pytest.raises(OSError, match="database or disk is full"):
            cut_short(OSError("database or disk is full"))
        # One cut short as the daemon stops did not finish what its counts would tell.
        with pytest.raises(asyncio.CancelledError):
            cut_short(asyncio.CancelledError())
    finally:
        for sink in shown:
            logger.remove(sink)
    said = [line.split(" - ", 1)[1] for line in terminal.getvalue().splitlines()]
    assert said == [
        "summarised 2 work items and the backlog's overview for /code/p, 1 already were",
        "summary.backlog failed: the summariser failed on 1 things: boom",
        "summarised 2 work items and the backlog's overview for /code/p, 1 already were",
    ]


def test_an_exception_reaches_the_terminal_with_its_controls_as_escapes_and_its_diagnosis_kept() -> None:
    import io

    from loguru import logger

    class Terminal(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.writes: list[str] = []

        @override
        def write(self, text: str) -> int:
            self.writes.append(text)
            return super().write(text)

    terminal = Terminal()
    shown = cli.to_terminal(terminal)
    try:
        try:
            said = "gone\x1b[2K\x07\x08"
            raise ValueError(said)
        except ValueError:
            logger.exception("the turn could not be read")
        logger.warning("next")
        logger.opt(raw=True).warning("raw\n")
    finally:
        for sink in shown:
            logger.remove(sink)
    written = terminal.getvalue()
    assert not {"\x1b", "\x07", "\x08"} & set(written)
    assert "ValueError: gone\\u001b[2K\\u0007\\u0008" in written
    # The backtrace marks the frame that caught it, and the diagnosis names a variable's value under the line using it.
    assert "> File " in written
    assert "'gone\\x1b[2K\\x07\\x08'" in written
    # Each record is one write, by one sink: the trace whole, then the line after it, then the raw one once.
    [trace, line, raw] = terminal.writes
    assert " - the turn could not be read\n" in trace
    assert "ValueError" in trace
    assert line.endswith(" - next\n")
    assert raw == "raw\n"


def test_the_terminal_shows_hands_from_info_and_everything_else_from_warning() -> None:
    from loguru import logger

    from hands.daemon.cli import on_terminal

    shown: list[str] = []
    sink = logger.add(lambda message: shown.append(message.record["message"]), filter=on_terminal)
    try:
        for module in ("hands.sessions.tail", "pipecat.pipeline.worker"):
            patched = logger.patch(lambda record, module=module: record.update(name=module))
            for level in ("DEBUG", "INFO", "WARNING"):
                patched.log(level, f"{module} {level}")
    finally:
        logger.remove(sink)
    assert shown == [
        "hands.sessions.tail INFO",
        "hands.sessions.tail WARNING",
        "pipecat.pipeline.worker WARNING",
    ]


def test_other_keyboard_side_owns_only_its_own_gestures_and_ignores_chords() -> None:
    from hands.voice.talkkey import Side

    def left(code: int, flags: int) -> KeyEvent:
        return eventtap.event_of(eventtap.FLAGS_CHANGED, code, flags, 5.0, Side.LEFT)

    assert left(56, SHIFT | 0x2) == Pressed(5.0)
    assert left(56, 0) == Released(5.0)
    assert left(55, COMMAND | 0x8) == CommandPressed(5.0)
    assert left(55, 0) == CommandReleased(5.0)
    assert left(56, SHIFT | 0x6) == OtherInput(shift_chord=True)
    assert left(55, COMMAND | 0x18) == OtherInput()
    assert left(60, SHIFT | 0x4) == OtherInput()
    assert left(54, COMMAND | 0x10) == OtherInput()
    assert eventtap.event_of(eventtap.FLAGS_CHANGED, 56, SHIFT | 0x2, 5.0) == OtherInput()
