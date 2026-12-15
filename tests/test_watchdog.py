"""The run's watchdog: armed as the run begins and disarmed as it ends, re-armed by every beat, and the run after a hang
says where the hung run's threads were; and the fake timer refuses a dump the real one refuses.
tests/test_watchdog_faulthandler.py proves the real timer ends a hung process."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from fakeparties import main_on_fakes
from fakewatchdogtimer import Armed, FakeWatchdogTimer
from fixtures.fakemachine import UNMANAGED

from hands.daemon import cli
from hands.daemon.watchdog import HUNG, WatchdogTimer
from hands.sessions import audit, heartbeat
from hands.sessions.home import Home
from hands.virtualclock import VirtualClock
from hands.voice import eventtap

# What the run before left where its watchdog ended it, as faulthandler writes a dump.
TRACEBACKS = (
    "Timeout (0:01:00)!\n"
    "Thread 0x000000016f6c3000 (most recent call first):\n"
    '  File "/hands/voice/vocabulary.py", line 41 in stuck_in_a_regex\n'
)


def errors(home: Home) -> list[str]:
    return [
        line["message"]
        for line in map(json.loads, audit.tail(home.audit, 100)[0])
        if (line["type"], line["level"]) == ("Logged", "error")
    ]


@pytest.mark.parametrize(
    ("restarted", "arms"),
    [
        # Refused before it holds a heartbeat, so before any beat: armed all the same, so a run stuck at its door ends too.
        pytest.param((), 1, id="fresh"),
        # A restart's run holds the heartbeat from the outset, so its refusal beats and re-arms the watchdog, and the run's
        # end disarms it after that beat.
        pytest.param(("--restarted", "1"), 2, id="restarted"),
    ],
)
def test_a_run_refused_at_its_door_says_the_hang_before_it_and_leaves_its_watchdog_disarmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restarted: tuple[str, ...],
    arms: int,
) -> None:
    home = Home(tmp_path)
    _ = home.hang.write_text(TRACEBACKS)
    monkeypatch.setattr(eventtap, "granted", lambda: False)
    monkeypatch.setattr(eventtap, "ask", lambda: None)
    timer = FakeWatchdogTimer()

    assert main_on_fakes(["--home", str(home.root), "run", *restarted], VirtualClock(), watchdog_timer=timer) == 1

    # Each arm dumps into the file the run after reads.
    assert timer.history == [*[Armed(HUNG, home.hang)] * arms, "disarmed"]
    assert [TRACEBACKS in error for error in errors(home)] == [True]
    assert home.hang.read_text() == ""


def test_every_beat_kicks_the_watchdog(tmp_path: Path) -> None:
    clock = VirtualClock()
    kicks: list[None] = []
    heart = heartbeat.Heart(
        tmp_path / "status.json",
        4242,
        clock.wall(),
        timedelta(seconds=2),
        lambda: kicks.append(None),
        clock=clock,
    )
    heart.beat("starting", None, 0, listening=False, degraded=())
    heart.beat(heartbeat.Refusal("no key"), None, 0, listening=False, degraded=())
    assert len(kicks) == 2


@pytest.mark.parametrize(
    "timer",
    [
        pytest.param(FakeWatchdogTimer(), id="fake"),
        # Refused before it moves the process's countdown, so the pytest process can hold the real one to it.
        pytest.param(cli.parties_on(UNMANAGED).watchdog_timer, id="bound"),
    ],
)
def test_a_watchdog_timer_refuses_a_dump_already_closed(tmp_path: Path, timer: WatchdogTimer) -> None:
    with (tmp_path / "hang.txt").open("w", encoding="utf-8") as dump:
        pass
    # A day, so a real timer that took the arm would end no process this suite runs in.
    with pytest.raises(ValueError, match="closed file"):
        timer.arm(timedelta(days=1), dump)
