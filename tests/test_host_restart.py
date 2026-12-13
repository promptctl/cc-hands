"""The host command's first report after restart and renewed enrollment, on controlled peers."""

import asyncio
import sys
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Never

import aiohttp
import pytest
from fakeparties import main_on_fakes
from fakeprocesses import Running, processes
from hosthub import Hub
from spooled import spool

from hands.clock import Clock
from hands.core.session import SessionId
from hands.daemon import cli, hostrun
from hands.daemon.starting import Ending
from hands.sessions import hearing, heartbeat, upkeep
from hands.sessions.channel import HostEnd
from hands.sessions.delivery import NoAnswer, NotAdmitted, Unreached
from hands.sessions.enrollment import Joined, hub_address, hub_identity, unenroll, write_joined
from hands.sessions.home import Home
from hands.sessions.hostlistener import HostReport
from hands.sessions.hostreport import HostName, HostSnapshot
from hands.virtualclock import VirtualClock


class Restarted(Exception):
    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)
        self.argv = argv


class QuietDirectory:
    def __init__(self, directory: Path) -> None:
        assert directory.is_dir()

    async def changed(self) -> None:
        await asyncio.Future[None]()

    def close(self) -> None:
        pass


def test_restarted_host_folds_offline_sessions_before_its_first_accepted_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = VirtualClock()
    hub, home = Hub(tmp_path / "hub", clock), Home(tmp_path / "host")
    name = HostName("studio")
    joined = Joined(hub_address("hub.local"), name, hub.enroll(name), hub_identity(clock, hub.home).certificate)
    write_joined(home, joined)
    old, new = SessionId("old"), SessionId("new")
    table = processes(Running(4310))
    ending: Ending = "restart"
    stop: asyncio.Future[Ending] | None = None

    def session_start(session: SessionId, pid: int) -> None:
        assert (
            spool(
                home,
                {
                    "hook_event_name": "SessionStart",
                    "source": "startup",
                    "session_id": session,
                    "cwd": str(tmp_path),
                    "transcript_path": str(tmp_path / f"{session}.jsonl"),
                },
                pid=pid,
            )
            is None
        )

    def host_stop() -> asyncio.Future[Ending]:
        nonlocal stop
        stop = asyncio.get_running_loop().create_future()
        return stop

    def exec_again(argv: list[str]) -> Never:
        raise Restarted(argv)

    reported = hub.heard.reported

    def heard(report: HostReport) -> None:
        reported(report)
        assert stop is not None
        if not stop.done():
            stop.set_result(ending)

    async def connect(
        _clock: Clock, _client: aiohttp.ClientSession, credentials: Joined, connection: str
    ) -> HostEnd | NotAdmitted | NoAnswer:
        result = await hub.connect(credentials.host, credentials.token)(connection)
        if isinstance(result, NotAdmitted):
            assert stop is not None
            stop.set_result(ending)
        return result

    def restart(argv: list[str]) -> list[str]:
        with pytest.raises(Restarted) as caught:
            _ = main_on_fakes(argv, clock, processes=table)
        executable, safe_path, module_flag, module, *args = caught.value.argv
        assert executable == sys.executable
        assert (safe_path, module_flag, module) == ("-P", "-m", "hands.daemon")
        assert args == ["--home", str(home.root), "host", "--restarted"]
        return args

    def held(_clock: Clock, _home: Home, _record: object, *, restarted: bool) -> None:
        assert restarted == bool(hub.heard.reports)

    async def periodic_sweep(*_args: object) -> None:
        # The scheduler need not run a periodic sweep before the first report.
        await asyncio.Future[None]()

    schedule: Callable[..., Awaitable[None]] = periodic_sweep
    monkeypatch.setattr(upkeep, "keep_sweeping", schedule)
    monkeypatch.setattr(cli, "hold", held)
    monkeypatch.setattr(cli, "execv", exec_again)
    monkeypatch.setattr(hostrun, "host_stop", host_stop)
    transport: Callable[[Clock, aiohttp.ClientSession, Joined, str], Awaitable[HostEnd | NotAdmitted | NoAnswer]] = (
        connect
    )
    monkeypatch.setattr(hostrun, "connect", transport)
    monkeypatch.setattr(hearing, "DirectoryChanges", QuietDirectory)
    monkeypatch.setattr(hub.heard, "reported", heard)

    session_start(old, 4310)
    args = restart(["--home", str(home.root), "host"])
    assert list(hub.heard.standing(name)) == [old]
    assert unenroll(hub.home, name)
    renewed = replace(joined, token=hub.enroll(name))
    args = restart(args)
    status = heartbeat.read(home.status)
    assert status is not None
    assert isinstance(status.writer, heartbeat.HostAgent)
    assert isinstance(status.writer.delivery, Unreached)
    assert len(hub.heard.reports) == 1

    table.gone(4310)
    table.add(Running(5420))
    session_start(new, 5420)
    assert not home.membership(new).exists()
    write_joined(home, renewed)
    ending = "quit"
    assert main_on_fakes(args, clock, processes=table) == 0
    first, recovered = hub.heard.reports
    assert recovered.order.epoch > first.order.epoch
    assert recovered.order.n == 0
    assert isinstance(recovered.message, HostSnapshot)
    assert [session.id for session in recovered.message.sessions] == [new]
    assert list(hub.heard.standing(name)) == [new]
