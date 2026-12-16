"""A desk voice tool and the phone Sessions view read the same host observations."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import override

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from fixtures.sessionregistry import new_sessions
from served import every_act

from hands.core.session import RequestId, SessionId
from hands.core.standing import AtRest
from hands.sessions.home import Home
from hands.sessions.hostlistener import HostOrder, HostReport
from hands.sessions.hostregistry import HostRegistry, HostView
from hands.sessions.hostreport import HeldDialog, HostName, HostSession, HostSnapshot, StatusDialog, dropped
from hands.sessions.overview import overview
from hands.virtualclock import VirtualClock
from hands.voice.briefing import as_sent
from hands.voice.longpoll import WAIT_SECONDS, version_of
from hands.voice.phonepage import sessions_route

DESK, STUDIO = HostName("desk"), HostName("studio")
ID = SessionId("same")
IDLE = HostSession(ID, Path("/code/site"), None, AtRest())
WAITING = replace(IDLE, standing=HeldDialog("permission", RequestId("ask")))


class OpenTransport(asyncio.Transport):
    def __init__(self) -> None:
        super().__init__()
        self.checked: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    @override
    def is_closing(self) -> bool:
        if not self.checked.done():
            self.checked.set_result(None)
        return False

    @override
    def get_extra_info(self, name: str, default: object = None) -> object:
        return default


class CountingRegistry(HostRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    @override
    def snapshot(self) -> tuple[HostView, ...]:
        self.reads += 1
        return super().snapshot()


async def test_an_empty_desk_can_ask_for_the_remote_wait_and_the_phone_sees_the_same_result(tmp_path: Path) -> None:
    registry, clock = CountingRegistry(), VirtualClock()
    registry.reported(HostReport(DESK, HostOrder(1, 0), clock.wall(), HostSnapshot(())))
    registry.reported(HostReport(STUDIO, HostOrder(2, 0), clock.wall(), HostSnapshot((WAITING,))))
    home, sessions = Home(tmp_path), new_sessions(clock=clock)
    assert "No Claude Code sessions are running on the hub." in as_sent(sessions, home)
    act = next(item for item in every_act(sessions, home, registry.snapshot) if item.name == "session_overview")
    result = await act.body()
    assert registry.reads == 1
    assert result == {
        "sessions": [
            {
                "ref": {"host": "studio", "session_id": "same"},
                "membership": f"2/0/{clock.wall().isoformat()}",
                "label": "site",
                "state": "waiting for permission",
                "stale": False,
                "waiting": True,
                "observed_at": clock.wall().isoformat(),
            }
        ],
        "waiting_now": 1,
        "other_sessions": 0,
        "offline": [],
    }

    app = web.Application()
    routes = app.add_routes([sessions_route(clock, registry, "key", lambda _: None)])
    [route] = [
        route
        for route in routes
        if route.method == "GET" and route.resource and route.resource.canonical == "/sessions/list"
    ]
    for auth, status in (("", 401), ("Bearer key", 200)):
        request = make_mocked_request("GET", "/sessions/list", headers={"Authorization": auth}, app=app)
        response = await route.handler(request)
        assert isinstance(response, web.Response)
        assert response.status == status
        if status == 200:
            assert json.loads(response.text or "")["shown"] == result
    assert registry.reads == 2
    transport = OpenTransport()
    request = make_mocked_request(
        "GET",
        f"/sessions/list?seen={version_of(result)}",
        headers={"Authorization": "Bearer key"},
        app=app,
        transport=transport,
    )
    pending = asyncio.ensure_future(route.handler(request))
    await transport.checked
    clock.advance(WAIT_SECONDS)
    response = await pending
    assert isinstance(response, web.Response)
    assert json.loads(response.text or "")["shown"] == result
    assert registry.reads == 2
    registry.reported(HostReport(STUDIO, HostOrder(2, 1), clock.wall(), HostSnapshot(())))
    response = await route.handler(request)
    assert isinstance(response, web.Response)
    assert json.loads(response.text or "")["shown"]["sessions"] == []
    assert registry.reads == 3


def test_reconnecting_a_host_replaces_stale_waits_without_changing_session_references() -> None:
    registry, clock = HostRegistry(), VirtualClock()
    other = replace(IDLE, id=SessionId("two"), standing=StatusDialog("input needed"))
    registry.reported(HostReport(DESK, HostOrder(1, 0), clock.wall(), HostSnapshot((IDLE, other))))
    registry.reported(HostReport(STUDIO, HostOrder(2, 0), clock.wall(), HostSnapshot((WAITING,))))
    registry.lost(STUDIO, 2, dropped("offline"))
    shown = overview(registry.snapshot(), include_quiet=True)
    current, stale, idle = shown["sessions"]
    assert (shown["waiting_now"], shown["other_sessions"]) == (1, 1)
    assert (current["label"], stale["label"], idle["label"]) == (
        "site on desk, session 2",
        "site on studio",
        "site on desk, session 1",
    )
    assert stale["stale"]
    assert shown["offline"] == [{"host": "studio", "last_heard": clock.wall().isoformat()}]
    assert overview(registry.snapshot(), include_quiet=False)["sessions"] == [current, stale]
    registry.reported(HostReport(STUDIO, HostOrder(3, 0), clock.wall(), HostSnapshot((IDLE,))))
    shown = overview(registry.snapshot(), include_quiet=True)
    assert shown["offline"] == []
    assert [row["ref"] for row in shown["sessions"]].count(stale["ref"]) == 1
    assert overview(registry.snapshot(), include_quiet=False)["sessions"] == [current]


def test_literal_project_labels_are_reserved_when_assigning_spoken_qualifiers() -> None:
    registry, clock = HostRegistry(), VirtualClock()
    same = replace(IDLE, id=SessionId("also"))
    literal = replace(IDLE, id=SessionId("literal"), cwd=Path("/src/site on desk, session 1"))
    registry.reported(HostReport(DESK, HostOrder(1, 0), clock.wall(), HostSnapshot((IDLE, same, literal))))
    registry.reported(HostReport(STUDIO, HostOrder(2, 0), clock.wall(), HostSnapshot((IDLE,))))
    assert {row["label"] for row in overview(registry.snapshot(), include_quiet=True)["sessions"]} == {
        "site on studio",
        "site on desk, session 1",
        "site on desk, session 2",
        "site on desk, session 3",
    }
