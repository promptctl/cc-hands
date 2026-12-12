"""A desk voice tool and the phone Sessions view read the same host observations."""

import json
from dataclasses import replace
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from conftest import new_sessions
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
from hands.voice.phonepage import sessions_route

DESK, STUDIO = HostName("desk"), HostName("studio")
ID = SessionId("same")
IDLE = HostSession(ID, Path("/code/site"), None, AtRest())
WAITING = replace(IDLE, standing=HeldDialog("permission", RequestId("ask")))


async def test_an_empty_desk_can_ask_for_the_remote_wait_and_the_phone_sees_the_same_result(tmp_path: Path) -> None:
    registry, clock = HostRegistry(), VirtualClock()
    registry.reported(HostReport(DESK, HostOrder(1, 0), clock.wall(), HostSnapshot(())))
    registry.reported(HostReport(STUDIO, HostOrder(2, 0), clock.wall(), HostSnapshot((WAITING,))))
    home, sessions = Home(tmp_path), new_sessions(clock=clock)
    reads = 0

    def hosts() -> tuple[HostView, ...]:
        nonlocal reads
        reads += 1
        return registry.snapshot()

    assert "No Claude Code sessions are running on the hub." in as_sent(sessions, home)
    act = next(item for item in every_act(sessions, home, hosts) if item.name == "session_overview")
    result = await act.body()
    assert reads == 1
    assert result == {
        "sessions": [
            {
                "ref": {"host": "studio", "session_id": "same"},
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
    routes = app.add_routes([sessions_route(clock, hosts, "key", lambda _: None)])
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
    assert reads == 2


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
        "site on desk (two)",
        "site on studio",
        "site on desk (same)",
    )
    assert stale["stale"]
    assert shown["offline"] == [{"host": "studio", "last_heard": clock.wall().isoformat()}]
    assert overview(registry.snapshot(), include_quiet=False)["sessions"] == [current, stale]
    registry.reported(HostReport(STUDIO, HostOrder(3, 0), clock.wall(), HostSnapshot((IDLE,))))
    shown = overview(registry.snapshot(), include_quiet=True)
    assert shown["offline"] == []
    assert [row["ref"] for row in shown["sessions"]].count(stale["ref"]) == 1
    assert overview(registry.snapshot(), include_quiet=False)["sessions"] == [current]
