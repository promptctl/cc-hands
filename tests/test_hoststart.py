import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol, override

import pytest
from fakeprocesses import processes
from faketerminals import FakeTerminals

from hands.brain.mcp import CallSpans
from hands.core.bearer import bearer
from hands.core.effects import Input, Type
from hands.core.place import ClientCall
from hands.core.session import Membership, SessionId
from hands.core.tmux import Keyboard
from hands.sessions import hoststart, startsession
from hands.sessions.channel import HostEnd, HubEnd, InProcess
from hands.sessions.enrollment import Token
from hands.sessions.home import Home
from hands.sessions.hostlistener import Enrolled, HostReport, Listener
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName
from hands.sessions.hoststart import NoStart, PossibleStart, Starter, StartsProjects, Target, resolve
from hands.sessions.overview import selected_reader
from hands.sessions.registry import Sessions, unread, untyped
from hands.sessions.reporter import Reported, Reporter
from hands.sessions.startsession import Project, Started
from hands.sessions.wide import root
from hands.virtualclock import VirtualClock
from hands.voice.clips import ReplyAddress
from hands.voice.directed import DirectedActions, SpokenActions, directed_tools, host_start_tool


def member(path: Path) -> Membership:
    return Membership(SessionId("one"), 1, path, path / "transcript.jsonl")


def test_a_project_name_must_identify_a_single_directory_on_the_addressed_host(tmp_path: Path) -> None:
    first, second = (tmp_path / host / "project" for host in ("one", "two"))
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    named = resolve("project", [member(first), member(first)])
    assert isinstance(named, Project) and Path(named.path) == first.resolve()
    assert isinstance(resolve("project", [member(first), member(second)]), NoStart)
    unknown = resolve("project", [])
    assert isinstance(unknown, NoStart) and "full path" in unknown.reason


async def test_an_empty_host_refuses_a_replaced_directory_at_the_terminal_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "workspace"
    path.mkdir()
    terminals = FakeTerminals()
    host = hoststart.on_host(Home(tmp_path), VirtualClock(), terminals, processes(), lambda _: None, {}, lambda: ())
    target = await host.resolve(str(path))
    assert isinstance(target, Project)
    original = startsession.project_folder

    def replaced_before_open(folder: Path) -> Path:
        _ = path.rename(tmp_path / "old")
        path.mkdir()
        return original(folder)

    monkeypatch.setattr(startsession, "project_folder", replaced_before_open)
    result = await host.start(target, "sonnet")
    assert isinstance(result, NoStart) and "changed" in result.reason
    assert not terminals.servers


async def test_resolving_a_host_directory_leaves_the_hub_loop_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()

    def members() -> tuple[Membership, ...]:
        assert asyncio.get_running_loop() is loop
        return (member(tmp_path),)

    original = startsession.project_folder

    def directory(folder: Path) -> Path:
        with pytest.raises(RuntimeError, match="no running event loop"):
            _ = asyncio.get_running_loop()
        return original(folder)

    monkeypatch.setattr(startsession, "project_folder", directory)

    def unexpected(_project: Project, _model: str | None) -> Awaitable[Started]:
        raise AssertionError("a lookup cannot open a window")

    assert isinstance(await Starter(members, unexpected).resolve(tmp_path.name), Project)


class ReadyHosts(HostRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    @override
    def reported(self, report: HostReport) -> None:
        super().reported(report)
        if not self.ready.done():
            self.ready.set_result(None)


class Serves(Protocol):
    def serve(self, enrolled: Enrolled, channel: HubEnd) -> Coroutine[object, object, None]: ...


class Reports(Protocol):
    def report(self, channel: HostEnd) -> Coroutine[object, object, Reported]: ...


@asynccontextmanager
async def connected(
    listener: Listener,
    registry: ReadyHosts,
    clock: VirtualClock,
    name: HostName,
    starter: Starter,
    *,
    supports_start: bool = True,
) -> AsyncGenerator[InProcess]:
    scope = clock.uuid()
    admission = listener.admits(name, bearer("token"), scope)
    assert isinstance(admission, Enrolled)
    link = InProcess(action_scope=scope, launch_supported=supports_start)
    typist: Callable[[Type[Input]], Coroutine[object, object, None]] = untyped
    keyboards: Callable[[Sequence[int]], Coroutine[object, object, list[Keyboard]]] = unread
    sessions = Sessions(clock, lambda _: None, typist=typist, keyboards=keyboards)
    reporter: Reports = Reporter(sessions, asyncio.Event(), clock, 10.0, starter)
    serving_host: Serves = listener
    registry.ready = asyncio.get_running_loop().create_future()
    async with asyncio.TaskGroup() as tasks:
        serving: Coroutine[object, object, None] = serving_host.serve(admission, link.hub)
        reporting: Coroutine[object, object, Reported] = reporter.report(link.host)
        _ = tasks.create_task(serving)
        _ = tasks.create_task(reporting)
        try:
            await registry.ready
            yield link
        finally:
            link.drop("fixture disconnected")


async def test_only_the_named_hosts_window_opens_after_the_originating_caller_hears_and_confirms(
    tmp_path: Path,
) -> None:
    east, west = HostName("east"), HostName("west")
    clock = VirtualClock()
    registry = ReadyHosts()
    listener = Listener(HostName("hub"), lambda _: Token("token"), registry, clock, lambda _: None)
    opens: list[tuple[HostName, Path, str | None]] = []

    def host(name: HostName) -> Starter:
        path = tmp_path / name / "billing"
        path.mkdir(parents=True)

        async def launch(project: Project, model: str | None) -> Started:
            opens.append((name, Path(project.path), model))
            clock.advance(
                12
            )  # The host can still be waiting for Claude Code to join after an ordinary action times out.
            return Started(SessionId("new"), "billing", "%2")

        start: Callable[[Project, str | None], Coroutine[object, object, Started]] = launch
        return Starter(lambda: (member(path),), start)

    spans = CallSpans()
    call = ClientCall("browser", "original")
    replacement = ClientCall("browser", "replacement")
    alive: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    controls = DirectedActions(
        spans.reply_address,
        lambda _: alive,
        lambda _: None,
        spans.on_readback,
        registry,
        selected_reader(registry, listener, clock),
        listener,
        clock,
        listener,
    )
    propose = host_start_tool(controls)
    _, receipt_tool = directed_tools(controls)
    spoken: SpokenActions = controls
    spans.opened("ask", root(clock), ReplyAddress(call, "turn-1"))
    spans.opened("new", root(clock), ReplyAddress(replacement, "turn-2"))
    async with (
        connected(listener, registry, clock, east, host(east)),
        connected(listener, registry, clock, west, host(west)),
    ):
        with spans.running("ask"):
            default = await propose.body(host="west", project="billing")
            literal = await propose.body(host="west", project="billing", model="the default model")
            assert default["says"] != literal["says"]
            prompt = await propose.body(host="west", project="billing", model="sonnet")
            assert all(word in str(prompt["says"]) for word in ("west", "billing", "sonnet", "start it"))
            assert not opens and controls.offered(call) is None
            heard = spans.readback_receipt("ask")
            assert heard is not None
            heard.confirm()
            offered = controls.offered(call)
            assert offered is not None
            assert controls.answer(offered, replacement, "start it") is None
            receipt = controls.answer(offered, call, "start it")
            assert receipt is not None
            assert (await spoken.apply(receipt)).status == "joined"
            assert controls.answer(None, call, "start it") is receipt
            assert (await spoken.apply(receipt)).status == "joined"
            assert (await receipt_tool.body())["session"] == {"host": "west", "session_id": "new"}
        with spans.running("new"):
            assert "error" in await receipt_tool.body()
        assert opens == [(west, (tmp_path / west / "billing").resolve(), "sonnet")]


async def test_losing_an_empty_hosts_connection_after_dispatch_never_repeats_a_launch(tmp_path: Path) -> None:
    clock = VirtualClock()
    host = HostName("studio")
    registry = ReadyHosts()
    listener = Listener(HostName("hub"), lambda _: Token("token"), registry, clock, lambda _: None)
    starts: StartsProjects = listener
    entered: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    joining: asyncio.Future[Started] = asyncio.get_running_loop().create_future()
    launched: list[Path] = []

    def launch(project: Project, _model: str | None) -> Awaitable[Started]:
        launched.append(Path(project.path))
        entered.set_result(None)
        return joining

    starter = Starter(lambda: (), launch)
    assert isinstance(await starts.resolve_at(host, str(tmp_path)), NoStart)
    async with connected(listener, registry, clock, host, starter) as link:
        target = await starts.resolve_at(host, str(tmp_path))
        assert isinstance(target, Target)
        attempt = asyncio.ensure_future(starts.start_at(target, None))
        await entered
        link.drop("receipt lost")
        assert isinstance(await attempt, PossibleStart)
    async with connected(listener, registry, clock, host, starter):
        assert isinstance(await starts.start_at(target, None), NoStart)
        assert launched == [tmp_path.resolve()]
    async with connected(listener, registry, clock, host, starter, supports_start=False):
        assert isinstance(await starts.resolve_at(host, str(tmp_path)), NoStart)

    replacement_registry = ReadyHosts()
    replacement = Listener(HostName("hub"), lambda _: Token("token"), replacement_registry, clock, lambda _: None)
    restarted: StartsProjects = replacement

    def after_restart(project: Project, _model: str | None) -> Awaitable[Started]:
        launched.append(Path(project.path))
        result: asyncio.Future[Started] = asyncio.get_running_loop().create_future()
        result.set_result(Started(SessionId("fresh"), "project", "%3"))
        return result

    async with connected(replacement, replacement_registry, clock, host, Starter(lambda: (), after_restart)):
        fresh = await restarted.resolve_at(host, str(tmp_path))
        assert isinstance(fresh, Target) and fresh.epoch == target.epoch and fresh.scope != target.scope
        assert isinstance(await restarted.start_at(target, None), NoStart)
        assert isinstance(await restarted.start_at(fresh, None), Started)
        assert launched == [tmp_path.resolve(), tmp_path.resolve()]
