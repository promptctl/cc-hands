"""Operate the installed guide's controls with a disposable login, audio callbacks and a supervised voice process."""

import asyncio
import socket
import threading
from collections.abc import Awaitable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
from test_account_setup import Mac
from test_audio_setup import Desk
from test_threads import Untimed

from hands.daemon import connectphone, diagnostics, service
from hands.daemon.application import Application, Checking, Checks, Menu
from hands.daemon.cli import check_port, recording_health
from hands.daemon.guidance import Page
from hands.daemon.run import Startup, local_audio
from hands.daemon.starting import CannotStart, Remedy
from hands.sessions import audit, heartbeat
from hands.sessions.otlp import Exports
from hands.sessions.waitstatus import Exited
from hands.threads import tell
from hands.voice.devicechoice import Choices, Off
from hands.voice.listening import LISTENING_MODES, ListeningMode, PhoneListeningMode
from hands.voice.pairing import VALID_FOR, Invitation, Pairing


def test_the_guide_gets_the_supervisors_error_and_cannot_submit_work_after_shutdown() -> None:
    loop = Untimed()
    worker = threading.Thread(target=loop.run_forever)
    worker.start()

    async def blocked() -> None:
        assert asyncio.get_running_loop() is loop
        raise OSError("could not launch")

    def fails() -> Awaitable[None]:
        return blocked()

    try:
        with pytest.raises(OSError, match="could not launch"):
            service.on_supervisor(loop, fails)
    finally:
        assert tell(loop, loop.stop)
        worker.join()
        loop.close()
    with pytest.raises(RuntimeError, match="supervisor is closed"):
        service.on_supervisor(loop, fails)


@dataclass
class Voice:
    pid: int
    stops: int = 0
    result: Exited | None = None
    stuck: bool = False

    def ended(self) -> Exited | None:
        return self.result

    def stop(self) -> bool:
        self.stops += 1
        if self.stuck:
            return False
        self.result = Exited(0)
        return True


class MacApp:
    def __init__(self, root: Path) -> None:
        self.mac = Mac(root)
        self.desk = Desk(root)
        self.started: list[Voice] = []
        self.checked = Future[Page]()
        self.cancelled = False
        self.checks_closed = threading.Event()
        self.published: list[Menu | None] = []
        self.holder: int | None = None
        self.beat: heartbeat.Verdict = heartbeat.NeverRan(self.mac.home.status)
        self.app = self.launch()

    def launch(self) -> Application:
        def spawn() -> Voice:
            child = Voice(100 + len(self.started))
            self.started.append(child)
            self.holder = child.pid
            return child

        signed = self.mac.guide()
        service_handle = service.Service(spawn, lambda: self.holder, lambda: self.beat)

        def cancel() -> None:
            self.cancelled = True

        app = Application(
            service_handle,
            signed,
            self.desk.setup(),
            Checks(),
            lambda: Page("Connect Terminal", "", "Connect"),
            self.published.append,
            self.checks_closed.set,
            lambda _owner, _revoke: Checking(self.checked, cancel),
        )
        return app

    def report(
        self, *, expired: bool = False, listening: bool = False, starting: bool = False,
        mode: ListeningMode = "off", at_phone: PhoneListeningMode | None = None,
    ) -> None:
        now = self.mac.clock.wall()
        self.beat = heartbeat.Up(
            heartbeat.Status(
                self.started[-1].pid,
                now,
                now,
                timedelta(seconds=2),
                "starting" if starting else "running",
                0,
                None,
                heartbeat.Run(None, listening, (heartbeat.LOGIN_EXPIRED,) if expired else (), mode, at_phone=at_phone),
            )
        )

    def finish(self) -> None:
        assert not self.started
        assert self.app.start().title == "Starting voice"


def test_an_existing_lock_holder_cannot_be_adopted_or_stopped(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.holder = 998
    assert "Quit it normally" in fixture.app.start().detail
    assert fixture.app.quit()
    assert not fixture.started
    assert not fixture.mac.children.asked
    assert not fixture.mac.processes.signalled


def test_a_single_hand_follows_only_the_claimed_child_and_no_project_is_normal(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    app = fixture.app
    fixture.finish()
    [voice] = fixture.started
    fixture.report(starting=True)
    assert app.status().title == "Starting voice"
    assert app.menu
    assert "✋" not in app.menu.title
    fixture.report()
    fixture.holder = 828
    assert app.status().title == "Starting voice"
    fixture.holder = voice.pid
    ready = app.status()
    assert ready.title == "Hands is ready"
    assert app.menu
    assert app.menu.title == "✋"
    fixture.report(listening=True)
    assert app.status().title == "Hands is listening"
    assert app.menu
    assert app.menu.title == "✋ 🎙"
    assert len(fixture.started) == 1
    assert not fixture.mac.requests
    assert not fixture.mac.children.asked
    assert app.quit()
    assert voice.stops == 1
    fixture.holder = None
    assert app.start().title == "Voice couldn’t start"
    assert len(fixture.started) == 1
    relaunched = fixture.launch()
    assert relaunched.start().title == "Starting voice"
    assert relaunched.status().title == "Starting voice"  # old listening heartbeat
    fixture.report()
    assert relaunched.status().title == "Hands is ready"
    assert not fixture.mac.children.asked
    assert len(fixture.started) == 2


@pytest.mark.parametrize("code", [*Remedy, 1])
def test_failure_offers_recovery_without_restart_loop(tmp_path: Path, code: int) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    fixture.started[0].result = Exited(code)
    fixture.holder = None
    failed = fixture.app.status()
    assert failed.detail
    assert fixture.app.status() == failed
    if code == Remedy.WAKE:
        assert "Hey Hands" in failed.detail
    assert fixture.app.menu
    assert "Voice stopped" in fixture.app.menu.detail
    assert len(fixture.started) == 1
    assert fixture.app.start().title == "Starting voice"
    assert len(fixture.started) == 2


@pytest.mark.outside
def test_busy_port_probe_leaves_the_other_listener_working_and_allows_a_retry() -> None:
    host = "127.0.0.1"
    with socket.socket() as owner:
        owner.bind((host, 0))
        owner.listen()
        port = cast(tuple[str, int], owner.getsockname())[1]
        with pytest.raises(CannotStart) as blocked:
            check_port(host, port)
        assert blocked.value.remedy == Remedy.PORT
        with socket.create_connection((host, port), timeout=3) as client, owner.accept()[0] as server:
            client.sendall(b"x")
            assert server.recv(1) == b"x"
            client.shutdown(socket.SHUT_WR)
            assert not server.recv(1)
    check_port(host, port)


def test_a_missing_history_record_reaches_the_hand_even_after_the_next_write_works(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    assert isinstance(fixture.beat, heartbeat.Up)
    status = fixture.beat.status
    assert isinstance(status.writer, heartbeat.Run)
    location = fixture.mac.home.audit
    writer = audit.AuditLog(location, fixture.mac.clock.wall)
    exports = Exports(writer.record, fixture.mac.clock)
    assert not recording_health(writer, exports)
    obstruction = audit.segment(location, 0)
    obstruction.mkdir()
    exports.record(audit.Transcribed("private phrase"))
    obstruction.rmdir()
    exports.record(audit.Transcribed("the next question"))

    live = replace(status.writer, listening=True, degraded=recording_health(writer, exports))
    encoded = heartbeat.encode(replace(status, writer=live))
    assert "private phrase" not in encoded
    fixture.beat = heartbeat.Up(heartbeat.parse(encoded.encode()))
    page = fixture.app.status()
    assert fixture.app.menu
    assert "history incomplete" in fixture.app.menu.title
    assert "🎙" in fixture.app.menu.title
    assert "folder access" in page.detail
    assert "project terminal" in page.detail
    assert fixture.app.voice.pause()
    fixture.holder = None
    _ = fixture.app.start()
    fixture.report()
    assert "History incomplete" in fixture.app.status().detail


def test_deliberately_disabled_devices_are_distinct_from_a_missing_microphone(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    assert isinstance(fixture.beat, heartbeat.Up)
    status = fixture.beat.status
    assert isinstance(status.writer, heartbeat.Run)
    off = local_audio(Choices(input=Off(), output=Off()))
    fixture.beat = heartbeat.Up(replace(status, writer=replace(status.writer, degraded=off)))
    page = fixture.app.status()
    assert "microphone" in page.detail
    assert "speaker" in page.detail
    assert fixture.app.menu
    assert "✋" not in fixture.app.menu.title
    assert not local_audio(Choices())


def test_an_unreaped_child_prevents_replacement_and_login(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report(expired=True)
    fixture.started[-1].stuck = True
    app = fixture.app
    assert not app.voice.pause()
    assert app.start().title == "Your Claude sign-in expired"
    assert len(fixture.started) == 1
    assert not fixture.mac.children.asked
    assert not app.quit()
    fixture.started[-1].stuck = False
    assert app.quit()


@pytest.mark.parametrize("phone_first", [True, False])
def test_the_packaged_pipeline_waits_for_both_the_key_and_the_actual_phone_listener(phone_first: bool) -> None:
    ready = Startup(desk=True, packaged=True)
    order = (ready.phone, ready.hearing) if phone_first else (ready.hearing, ready.phone)
    ready.started.set()
    assert ready.state == "starting"
    order[0].set()
    assert ready.state == "starting"
    order[1].set()
    assert ready.state == "running"


def test_the_hand_shows_what_opens_a_turn_and_how_to_turn_it_off(tmp_path: Path) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    # The follow-up window is promised off and under the wake word, and never in conversation mode, which has none.
    answer = "After Hands asks you something, you can just answer for five seconds."
    fixture.report(mode="wake word")
    assert "right Command" in app.status().detail
    assert answer in app.status().detail
    assert app.menu == Menu("✋ Wake word", "Wake word", True)
    fixture.report(mode="conversation", listening=True)
    assert "without a wake word" in app.status().detail
    assert "answer for five seconds" not in app.status().detail
    assert app.menu == Menu("✋ 🎙 Conversation", "Listening · Conversation", True)
    fixture.report()
    assert answer in app.status().detail
    assert app.menu == Menu("✋", "Push-to-talk", True)


@pytest.mark.parametrize("action", ["hide", "expire", "replace", "late", "revoke", "back", "switch"])
def test_phone_code_and_disconnect_belong_to_the_offering_run(tmp_path: Path, action: str) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    fixture.report()
    app = fixture.app
    phone = Pairing(fixture.mac.clock)
    other = ("https://192.168.1.20",) if action == "switch" else ()
    invite = phone.invite("https://phone.example.test", *other)
    assert isinstance(invite, Invitation)
    actions: list[str | None] = []

    def start(_owner: service.Observed, revoke: str | None) -> Checking:
        actions.append(revoke)
        return Checking(fixture.checked, fixture.checks_closed.set)

    app.phone = start
    pending = app.connect_phone()
    assert isinstance(pending, diagnostics.Inspection)
    assert actions == [None]

    def click(page: diagnostics.Inspection, *, other: bool = False) -> Page:
        operation = page.alternative[1] if other and page.alternative else page.advance
        assert operation
        return app.phone_page(page, app.voice.read(), operation)

    if action == "back":
        assert click(pending).title == "Hands is ready"
        assert fixture.checks_closed.is_set()
        return
    page = connectphone.page(pending.owner, invite, app.status, app.connect_phone, app.connect_phone)
    fixture.checked.set_result(page)
    if action == "late":
        fixture.mac.clock.advance(2)
        fixture.report()
        assert app.phone_page(pending, app.voice.read()).title == "Hands is ready"
        return
    shown = app.phone_page(pending, app.voice.read())
    assert isinstance(shown, connectphone.Code)
    assert invite.code not in repr(shown)
    assert shown.image not in repr(shown).encode()
    assert invite.link not in str(fixture.published)
    if action == "switch":
        second = click(shown)
        assert isinstance(second, connectphone.Code)
        assert second.image == connectphone.qr(invite.links[1])
        assert click(second, other=True).title == "Disconnecting phone…"
        assert actions == [None, invite.reference]
    elif action == "hide":
        assert click(shown).title == "Hands is ready"
        assert phone.current == invite
    elif action == "expire":
        fixture.mac.clock.advance(VALID_FOR.total_seconds())
        assert app.phone_page(shown, app.voice.read()).title == "The code has expired"
    elif action == "replace":
        fixture.mac.clock.advance(2)
        fixture.report()
        assert click(shown, other=True).title == "Hands is ready"
        assert actions == [None]
    else:
        assert click(shown, other=True).title == "Disconnecting phone…"
        assert actions == [None, invite.reference]


def test_withdrawing_phone_checks_before_start_and_while_waiting_drains_only_started_work() -> None:
    from hands.daemon.operations import Stopped

    entered = threading.Event()
    retired = threading.Event()
    visits: list[str] = []

    async def slow() -> Page:
        visits.append("started")
        entered.set()
        try:
            return await asyncio.Future[Page]()
        finally:
            # The caller can quit immediately. Cleanup still gets another turn on the loop.
            done = asyncio.Future[None]()
            _ = asyncio.get_running_loop().call_soon(done.set_result, None)
            await done
            retired.set()

    def request() -> Awaitable[Page]:
        return slow()

    with ThreadPoolExecutor(max_workers=1) as worker:
        held = Checking.start(worker, request)
        try:
            assert entered.wait()
            queued = Checking.start(worker, request)
            queued.stop()
        finally:
            held.stop()
    assert retired.is_set()
    assert visits == ["started"]
    for check in (held, queued):
        with pytest.raises(Stopped):
            _ = check.result.result()


@pytest.mark.parametrize("mode", LISTENING_MODES)
def test_the_hand_follows_the_microphone_and_returns_to_the_prior_mac_mode(tmp_path: Path, mode: ListeningMode) -> None:
    fixture = MacApp(tmp_path)
    fixture.finish()
    app = fixture.app
    fixture.report(mode=mode)
    before = app.status()
    mac_menu = app.menu
    fixture.report(mode=mode, at_phone="off")
    assert "Replies to your phone play there" in app.status().detail
    assert app.menu == Menu("✋ Phone", "Phone · Hold to talk", True)
    fixture.report(mode=mode, at_phone="wake word", listening=True)
    assert app.status().title == "Listening on your phone"
    assert app.menu == Menu("✋ 🎙 Phone", "Listening · Phone · Wake word", True)
    fixture.report(mode=mode)
    assert app.status().detail == before.detail
    assert app.menu == mac_menu
