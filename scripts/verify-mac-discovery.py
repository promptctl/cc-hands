"""Run the app's session setup in two disposable accounts, using the same arguments and sandbox as verify-mac-account."""

import asyncio
import json
import os
import select
import shlex
import subprocess
import sys
import tempfile
import termios
from collections import Counter
from collections.abc import Callable, Coroutine, Mapping
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import cast, override

from hands.brain.configdir import this_machine
from hands.client.media import Devices, Stream
from hands.clock import SYSTEM, Clock
from hands.core.effects import Fritter, Text, Type
from hands.core.session import PromptText
from hands.daemon import audiosetup, cli, desktop, discovery, loopback, terminal
from hands.daemon.guidance import Page
from hands.daemon.loopback import supervised
from hands.daemon.starting import invocation
from hands.sessions import hookconfig, spool
from hands.sessions.child import Captured, Outcome, Ran, SpawnedChildren
from hands.sessions.home import Home
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Payload
from hands.sessions.terminals import Untyped, type_into
from hands.sessions.tmux import found_in
from hands.sessions.typing import FritterSockets, Typist
from hands.sessions.waitstatus import Exited
from hands.voice import talkkey
from hands.voice.devicechoice import Endpoint
from hands.voice.pushtotalk import KeyEvent, Pressed, Released


class Fixture:
    """Supply frames at the PortAudio edge. Only this check's own input can satisfy its playback."""

    def __init__(self, phrase: bytes) -> None:
        self.phrase = phrase
        self.played = b""
        self.held: Callable[[KeyEvent], None] | None = None
        self.input = False
        self.closed = False
        self.requests: list[str] = []

    def tap(self, clock: Clock, heard: Callable[[KeyEvent], None], _lost: Callable[[], None]) -> Callable[[], None]:
        self.held = heard
        heard(Pressed(clock.now()))

        def stop() -> None:
            self.held = None

        return stop

    def open(self, **settings: object) -> Stream:
        assert not self.input
        self.input = bool(settings.get("input"))
        if self.input:
            assert self.held
            deliver = cast(Callable[[bytes, int, object, int], tuple[None, int]], settings["stream_callback"])
            _ = deliver(self.phrase, len(self.phrase) // 2, None, 0)
            self.held(Released())
        else:
            assert not self.held
            take = cast(Callable[[None, int, object, int], tuple[bytes, int]], settings["stream_callback"])
            self.played, _ = take(None, len(self.phrase) // 2, None, 0)
        return self

    def is_active(self) -> bool:
        return self.input

    def close(self) -> None:
        self.input = False

    def terminate(self) -> None:
        self.closed = True

    def guide(self, home: Home, account: Path, windows: SpawnedChildren) -> audiosetup.Setup:
        access = audiosetup.Permissions(
            lambda: (
                audiosetup.Authorization.AUTHORIZED if "mic" in self.requests else audiosetup.Authorization.UNDETERMINED
            ),
            lambda: self.requests.append("mic"),
            lambda: "key" in self.requests,
            lambda: self.requests.append("key"),
        )
        route = loopback.Route(Endpoint(1, "Mic", None), Endpoint(2, "Speakers", None))
        trial = loopback.Trial(
            SYSTEM,
            lambda: route,
            lambda _, active: Devices(SYSTEM, self, active=active),
            lambda *_: True,
            self.tap,
            lambda _: nullcontext(),
        )

        def check(expected: loopback.Route) -> None:
            def run(operation: loopback.Operation) -> None:
                replace(trial, progress=operation.report).check(expected, operation)

            work: Coroutine[object, object, None] = supervised(SYSTEM, lambda: True, trial.progress, run)
            asyncio.run(work)

        return audiosetup.Setup(
            home,
            home.root / "setup-speech",
            account / "desk",
            windows,
            lambda _: None,
            access,
            trial.route,
            check,
            lambda: Page("Review", "", "Continue"),
        )

    def verify(self, page: Page) -> None:
        for label in ("Continue", "Request Microphone", "Request Input Monitoring", "Start check"):
            assert page.action == label, page.title
            assert page.advance
            page = page.advance()
        assert self.requests == ["mic", "key"]
        assert self.closed
        assert self.played == self.phrase
        assert page.title == "Did you hear yourself?"
        assert page.alternative
        assert page.alternative[0] == "I heard myself"
        assert page.alternative[1]().title == "Voice check complete"
        print("After Terminal, both simulated grants led to fresh PCM playback and explicit confirmation.", flush=True)


class Windows(SpawnedChildren):
    """Capture the command for a new Terminal window so we can run it inside the disposable account."""

    launch: Path | None = None

    @override
    def run_blocking(
        self, *argv: str, limit: float, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> Outcome:
        if argv[0] == "/usr/bin/open":
            assert argv[1:3] == ("-b", "com.apple.Terminal")
            self.launch = Path(argv[3])
            return Ran(Exited(0), Captured(b""), Captured(b""))
        return super().run_blocking(*argv, limit=limit, cwd=cwd, env=env)


def received(home: Home) -> Counter[str]:
    events: Counter[str] = Counter()
    for file in home.spool.glob(f"*{spool.EVENTS}"):
        for line in file.read_bytes().splitlines():
            if line.strip():
                record = spool.parse_record(home.spool, line)
                if isinstance(record, spool.Heard):
                    assert record.fritter is None
                    assert record.hook.session_id() == file.stem
                    events[record.hook.text("hook_event_name")] += 1
    return events


def interactive(home: Home, env: dict[str, str], separate: Path | None) -> None:
    start = 'cd "$HOME/Shop Project" && exec claude --model sonnet'
    master, tty = os.openpty()
    termios.tcsetwinsize(tty, (34, 110))
    script = f"exec {shlex.quote(str(separate))}" if separate else start
    with subprocess.Popen(
        ["/bin/zsh", "-ilc", script],
        env={**env, "LANG": "en_US.UTF-8"},
        cwd=env["HOME"],
        stdin=tty,
        stdout=tty,
        stderr=tty,
    ) as child:
        os.close(tty)
        try:
            if separate:
                _ = os.write(master, start.encode() + b"\n")
            sent = False
            reason = "waiting for SessionStart"
            end = SYSTEM.now() + 20
            while SYSTEM.now() < end:
                if select.select([master], [], [], 0.15)[0]:
                    data = os.read(master, 65536)
                    if not data:
                        break
                for file in home.spool.glob(f"*{spool.EVENTS}"):
                    for line in file.read_bytes().splitlines():
                        if not line.strip():
                            continue
                        event = spool.parse_record(home.spool, line)
                        if not isinstance(event, spool.Heard) or not event.fritter:
                            continue
                        target = Fritter(event.fritter, event.pid)
                        if event.hook.text("hook_event_name") == "UserPromptSubmit":
                            assert sent
                            assert event.hook.text("prompt").strip() == "say hello"
                            print("The interactive Claude Code prompt reached the matching session hook.", flush=True)
                            return
                        if sent or event.hook.text("hook_event_name") != "SessionStart":
                            continue
                        try:
                            _ = Typist(event.fritter, event.pid, session=event.hook.session_id()).screen()
                        except Untyped as error:
                            reason = str(error)
                            continue
                        terminals = found_in(SpawnedChildren(SYSTEM, lambda _: None), env)
                        request = Type(event.hook.session_id(), target, Text(PromptText("say hello")))
                        task: Coroutine[object, object, None] = type_into(
                            terminals, FritterSockets(guard=SYSTEM), request, require_wrapper=True
                        )
                        asyncio.run(task)
                        sent = True
                        reason = "waiting for acceptance"
            raise RuntimeError(reason)
        finally:
            os.close(master)
            if child.poll() is None:
                child.terminate()


def restart(desk: Path) -> None:
    """Pause immediately after exec, before the development run has reacquired any resources."""
    begin = """
from pathlib import Path
import sys
from hands.clock import SYSTEM
from hands.daemon import cli
from hands.daemon.starting import execv
from hands.voice.talkkey import DeskAudio
events = []
assert not cli.hold(SYSTEM, DeskAudio(Path(sys.argv[1])), events.append, restarted=False)
assert events[-1].event == "hands.audio"
execv([sys.executable, "-IB", "-c", "import sys; print('restarted', flush=True); sys.stdin.read()"])
"""
    with subprocess.Popen(
        [sys.executable, "-IB", "-c", begin, str(desk)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as owner:
        try:
            assert owner.stdout
            assert owner.stdin
            assert select.select([owner.stdout], [], [], 20)[0]
            assert owner.stdout.readline() == b"restarted\n"
            events: list[str] = []
            with cli.during_setup(SYSTEM, talkkey.DeskAudio(desk), lambda event: events.append(event.event)) as held:
                assert held == cli.Running(owner.pid)
            assert events == ["hands.audio"]
            owner.stdin.close()
            assert owner.wait(timeout=10) == 0
        finally:
            if owner.poll() is None:
                owner.kill()
    with cli.during_setup(SYSTEM, talkkey.DeskAudio(desk), lambda _: None) as held:
        assert not held
    print("The development restart held the desk across exec and released it on quit.", flush=True)


def rehearse(root: Path, executable: Path, mock: Path, network: dict[str, str], *, existing: bool) -> None:
    development = Home(root / ".hands")
    root.mkdir(parents=True)
    if not existing:
        development.root.mkdir()
    home = desktop.application_home(root)
    ordinary = root / "ordinary"
    project = root / "Shop Project"
    project.mkdir()
    login = terminal.Login.of({"HOME": str(root), "SHELL": "/bin/zsh"}, home)
    login.command.parent.mkdir(parents=True)
    login.command.symlink_to(executable)
    _ = (root / ".zshrc").write_text('export CLAUDE_CODE_PLUGIN_DIRS=""\n')
    _ = (root / ".zlogin").write_text(
        'export PATH="$HOME/.local/bin:/usr/bin:/bin" CLAUDE_CONFIG_DIR="$HOME/ordinary/"\n'
        "export DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1\n"
    )
    env = {**login.environment, **network, "CFFIXED_USER_HOME": str(root)}
    _ = subprocess.run([mock, "login", ordinary, "--trust", project], env=env, check=True, capture_output=True)
    settings = ordinary / "settings.json"
    _ = settings.write_text('{"env":{"EXAMPLE":"kept"}}')

    def shell(command: str, given: str = "") -> int:
        return subprocess.run(
            [login.shell, "-ilc", command], cwd=root, env=env, input=given, text=True, capture_output=True, timeout=45
        ).returncode

    app = Path(sys.prefix).parents[1] / "MacOS/Hands"
    catalog = Catalog.bundled(home, app)
    windows = Windows(SYSTEM, lambda _: None)
    fixture = Fixture((b"\x40\x19" if existing else b"\x13\x28") * 320)
    audio = fixture.guide(home, root, windows)
    guide = discovery.Setup(catalog, login, windows, lambda _: None, this_machine(), audio.begin)
    if not existing:
        source = Payload.parse((app.parents[1] / "Resources/cc-hands.json").read_bytes())
        earlier = Catalog.prepare(home, app, "0.0.1", source)
        previous = replace(guide, catalog=earlier)
        first = previous.page()
        assert first.advance
        assert first.advance().action == "Connect commands"
    other = root / "Development source"
    for relative, contents in catalog.files.items():
        target = other / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative == Path("plugin") / hookconfig.HOOK_SCRIPT:
            contents = hookconfig.script()
        _ = target.write_text(contents)
    if existing:
        # The developer registered a plugin but has never created ~/.hands by using it.
        restart(audio.desk)
        assert home.root != development.root
        assert home.spool != development.spool
        # The application restart goes through its own native entry point.
        restarted = subprocess.run(invocation(home, "recall"), env=env, cwd=root, capture_output=True, timeout=30)
        assert restarted.returncode == 0, restarted.returncode
        assert shell(f"claude plugin marketplace add {shlex.quote(str(other))} --scope user --json") == 0
        assert shell("claude plugin install hands@cc-hands --scope user --json") == 0
    # A shell-local setting cannot grant consent for editing another account.
    profile = root / ".zlogin"
    original = profile.read_text()
    _ = profile.write_text('export PATH="$HOME/.local/bin:/usr/bin:/bin"\nCLAUDE_CONFIG_DIR="$HOME/other"\n')
    default = root / ".claude"
    default.mkdir(exist_ok=True)
    disabled_choice = default / "settings.json"
    _ = disabled_choice.write_text('{"enabledPlugins":{"hands@cc-hands":false}}')
    preserved = disabled_choice.read_bytes()
    assert "disabled" in guide.page().detail
    _ = profile.write_text(original)
    before = settings.read_bytes()
    ask = guide.page()
    assert ask.action == ("Use a test terminal" if existing else "Repair connection"), (ask.title, ask.detail)
    assert ask.advance
    result = ask.advance()
    turn = 'cd "$HOME/Shop Project" && claude -p "say hello" --max-turns 1 --model sonnet </dev/null'
    if existing:
        assert result.title == "Start Claude Code in the test terminal", (result.title, result.detail)
        assert windows.launch
        fixture.verify(result)
        with cli.during_setup(SYSTEM, home, lambda _: None) as held:
            assert not held
            reopened = guide.project_window(lambda: result)
            assert reopened.title == result.title, (reopened.title, reopened.detail)
        assert profile.read_text() == original
        assert shell("exec " + shlex.quote(str(windows.launch)), turn + "\nexit $?\n") == 1
        assert settings.read_bytes() == before
    else:
        assert result.title == "Session discovery is set up", (result.title, result.detail)
        assert guide.page().title == result.title
        assert result.advance
        assert result.action == "Connect commands"
        connected = result.advance()
        assert connected.title == "Terminal is ready", (connected.title, connected.detail)
        assert guide.page().title == connected.title
        fixture.verify(connected)
        with cli.during_setup(SYSTEM, home, lambda _: None) as held:
            assert not held
            ordinary = guide.project_window(lambda: connected)
            assert ordinary.title == "Use your usual terminal", (ordinary.title, ordinary.detail)
            assert not windows.launch
        assert shell(turn) == 1
    # The mock requests a harmless permission. One turn is the limit and no permission is given.
    expected = Counter(["SessionStart", "UserPromptSubmit", "PermissionRequest", "SessionEnd"])
    assert received(home) == expected, received(home)
    assert not received(development), received(development)
    assert not (project / "permission-sentinel").exists()
    assert Payload.parse(settings.read_bytes()).mapping("env")["EXAMPLE"] == "kept"
    if existing:
        assert shell(turn) == 1
        assert received(home) == expected
        assert received(development) == expected, received(development)
        assert settings.read_bytes() == before
        assert not (project / "permission-sentinel").exists()
        interactive(home, env, windows.launch)
        print("A test terminal reached the app alone. The next ordinary login reached development alone.")
    else:
        # Start from a normal app installation, then use a checkout for just one project.
        # The next ordinary session must still reach the app without repairing a registration.
        saved = settings.read_bytes()
        checkout = shlex.quote(str(other / "plugin"))
        scoped = turn.replace("&& claude ", f"&& CLAUDE_CODE_PLUGIN_DIRS={checkout} claude ")
        assert shell(scoped) == 1
        assert received(development) == expected, received(development)
        assert received(home) == expected, received(home)
        assert shell(turn) == 1
        assert received(home) == expected + expected, received(home)
        assert received(development) == expected, received(development)
        assert settings.read_bytes() == saved
        print("The checkout received only its project. The next ordinary session reached the app.", flush=True)
        interactive(home, env, None)
        assert shell("claude plugin disable hands@cc-hands --scope user") == 0
        disabled = settings.read_bytes()
        recovery = guide.page()
        assert "disabled" in recovery.detail
        assert recovery.alternative
        removed = recovery.alternative[1]()
        assert removed.title == "Terminal commands removed", (removed.title, removed.detail)
        assert profile.read_text() == original
        assert settings.read_bytes() == disabled
        assert shell("claude plugin enable hands@cc-hands --scope user") == 0
        removal = guide.page()
        assert removal.alternative
        finished = removal.alternative[1]()
        assert finished.title == "Session plugin removed", (finished.title, finished.detail)
        assert guide.page().action == "Connect sessions"
        assert Payload.parse(settings.read_bytes()).mapping("env")["EXAMPLE"] == "kept"
        print("Upgraded the plugin, received each hook once, respected Disable and removed only the app registration.", flush=True)
    assert disabled_choice.read_bytes() == preserved


def main(executable: Path, mock: Path) -> None:
    with tempfile.TemporaryDirectory() as stage:
        root = Path(stage).resolve()
        scenarios = root / "scenarios"
        scenarios.mkdir()
        request = {"type": "tool_use", "name": "Bash", "input": {"command": "touch permission-sentinel"}}
        reply = {"kind": "message", "content": [request], "stop_reason": "tool_use"}
        _ = (scenarios / "permission.json").write_text(
            json.dumps({"match": {"lastUserContains": ["say hello"]}, "reply": reply})
        )
        with subprocess.Popen(
            [mock, "serve", "--port", "0", "--scenarios", scenarios], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as provider:
            try:
                assert provider.stdout
                ready = Payload.parse(provider.stdout.readline())
                address = f"http://127.0.0.1:{ready.integer('port')}"
                network = {
                    "HTTP_PROXY": address,
                    "HTTPS_PROXY": address,
                    "NODE_EXTRA_CA_CERTS": ready.text("ca"),
                    "NO_PROXY": "127.0.0.1,localhost",
                }
                rehearse(root / "new", executable, mock, network, existing=False)
                rehearse(root / "developer", executable, mock, network, existing=True)
            finally:
                provider.terminate()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
