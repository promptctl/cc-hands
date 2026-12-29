"""Run with packaged Python and tests/offline.sb. The two PTYs, plugin, tmux and app commands are real."""

import asyncio
import os
import select
import shlex
import subprocess
import sys
import tempfile
import termios
from collections.abc import Awaitable, Callable, Coroutine, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from hands.clock import SYSTEM
from hands.core.drafts import AmendDraft, Reviewed, SendDraft, StageDraft
from hands.core.effects import Fritter, Input, Submitted, Text, Type, Typed
from hands.core.session import DraftName, PromptText, SessionId, Staged
from hands.core.tmux import Keyboard
from hands.daemon import desktop, terminal
from hands.daemon.shellcommands import Pair
from hands.sessions import hookconfig, spool, wrapper
from hands.sessions.audit import AuditLog, Transcribed
from hands.sessions.child import SpawnedChildren
from hands.sessions.hearing import Hearing
from hands.sessions.home import Home
from hands.sessions.kernel import KERNEL
from hands.sessions.marketplace import Catalog
from hands.sessions.names import SessionNames
from hands.sessions.reader import Reader
from hands.sessions.registry import Sessions, unread, untyped
from hands.sessions.tail import Tails
from hands.sessions.terminals import Fritters, Untyped, type_into
from hands.sessions.tmux import found_in
from hands.sessions.typing import FritterSockets, Typist
from hands.sessions.wide import begun, unit
from hands.voice.drafts import Drafts

# A controlled Claude with a real keyboard. Its test protocol travels on stdout
# so a stalled repaint can be held until after the attempted delivery.
PROGRAM = r"""
import json, os, signal, subprocess, sys, tty, uuid
from pathlib import Path

if not os.isatty(0) or not os.isatty(1):
    assert "FRITTER_SOCKET" not in os.environ
    print(json.dumps([Path.cwd().name, sys.argv[1:], sys.stdin.read()]))
    sys.exit(23)
tty.setraw(0)
name = Path.cwd().name.split()[0]
def hook(kind,prompt=""):
    payload = json.dumps(dict(hook_event_name=kind,session_id=name,cwd=os.getcwd(),prompt=prompt,
        source="startup",prompt_id=uuid.uuid4().hex,permission_mode="default",
        transcript_path=str(Path.cwd()/"session.jsonl")),separators=(",",":"))
    subprocess.run(["/bin/sh",os.environ["TEST_HOOK"]],input=payload,text=True,capture_output=True,check=True)

def draw(value=""):
    print("\x1b[2J\x1b[H\x1b[?2004h──────\r\n❯\u00a0"+value+"\r\n──────\r\nREADY",end="",flush=True)

if name=="Shop":
    for expected in [b"login\r",b"\x1b[A\r"]:
        print("CHOOSE",end="",flush=True)
        assert b"".join(os.read(0,1) for byte in expected)==expected
hook("SessionStart")
draw("\x1b[2mTry asking\x1b[0m")
if name=="Pane":
    subprocess.run([os.environ["TEST_TMUX"],"wait-for","-S","prompt"],check=True)
record=b""
while True:
    key=os.read(0,1)
    if not key or key==b"\x04": break
    record+=key
    if record==b"p": print("HELD",end="",flush=True)
    if record==b"pa": draw("pa")
    if key==b"\r":
        Path("received").write_bytes(record)
        prompt=record[:-1].removeprefix(b"\x1b[200~").removesuffix(b"\x1b[201~")
        # Reproduce the altered shape Claude reports on queued and long pastes.
        kept=prompt.decode().strip()
        if "\n" in kept:
            kept='\n\n<pasted_content id="sample">\n'+kept+'\n</pasted_content id="sample">\n'
        hook("UserPromptSubmit",kept)
        if name=="Pane":
            subprocess.run([os.environ["TEST_TMUX"],"wait-for","-S","received"],check=True)
        print("RECEIVED",end="",flush=True)
        record=b""
        if name=="Shop":
            # A different process group takes the very same child terminal.
            signal.signal(signal.SIGTTOU,signal.SIG_IGN)
            with subprocess.Popen(["/bin/cat"],stdin=subprocess.PIPE,process_group=0) as other:
                os.tcsetpgrp(0,other.pid)
                draw()
                with open("release","rb") as gate: gate.read()
                os.tcsetpgrp(0,os.getpgrp())
                other.stdin.close()
            print("RETURNED",end="",flush=True)
        else: draw()
"""


def until(controller: int, mark: bytes) -> bytes:
    seen = b""
    while mark not in seen and len(seen) < 65536:
        assert select.select([controller], [], [], 20)[0], seen
        part = os.read(controller, 4096)
        assert part, seen
        seen += part
    assert mark in seen
    return seen


def probe_with_eof(login: terminal.Login, expected: terminal.Resolution) -> None:
    """Make BSD script send EOF between two parts of the Bash command frame."""
    script = terminal.PROBE.replace(
        "/bin/sh -c 'printf", "read -r ignored </dev/tty || :\n/bin/sh -c 'printf", 1
    )
    with subprocess.Popen(
        ["/usr/bin/script", "-q", "/dev/null", login.shell, "-ilc", script],
        cwd=login.account,
        env=login.environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        try:
            first = until(process.stdout.fileno(), f"\0Hands\0file\0{login.command}\0".encode())
            process.stdin.close()
            process.stdin = None
            rest, _ = process.communicate(timeout=20)
        finally:
            if process.poll() is None:
                process.kill()
        assert process.returncode == 0
    _, marker, frame = (first + rest).rpartition(b"\0Hands\0")
    assert marker and terminal.resolution(login, frame) == expected


def receiver(home: Home, name: str) -> Fritter:
    line = next(line for line in (home.spool / (name + spool.EVENTS)).read_bytes().splitlines() if line.strip())
    event = spool.parse_record(home.spool, line)
    assert isinstance(event, spool.Heard)
    assert event.hook.text("hook_event_name") == "SessionStart"
    assert event.fritter
    assert event.hook.session_id() == name
    return Fritter(event.fritter, event.pid)


class HookReader(Protocol):
    def live(self, read: spool.Heard, written_at: float) -> Awaitable[None]: ...


async def send_reviewed(home: Home, controller: int, shop: Path, billing: Path) -> None:
    """Hold the spool until after the receipt, then check what Hands hears from both terminals."""
    submitted: list[Submitted] = []
    fritters: Fritters = FritterSockets(guard=SYSTEM)
    typist: Callable[[Type[Input]], Awaitable[None]] = untyped
    keyboards: Callable[[Sequence[int]], Awaitable[list[Keyboard]]] = unread
    record = AuditLog(home.audit, SYSTEM.wall).record
    sessions = Sessions(
        SYSTEM,
        record,
        typist=typist,
        keyboards=keyboards,
        prepare_prompt=fritters.prepare,
        submitted_sink=submitted.append,
    )
    reader = Reader(sessions, Tails(sessions), sessions.apply)
    names = SessionNames(home.spool, SYSTEM, sessions.live_session, lambda: None)
    hearing: HookReader = Hearing(KERNEL, home, sessions, names, record, reader, lambda: None)
    drafts: Drafts = sessions

    async def consume(name: str, *, start: int = 0) -> None:
        events = home.spool / (name + spool.EVENTS)
        lines = [line for line in events.read_bytes().splitlines() if line.strip()]
        for line in lines[start:]:
            event = spool.parse_record(home.spool, line)
            assert isinstance(event, spool.Heard)
            await hearing.live(event, events.stat().st_mtime)

    await consume("Shop")
    await consume("Billing")
    target = SessionId("Shop")
    assert sessions.live_session(SessionId("Billing")) is not None
    question = Staged(PromptText("How do I run the tests? Don't run them."), ())
    corrected = Staged(PromptText("How do I run just the unit tests? Don't run them."), ())
    _ = await drafts.draft(StageDraft(target, question, DraftName("Shop", frozenset({"Shop"}))))
    _ = await drafts.draft(AmendDraft(target, corrected))
    with unit("session.action", record, begun(SYSTEM)):
        review = Reviewed(sessions.pending_drafts[target], SYSTEM.uuid(), "Shop")
        result = await drafts.draft(SendDraft(target, review))
    assert isinstance(result, Typed), result
    _ = until(controller, b"READY")
    assert (shop / "received").read_bytes() == b"\x1b[200~ " + corrected.text.encode() + b"\x1b[201~\r"
    assert not (billing / "received").exists()
    await consume("Shop", start=1)
    await consume("Billing", start=1)
    assert [(s.session, s.words) for s in submitted] == [(target, corrected.text)]


def send(target: Fritter, session: str, message: str, *, refuse: str = "") -> None:
    try:
        terminals = found_in(SpawnedChildren(SYSTEM, lambda _: None), {})
        task: Coroutine[object, object, None] = type_into(
            terminals,
            FritterSockets(guard=SYSTEM),
            Type(SessionId(session), target, Text(PromptText(message))),
        )
        asyncio.run(task)
    except Untyped as error:
        if not refuse or refuse not in str(error):
            raise
        return
    assert not refuse, refuse


@contextmanager
def window(login: terminal.Login, project: Path, separate: Path | None) -> Generator[tuple[int, Fritter]]:
    project.mkdir()
    env = {**login.environment, "CFFIXED_USER_HOME": str(login.account)}
    start = f"cd {shlex.quote(str(project))} && command -v claude && hands recall && exec claude"
    controller, tty = os.openpty()
    termios.tcsetwinsize(tty, (30, 100))
    command = start
    if separate:
        history = shlex.quote(str(login.home.commands / "hands"))
        command = f"cd {shlex.quote(str(project))} && {history} recall && exec {shlex.quote(str(separate))}"
    with subprocess.Popen(
        [login.shell, "-ilc", command], stdin=tty, stdout=tty, stderr=tty, env=env, cwd=login.account
    ) as process:
        os.close(tty)
        try:
            greeting = b""
            if project.name == "Shop Project":
                for answer in (b"login\r", b"\x1b[A\r"):
                    greeting += until(controller, b"CHOOSE")
                    _ = os.write(controller, answer)
            greeting += until(controller, b"READY")
            if not separate:
                assert str(login.home.commands / "claude").encode() in greeting, greeting
            assert b"app recording" in greeting, greeting
            assert b"development recording" not in greeting, greeting
            yield controller, receiver(login.home, project.name.split()[0])
            _ = os.write(controller, b"\x04")
            assert process.wait(timeout=10) == 0
        finally:
            os.close(controller)
            if process.poll() is None:
                process.kill()


def existing_pane(login: terminal.Login, program: Path) -> None:
    project = login.account / "Pane"
    project.mkdir()
    server = login.account / "tmux"
    env = {**login.environment, "CFFIXED_USER_HOME": str(login.account)}

    def tmux(*args: str) -> None:
        _ = subprocess.run([program, "-S", server, *args], cwd=project, env=env, timeout=15, check=True)

    tmux("new-session", "-d", "-s", "controlled", "-x", "100", "-y", "30", login.shell, "-il")
    try:
        tmux("send-keys", "exec claude", "Enter")
        tmux("wait-for", "prompt")
        send(receiver(login.home, "Pane"), "Pane", "pane only")
        tmux("wait-for", "received")
        assert (project / "received").read_bytes() == b"\x1b[200~ pane only\x1b[201~\r"
        print("The existing pane received one guarded paste through its own wrapper.", flush=True)
    finally:
        tmux("kill-server")


def check(root: Path, shell: str, *, developer: bool) -> None:
    old = Home(root / ".hands")
    development = [sys.executable, "-IB", "-c", "from hands.daemon.cli import entry; raise SystemExit(entry())"]
    original: tuple[bytes, bytes] | None = None
    if developer:
        _ = wrapper.install(old)
        helper = old.bin / "hands"
        _ = helper.write_text(f'#!/bin/sh\nexec {shlex.join(development)} "$@"\n')
        helper.chmod(0o700)
        original = (old.shim.read_bytes(), old.fritter.read_bytes())
    home = desktop.application_home(root)
    for location, message in [(home, "app recording"), (old, "development recording")]:
        AuditLog(location.audit, SYSTEM.wall).record(Transcribed(message))
    login = terminal.Login.of({"HOME": str(root), "SHELL": shell, "LANG": "en_US.UTF-8"}, home)
    login.command.parent.mkdir(parents=True)
    _ = login.command.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, "-IB", "-c", PROGRAM])} "$@"\n')
    login.command.chmod(0o700)
    catalog = Catalog.bundled(home, Path(sys.prefix).parents[1] / "MacOS/Hands")
    catalog.publish()
    profile = login.profile(str(root))
    tmux = Path(sys.prefix) / "bin/tmux-server"
    path = (str(old.bin) + ":" if developer else "") + str(login.command.parent) + ":/usr/bin:/bin"
    original_login = (
        f"export PATH={shlex.quote(path)} TEST_HOOK={shlex.quote(str(catalog.folder / hookconfig.HOOK_SCRIPT))}\n"
        f"export TEST_TMUX={shlex.quote(str(tmux))} CLAUDE_CONFIG_DIR={shlex.quote(str(root))}\n"
    )
    _ = profile.write_text(original_login)
    children = SpawnedChildren(SYSTEM, lambda _: None)
    found = terminal.resolve(login, children)
    assert found.separate(home) == developer
    assert found.real == login.command
    if shell == "/bin/bash":
        probe_with_eof(login, found)
    pair = Pair(catalog)
    bypass = subprocess.run(
        [catalog.app, "hands", "install-fritter"],
        cwd=root,
        env={**login.environment, "CFFIXED_USER_HOME": str(root)},
        capture_output=True,
        timeout=20,
    )
    assert bypass.returncode == 1
    assert b"setup" in bypass.stderr
    if developer:
        # Match the consented setup step. Opening another window uses the existing commands.
        pair.install()
        separate = pair.project
    else:
        separate = None
        pair.connect(login, profile)
        pair.connect(login, profile)
        assert pair.selected(terminal.resolve(login, children))
        assert profile.read_bytes() == original_login.encode() + pair.entry
    shop = root / "Shop Project"
    billing = root / "Billing"
    with window(login, shop, separate) as (first, selected), window(login, billing, separate) as (second, other):
        assert selected.socket != other.socket
        send(Fritter(selected.socket, other.pid), "Shop", "wrong", refuse="request is for")
        os.mkfifo(shop / "release")
        send(selected, "Billing", "wrong session", refuse="conversation")
        # Replace a damaged pair while both old wrappers are alive. Verify delivery through their
        # original sockets and recall through the newly published commands.
        home.fritter.unlink()
        pair.install()
        assert pair.current()
        draft: Coroutine[object, object, None] = send_reviewed(home, first, shop, billing)
        asyncio.run(draft)
        send(selected, "Shop", "wrong foreground", refuse="keyboard")
        _ = (shop / "release").write_bytes(b"go")
        _ = until(first, b"RETURNED")
        _ = Typist(selected.socket, selected.pid, session="Shop").screen()
        _ = os.write(second, b"p")
        _ = until(second, b"HELD")
        send(other, "Billing", "stale", refuse="Finish")
        _ = os.write(second, b"a")
        _ = until(second, b"READY")
        send(other, "Billing", "occupied", refuse="Finish")
        _ = os.write(second, b"rent\r")
        _ = until(second, b"READY")
        assert (billing / "received").read_bytes() == b"parent\r"
        send(other, "Billing", "billing only")
        _ = until(second, b"READY")
        assert (billing / "received").read_bytes() == b"\x1b[200~ billing only\x1b[201~\r"
        send(other, "Billing", "one\ntwo\nthree\ncafé")
        _ = until(second, b"READY")
        send(other, "Billing", "after multiline")
        _ = until(second, b"READY")
        assert (billing / "received").read_bytes() == b"\x1b[200~ after multiline\x1b[201~\r"
    # [LAW:verifiable-goals] Read each history through its own command after both sessions exit.
    env = {**login.environment, "CFFIXED_USER_HOME": str(root)}
    command = [shell, "-ilc", "hands recall"]
    development_history = subprocess.check_output(
        command if developer else [*development, "recall"], env=env, cwd=root, timeout=20
    )
    assert b"development recording" in development_history
    assert b"app recording" not in development_history
    assert b"unit tests" not in development_history
    app_history = subprocess.check_output(
        [shell, "-ilc", f"{shlex.quote(str(home.commands / 'hands'))} recall"] if separate else command,
        env=env,
        cwd=root,
        timeout=20,
    ).decode()
    assert "app recording" in app_history
    assert "development recording" not in app_history
    assert app_history.count("  sent to Shop — How do I run just the unit tests? Don't run them.") == 1, app_history
    if developer:
        assert (old.shim.read_bytes(), old.fritter.read_bytes()) == original
        assert profile.read_text() == original_login
        assert terminal.resolve(login, children) == found
    else:
        if shell == "/bin/zsh":
            existing_pane(login, tmux)
        script = 'cd "$HOME/Shop Project" && printf piped | claude -p "two words"'
        piped = subprocess.run([shell, "-ilc", script], env=login.environment, cwd=root, capture_output=True)
        assert piped.returncode == 23
        assert b'["Shop Project", ["-p", "two words"], "piped"]' in piped.stdout
        _ = profile.write_bytes(profile.read_bytes() + b"export LATER=kept\n")
        pair.remove(login, profile)
        assert profile.read_text() == original_login + "export LATER=kept\n"
        assert terminal.resolve(login, children) == found
    print(
        f"{shell}, developer={developer} verified corrected Shop receipt and hook, both receivers, recall, held redraw, foreground and switchback.",
        flush=True,
    )


if __name__ == "__main__":
    for shell, existing in [("/bin/zsh", False), ("/bin/bash", False), ("/bin/zsh", True)]:
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            check(Path(directory).resolve(), shell, developer=existing)
