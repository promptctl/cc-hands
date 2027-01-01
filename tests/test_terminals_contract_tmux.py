"""The terminals contract (terminalscontract.py) held to tmux and fritter through `hands.sessions.tmux.TmuxTerminals`: a tmux
server of the test's own, its socket in a directory of the test's own, its windows running a Python that records what it
reads, and the fritter this checkout carries. Outside: it starts processes and connects to their sockets."""

import asyncio
import fcntl
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Self

import pytest
from doorbell import Watch
from faketerminals import keyed
from terminalscontract import COLUMNS, DRAWN, EXITED, ROWS, VALUE, VARIABLE, Ending, TerminalsContract, TmuxConf

from hands.clock import SYSTEM
from hands.core.effects import Command, DraftTyping, Fritter, Input, Key, Text, Type, Writer
from hands.core.session import CommandName, PromptText, SessionId
from hands.core.tmux import Pane, Unanswered
from hands.sessions.child import SpawnedChildren
from hands.sessions.panes import socket_directory
from hands.sessions.terminals import Opened, Unkept, Unopened, Untyped, type_into
from hands.sessions.tmux import TYPING, TmuxExit, TmuxTerminals, ran_at, says_no_server
from hands.sessions.typing import FritterSockets, Typist

pytestmark = pytest.mark.outside

# How long tmux and fritter have to answer in this world: far past any load, inside the suite's own timeout, which is
# what bounds a wait here (pyproject.toml). The world's stopped ones are given up on at once: they never answer.
PATIENT, AT_ONCE = 60.0, 0.2
# A window's program, given the paths of its stderr, its record and what it reads. Its stderr goes to the first, then it
# draws DRAWN, asks its terminal for bracketed paste, and reads its terminal raw. It records itself in one object moved
# into place whole, once the file it appends every byte it reads to is there: what it was given as VARIABLE, the device of
# its terminal, its pid and its parent's, and the socket in the variable it is given as fritter's, null where unset. A
# SIGUSR1 has it exit with the code it is given.
RECORDER = r"""
import os, sys
os.dup2(os.open(sys.argv[1], os.O_WRONLY | os.O_APPEND), 2)
import json, signal, tty
recorded, read, drawn, variable, fritters, code = sys.argv[2:7] + [int(sys.argv[7])]
signal.signal(signal.SIGUSR1, lambda *_: os._exit(code))
os.write(1, b"\x1b[?2004h" + drawn.replace("\n", "\r\n").encode() + b"\r\n")
tty.setraw(0)
with open(read, "ab", buffering=0) as out:
    with open(recorded + ".part", "w") as part:
        json.dump({"given": os.environ.get(variable), "device": os.fstat(0).st_rdev, "pid": os.getpid(), "parent": os.getppid(), "socket": os.environ.get(fritters)}, part)
    os.rename(recorded + ".part", recorded)
    while chunk := os.read(0, 4096):
        out.write(chunk)
"""


@dataclass(frozen=True)
class Record:
    """What a window's program recorded of itself (RECORDER): what it was given as VARIABLE, None where nothing; the device
    of its terminal; its pid and its parent's; the socket fritter gave it, None outside fritter; and the file it appends
    what it reads to."""

    given: str | None
    device: int
    pid: int
    parent: int
    socket: str | None
    read: Path

    @classmethod
    def of(cls, recorded: Path, read: Path) -> Self:
        """[LAW:parse-dont-validate] What the program appending to `read` recorded at `recorded`: a record lacking any of
        these, or holding one of another kind, fails here, saying what it holds."""
        match json.loads(recorded.read_text()):
            case {
                "given": str() | None as given,
                "device": int(device),
                "pid": int(pid),
                "parent": int(parent),
                "socket": str() | None as socket,
            }:
                return cls(given, device, pid, parent, socket, read)
            case other:
                raise AssertionError(f"the program recording at {recorded} recorded {other!r}")


class Tmux:
    """A tmux server of the world's own, under `root`, a directory reached through a link (/tmp is /private/tmp), started
    by the first window it opens; and the fritter at `fritter`."""

    def __init__(self, root: Path, fritter: Path) -> None:
        self._root = root.resolve()
        self._fritter = fritter
        tmux = shutil.which("tmux")
        assert tmux is not None, "the contract is held to tmux, and no tmux is on the PATH"
        self._tmux = tmux
        # The test's environment, with a server of the world's own: its socket under the root, and the world's config,
        # which tmux reads under this home, in place of the user's; and the terminal a client of it attaches with.
        # Outside tmux.
        self._environment = {**os.environ, "TMUX_TMPDIR": str(root), "HOME": str(root), "TERM": "xterm-256color"}
        # [LAW:no-ambient-temporal-coupling] each server rings for what a wait on it looks at from its start, before any
        # window's program can end it: by hooks, which append to `rings` as a client attaches or detaches or a pane ends,
        # and by each pane's output, piped to a file of its own by the command that makes the pane.
        rings = self._root / "rings"
        self._conf = self._root / ".tmux.conf"
        _ = self._conf.write_text(
            "".join(
                [
                    *(
                        f"set-hook -g {hook} \"run-shell -b 'echo >> {rings}'\"\n"
                        for hook in ("client-attached", "client-detached", "pane-died", "pane-exited")
                    ),
                    *(
                        f"set-hook -g {making} \"pipe-pane 'cat >> {self._root}/#{{pane_id}}.screen'\"\n"
                        for making in ("after-new-session", "after-new-window")
                    ),
                ]
            )
        )
        self.terminals = TmuxTerminals(SpawnedChildren(SYSTEM, lambda _: None), Path(tmux), PATIENT, PATIENT)
        self.fritters = FritterSockets(PATIENT)
        self._names = count()
        # What each window's program recorded, by its pane.
        self._records: dict[str, Record] = {}
        # Each client attached, by the device of its terminal, with the other end of that terminal, held open while it is.
        self._clients: dict[int, tuple[subprocess.Popen[bytes], int]] = {}
        # The server and fritters stopped, to go on once the world closes, and whether the server's socket was made to
        # refuse.
        self._stopped: list[int] = []
        self._refused = False
        # [LAW:no-ambient-temporal-coupling] a wait on tmux, fritter or a window's program is woken by what they do: the kernel
        # rings for each file under the root, and for a process's exit, and tmux by what it writes there. A wait that never
        # ends is ended by the suite's timeout.
        self._watch = Watch(self._root)

    @property
    def socket(self) -> Path:
        # tmux names its socket by the directory's real path.
        return self.directory.resolve() / "default"

    @property
    def environment(self) -> dict[str, str]:
        return self._environment

    @property
    def directory(self) -> Path:
        return socket_directory(self._environment, os.getuid())

    async def window(
        self, session: str, environment: Mapping[str, str] | None = None, *, drawn: str = DRAWN,
    ) -> Opened:
        opened = await self.window_under(session, [], environment or {}, drawn=drawn)
        # Up once tmux shows what its program drew.
        await self.until(lambda: drawn.splitlines()[0] in self._ask("capture-pane", "-p", "-t", opened.pane))
        return opened

    async def made(self, session: str) -> Opened | Unkept | Unopened | Unanswered:
        where, command = self._program([])
        made = await self.terminals.make(session, self._root, command, self._environment, COLUMNS, ROWS)
        if isinstance(made, Opened):
            await self._recorded(made, where)
            await self.until(lambda: DRAWN in self._ask("capture-pane", "-p", "-t", made.pane))
        return made

    def configured(self, conf: TmuxConf) -> None:
        assert not self.socket.exists(), "configured once a server has started"
        with self._conf.open("a") as written:
            for option, on in (
                ("-s exit-unattached", conf.exit_unattached),
                ("-g destroy-unattached", conf.destroy_unattached),
                ("-gw remain-on-exit", conf.remain_on_exit),
            ):
                _ = written.write(f"set-option {option} {'on' if on else 'off'}\n")

    def size(self, window: Opened) -> tuple[int, int]:
        columns, rows = self._ask("display-message", "-p", "-t", window.pane, "#{pane_width} #{pane_height}").split()
        return int(columns), int(rows)

    async def run(self, command: Sequence[str]) -> None:
        ran = await asyncio.to_thread(subprocess.run, command, env=self._environment, capture_output=True, text=True)
        assert ran.returncode == 0, f"{list(command)} exited {ran.returncode}: {ran.stderr.strip()}"

    def given(self, window: Opened) -> str | None:
        return self._records[window.pane].given

    def pid(self, window: Opened) -> int:
        return self._records[window.pane].pid

    def device(self, window: Opened) -> int:
        return self._records[window.pane].device

    async def end(self, window: Opened, ending: Ending) -> None:
        match ending:
            case "killed" | "exited":
                self._ask("set-option", "-p", "-t", window.pane, "remain-on-exit", "on")
                os.kill(self.pid(window), signal.SIGKILL if ending == "killed" else signal.SIGUSR1)
                await self.until(
                    lambda: self._ask("display-message", "-p", "-t", window.pane, "#{pane_dead}").strip() == "1"
                )
            case "closed":
                os.kill(self.pid(window), signal.SIGKILL)
                # Its window closed, or its pane kept dead, as its remain-on-exit has it: which, is for the case to say.
                await self.until(lambda: self._panes().get(window.pane, "1") == "1")

    async def attach(self, window: Opened) -> int:
        self._ask("select-window", "-t", window.pane)
        primary, secondary = os.openpty()
        fcntl.ioctl(secondary, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        client = await asyncio.to_thread(
            _attached,
            [self._tmux, "-S", str(self.socket), "attach-session", "-t", window.pane],
            secondary,
            self._environment,
        )
        device = os.fstat(secondary).st_rdev
        os.close(secondary)
        self._clients[device] = (client, primary)
        await self.until(lambda: len(self._ask("list-clients", "-F", "#{client_tty}").split()) >= len(self._clients))
        return device

    async def detach(self, client: int) -> None:
        attached, primary = self._clients.pop(client)
        attached.kill()
        _ = await asyncio.to_thread(attached.wait)
        os.close(primary)
        await self.until(lambda: len(self._ask("list-clients", "-F", "#{client_tty}").split()) == len(self._clients))

    async def stop(self) -> None:
        server = int(self._ask("display-message", "-p", "#{pid}").strip())
        gone = self._watch.exited(server)
        os.kill(server, signal.SIGKILL)
        await gone

    async def refuse(self) -> None:
        self.socket.chmod(0)
        self._refused = True

    async def wedge(self) -> None:
        server = int(self._ask("display-message", "-p", "#{pid}").strip())
        os.kill(server, signal.SIGSTOP)
        self._stopped.append(server)
        self.terminals = TmuxTerminals(SpawnedChildren(SYSTEM, lambda _: None), Path(self._tmux), AT_ONCE, AT_ONCE)

    async def wrapped(self) -> Fritter:
        at = self._root / f"f{next(self._names)}"
        at.mkdir()
        # Under a shell that waits on it: tmux continues any program of a window's own that stops, so a fritter stopped
        # to stall it is one below the window's (measured with tmux 3.8a).
        wrapper = ["/bin/sh", "-c", '"$@"; exit $?', "sh", str(self._fritter), "--socket-dir", str(at), "--"]
        opened = await self.window_under("fritters", wrapper, {})
        record = self._records[opened.pane]
        # At the address fritter gives what it wraps, which hands reads as its programs do (hands.sessions.hookconfig's script).
        assert record.socket is not None, f"fritter gave pane {opened.pane}'s program no socket"
        fritter = Fritter(Path(record.socket), record.pid)
        await self.until(lambda: _pasting(Typist(fritter.socket, fritter.pid)))
        return fritter

    def _run_by(self, socket: Path) -> Record:
        """The record of the one program the fritter at `socket` runs, as it recorded the socket fritter gave it."""
        (record,) = (record for record in self._records.values() if record.socket == str(socket))
        return record

    def unheard(self) -> Fritter:
        return Fritter(self._root / "gone.sock", 1)

    async def stall(self, fritter: Fritter) -> None:
        # fritter runs the recorder, which names it as its parent.
        stalled = self._run_by(fritter.socket).parent
        os.kill(stalled, signal.SIGSTOP)
        self._stopped.append(stalled)
        self.fritters = FritterSockets(AT_ONCE)

    async def reads(self, writer: Writer, expected: str) -> str:
        match writer:
            case Fritter(socket=socket):
                read = self._run_by(socket).read
            case Pane(id=id):
                read = self._records[id].read
        # Read once as much has arrived as was typed: what it is, whatever it is, is the program's answer.
        await self.until(lambda: len(read.read_bytes()) >= len(expected.encode()))
        return read.read_bytes().decode(errors="replace")

    def close(self) -> None:
        # The server and fritters answer again before the server is killed through its socket.
        for stopped in self._stopped:
            os.kill(stopped, signal.SIGCONT)
        if self._refused:
            self.socket.chmod(0o700)
        for client, primary in self._clients.values():
            client.kill()
            _ = client.wait()
            os.close(primary)
        subprocess.run([self._tmux, "-S", str(self.socket), "kill-server"], capture_output=True)
        self._watch.close()

    async def window_under(
        self, session: str, wrapper: list[str], environment: Mapping[str, str], *, drawn: str = DRAWN,
    ) -> Opened:
        """A window opened in tmux session `session`, its program RECORDER under `wrapper`, in `environment` over the
        world's own, once its program has recorded itself."""
        where, command = self._program(wrapper, drawn)
        opened = await self.terminals.open(
            session, self._root, command, {VARIABLE: VALUE}, {**self._environment, **environment}
        )
        assert isinstance(opened, Opened), opened
        await self._recorded(opened, where)
        return opened

    def _program(self, wrapper: list[str], drawn: str = DRAWN) -> tuple[Path, list[str]]:
        """A directory of its own for a window's program, and the command that runs it there: RECORDER under `wrapper`."""
        where = self._root / f"w{next(self._names)}"
        where.mkdir()
        (where / "err").touch()
        return where, [
            *wrapper,
            sys.executable,
            "-c",
            RECORDER,
            *(str(where / name) for name in ("err", "recorded", "read")),
            drawn,
            VARIABLE,
            # The variable fritter gives what it wraps its socket's address in.
            "FRITTER_SOCKET",
            str(EXITED),
        ]

    async def _recorded(self, opened: Opened, where: Path) -> None:
        """Returns once the program `opened` runs, from `where`, has recorded itself."""
        err, recorded, read = where / "err", where / "recorded", where / "read"
        # [LAW:no-silent-failure] its program's record, or the end of the pane's process before there was one, which is
        # said at once with what the program wrote to its stderr.
        ended = self._watch.exited(opened.pid)
        await self.until(lambda: recorded.exists() or ended.done())
        if not recorded.exists():
            raise AssertionError(
                f"pane {opened.pane}'s program ended without recording itself, its stderr: {err.read_text()!r}"
            )
        self._records[opened.pane] = Record.of(recorded, read)

    def _panes(self) -> dict[str, str]:
        """Whether each pane of the world's server is dead ("1") or not ("0"), by its id: none where no server listens."""
        asked = subprocess.run(
            [self._tmux, "-S", str(self.socket), "list-panes", "-a", "-F", "#{pane_id} #{pane_dead}"],
            capture_output=True,
            text=True,
        )
        if asked.returncode != 0 and says_no_server(asked.stderr.encode()):
            return {}
        # [LAW:no-silent-failure] refused with what tmux said of it.
        assert asked.returncode == 0, f"tmux list-panes exited {asked.returncode}: {asked.stderr.strip()}"
        return dict(line.split() for line in asked.stdout.splitlines())

    def _ask(self, *arguments: str) -> str:
        asked = subprocess.run([self._tmux, "-S", str(self.socket), *arguments], capture_output=True, text=True)
        # [LAW:no-silent-failure] refused with what tmux said of it.
        assert asked.returncode == 0, f"tmux {list(arguments)} exited {asked.returncode}: {asked.stderr.strip()}"
        return asked.stdout

    async def until(self, done: Callable[[], bool]) -> None:
        """Returns once `done` holds, asked again each time the world rings."""
        await self._watch.until(done)


def _attached(command: Sequence[str], terminal: int, environment: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """A tmux client run by `command` on the terminal whose end is `terminal`, in a session of its own."""
    return subprocess.Popen(
        command, stdin=terminal, stdout=terminal, stderr=terminal, env=environment, start_new_session=True
    )


def _pasting(typist: Typist) -> bool:
    try:
        typist.pasting()
    except Untyped:
        return False
    return True


@pytest.fixture
async def world(fritter: Path) -> AsyncIterator[Tmux]:
    # Short, under /tmp by its real path: a unix socket's path is capped near 104 bytes, and tmux names its socket by the
    # directory's real path.
    root = Path(tempfile.mkdtemp(prefix="hc-", dir="/tmp"))
    tmux = Tmux(root, fritter)
    try:
        yield tmux
    finally:
        tmux.close()
        shutil.rmtree(root, ignore_errors=True)


async def test_app_keyboard_reaches_both_ordinary_fritter_and_bare_tmux(world: Tmux) -> None:
    fritter = await world.wrapped()
    opened = await world.window("plain")
    pane = Pane(world.socket, opened.pane, "plain", 0)
    app = FritterSockets(guard=SYSTEM)
    assert app.inspect(fritter, "wrapped") == "ordinary"
    for destination, name in [(fritter, "wrapped"), (pane, "plain")]:
        inputs: list[Input] = [Text(PromptText(name)), Command(CommandName("compact"), None), Key("escape")]
        for action in inputs:
            await type_into(world.terminals, app, Type(SessionId(name), destination, action))
        expected = "".join(keyed(action) for action in inputs)
        assert await world.reads(destination, expected) == expected


async def test_a_draft_uses_the_styled_claude_prompt_before_writing(world: Tmux) -> None:
    busy = await world.window("busy", drawn="───────\n❯\u00a0letting the user finish\n───────")
    occupied = Pane(world.socket, busy.pane, "busy", 0)
    draft = Text(PromptText("run the tests"))
    with pytest.raises(Untyped, match="unfinished input"):
        await type_into(world.terminals, world.fritters, DraftTyping(SessionId("busy"), occupied, draft))
    assert await world.reads(occupied, "") == ""

    ready = await world.window("ready", drawn="───────\n❯\u00a0\x1b[2mAsk Claude\x1b[0m\n───────")
    empty = Pane(world.socket, ready.pane, "ready", 0)
    await type_into(world.terminals, world.fritters, DraftTyping(SessionId("ready"), empty, draft))
    assert await world.reads(empty, keyed(draft)) == keyed(draft)


class TestTmuxTerminals(TerminalsContract):
    pass


async def test_a_window_is_opened_once_its_program_has_recorded_itself_however_late(
    world: Tmux, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    until = world.until
    begun: list[bool] = []

    async def opening_the_gate(done: Callable[[], bool]) -> None:
        # The program starts only once the world waits on its record, and finds none.
        if not begun:
            begun.append(done())
            await asyncio.to_thread(gate.write_text, "\n")
        await until(done)

    monkeypatch.setattr(world, "until", opening_the_gate)
    opened = await world.window_under(
        "late", ["/bin/sh", "-c", 'read _ < "$1" && shift && exec "$@"', "sh", str(gate)], {}
    )
    assert (begun, world.given(opened)) == ([False], VALUE)


async def test_a_window_whose_program_ends_at_once_is_said_naming_its_pane(world: Tmux) -> None:
    # Its session's only window: the server ends with it.
    with pytest.raises(AssertionError, match=r"^pane %\d+'s program ended without recording itself, its stderr: ''$"):
        _ = await world.window_under("ending", ["/bin/sh", "-c", "exit 3"], {})


async def test_a_window_whose_program_fails_before_it_records_itself_is_said_with_its_stderr(world: Tmux) -> None:
    # On no terminal, its program cannot take its terminal raw.
    with pytest.raises(
        AssertionError, match=r"^pane %\d+'s program ended without recording itself, its stderr: .*termios"
    ):
        _ = await world.window_under("failing", ["/bin/sh", "-c", 'exec "$@" < /dev/null', "sh"], {})


async def test_tmux_stops_a_list_at_its_first_failure_having_printed_what_ran_before_it(world: Tmux) -> None:
    # What TmuxTerminals.type tells a typing that failed after a key from one that failed before any by: TYPING printed.
    window = await world.window("play")
    tmux, children = shutil.which("tmux"), SpawnedChildren(SYSTEM, lambda _: None)
    assert tmux is not None
    partway = await ran_at(
        children,
        Path(tmux),
        world.socket,
        [
            ("display-message", "-p", TYPING),
            ("paste-buffer", "-b", "hands-none", "-t", window.pane),
            ("send-keys", "-t", window.pane, "Enter"),
        ],
        PATIENT,
    )
    before = await ran_at(
        children,
        Path(tmux),
        world.socket,
        [("send-keys", "-t", "%999999", "-l", ""), ("display-message", "-p", TYPING)],
        PATIENT,
    )
    match partway, before:
        case TmuxExit(code=failed, out=out, err=err), TmuxExit(code=refused, out=nothing):
            assert (failed != 0, out.splitlines(), b"no buffer hands-none" in err) == (True, [TYPING.encode()], True)
            assert (refused != 0, nothing) == (True, b"")
        case other:
            pytest.fail(f"tmux answered {other}")


async def test_tmux_opens_no_window_where_its_socket_directory_is_one_another_user_could_reach() -> None:
    # [LAW:single-enforcer] tmux's own check, which it makes only where it picks the socket itself, as hands has it do.
    root = Path(tempfile.mkdtemp(prefix="hu-", dir="/tmp"))
    try:
        (shared := root / f"tmux-{os.getuid()}").mkdir()
        shared.chmod(0o777)
        tmux = shutil.which("tmux")
        assert tmux is not None
        match await TmuxTerminals(SpawnedChildren(SYSTEM, lambda _: None), Path(tmux), PATIENT, PATIENT).open(
            "work", root, ("true",), {}, {**os.environ, "TMUX_TMPDIR": str(root)}
        ):
            case Unopened(reason=reason):
                assert "unsafe permissions" in reason
            case other:
                pytest.fail(f"opened as {other}")
    finally:
        shutil.rmtree(root)
