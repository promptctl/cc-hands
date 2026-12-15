"""Typing into a session through fritter's socket: what is sent, and how refusals arrive."""

import asyncio
import json
import re
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from faketerminals import FakeFritters, FakeTerminals

from hands.core.effects import Command, Fritter, Input, Key, Text, Type
from hands.core.session import CommandName, Membership, PromptText, SessionId
from hands.core.tmux import Pane
from hands.daemon import readiness
from hands.sessions.terminals import Fritters, Unconfirmed, Untyped, type_into
from hands.sessions.typing import FritterSockets, Typist
from hands.virtualclock import VirtualClock

SID = SessionId("0f1e2d3c-aaaa-bbbb-cccc-000000000001")


@pytest.fixture
def short_dir() -> Iterator[Path]:
    # A unix socket path is capped near 104 bytes on macOS, so not under pytest's tmp_path.
    root = Path(tempfile.mkdtemp(prefix="fritter-"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


class FakeFritter:
    """A socket that answers one request the way fritter would, and remembers what it was asked."""

    def __init__(self, path: Path, answer: bytes) -> None:
        self.asked: bytes | None = None
        self._answer = answer
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(path))
        self._listener.listen(1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            connection, _ = self._listener.accept()
        except OSError:
            return
        with connection:
            self.asked = connection.recv(65536)
            connection.sendall(self._answer)

    def close(self) -> None:
        self._listener.close()
        self._thread.join(timeout=2)


def typist(path: Path) -> Typist:
    return Typist(path, pid=4242)


def asked(path: Path, answer: bytes, send: Callable[[Typist], None]) -> dict[str, object]:
    """What a fake fritter answering `answer` was asked when `send` ran against it."""
    fritter = FakeFritter(path, answer)
    try:
        send(typist(path))
    finally:
        fritter.close()
    assert fritter.asked is not None
    return json.loads(fritter.asked)


@pytest.mark.outside
def test_text_reaches_fritter_as_text_for_the_process_it_wrapped(short_dir: Path) -> None:
    # A newline is text: fritter pastes it, so only the chord fritter adds behind it sends the message.
    sent = asked(short_dir / "f.sock", b'{"ok":true}\n', lambda t: t.type(PromptText("first\nsecond"), "ctrl_q"))
    assert sent == {"pid": 4242, "kind": "text", "text": "first\nsecond", "submit": "ctrl_q"}


@pytest.mark.outside
def test_a_type_effect_is_typed_behind_a_space(short_dir: Path) -> None:
    path = short_dir / "f.sock"
    fritter = FakeFritter(path, b'{"ok":true}\n')
    try:
        asyncio.run(FritterSockets().type(Fritter(path, pid=4242), Text(PromptText("/compact now"))))
    finally:
        fritter.close()
    assert fritter.asked is not None
    # A wrapped session runs on Claude Code's own keybindings, so Return sends it.
    assert json.loads(fritter.asked) == {"pid": 4242, "kind": "text", "text": " /compact now", "submit": "enter"}


@pytest.mark.outside
@pytest.mark.parametrize(
    ("input", "sent"),
    [
        (
            Command(CommandName("model"), PromptText("opus")),
            {"pid": 4242, "kind": "command", "command": "/model", "text": "opus"},
        ),
        (Command(CommandName("clear"), None), {"pid": 4242, "kind": "command", "command": "/clear", "text": ""}),
        (Key("escape"), {"pid": 4242, "kind": "key", "key": "escape"}),
    ],
)
def test_a_command_is_typed_as_itself_and_a_key_is_pressed(
    input: Input, sent: dict[str, object], short_dir: Path
) -> None:
    path = short_dir / "f.sock"
    assert (
        asked(path, b'{"ok":true}\n', lambda _: asyncio.run(FritterSockets().type(Fritter(path, pid=4242), input)))
        == sent
    )


@pytest.mark.outside
def test_a_named_key_is_sent_as_a_key_and_never_as_text(short_dir: Path) -> None:
    assert asked(short_dir / "f.sock", b'{"ok":true}\n', lambda t: t.press("escape")) == {
        "pid": 4242,
        "kind": "key",
        "key": "escape",
    }


@pytest.mark.outside
def test_a_no_is_raised_as_untyped_with_what_fritter_said(short_dir: Path) -> None:
    with pytest.raises(Untyped, match="no key named f13"):
        asked(
            short_dir / "f.sock",
            b'{"ok":false,"reason":"no key named f13"}\n',
            lambda t: t.type(PromptText("hello"), "enter"),
        )


@pytest.mark.outside
@pytest.mark.parametrize(
    ("answer", "says"),
    [
        (b'{"ok":false,"unconfirmed":true,"reason":"partial write"}\n', "partial write"),
        (b'{"ok":"sure"}\n', "answered {'ok': 'sure'}, which says neither"),
        (b"not json\n", "answered b'not json\\n', which says neither"),
        (b"", "hung up without saying whether it did"),
    ],
)
def test_anything_but_a_yes_or_a_no_is_raised_as_maybe_typed_with_what_fritter_said(
    short_dir: Path, answer: bytes, says: str
) -> None:
    # fritter had the request: whatever it said after, it may have typed it.
    with pytest.raises(Unconfirmed, match=re.escape(says)):
        asked(short_dir / "f.sock", answer, lambda t: t.type(PromptText("hello"), "enter"))


def test_a_socket_nobody_is_listening_on_says_so(short_dir: Path) -> None:
    # The common case: the session's process ended and took its fritter with it.
    path = short_dir / "gone.sock"
    with pytest.raises(Untyped, match=re.escape(str(path))):
        typist(path).type(PromptText("hello"), "enter")


class MuteFritter:
    """A fritter that takes the request and then says nothing."""

    def __init__(self, path: Path, hold: float) -> None:
        self._hold = hold
        self.asked: bytes | None = None
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(path))
        self._listener.listen(1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            connection, _ = self._listener.accept()
        except OSError:
            return
        with connection:
            self.asked = connection.recv(65536)
            time.sleep(self._hold)

    def close(self) -> None:
        self._listener.close()
        self._thread.join(timeout=8)


@pytest.mark.outside
def test_a_fritter_that_never_answers_does_not_hold_the_daemon(short_dir: Path) -> None:
    path = short_dir / "mute.sock"
    fritter = MuteFritter(path, hold=3.0)
    try:
        with pytest.raises(Unconfirmed, match="never said whether it did: timed out"):
            Typist(path, pid=4242, answer=0.3).type(PromptText("hello"), "enter")
    finally:
        fritter.close()


async def test_the_writer_receives_the_intended_conversation_as_well_as_the_process() -> None:
    recipient = Fritter(Path("/live"), 4242)
    fritters = FakeFritters({recipient.socket: recipient.pid})
    typed = Type(SID, recipient, Text(PromptText("hello")))
    await type_into(FakeTerminals(), fritters, typed, require_wrapper=True)
    assert fritters.recipients == [SID]


async def test_an_unwrapped_pane_never_substitutes_for_a_guarded_keyboard() -> None:
    typed = Type(SID, Pane(Path("/tmux"), "%2", "shop", 1), Text(PromptText("keep this draft")))
    with pytest.raises(Untyped, match="new terminal"):
        await type_into(FakeTerminals(), FakeFritters(), typed, require_wrapper=True)
    installed: Fritters = FritterSockets(guard=VirtualClock())
    with pytest.raises(Untyped, match="new terminal"):
        _ = await installed.prepare(typed)


@pytest.mark.parametrize("screen", ["────\n❯\u00a0private\n────", "────\n!\u00a0\n────", "❯ Yes"])
def test_no_typing_into_a_draft_shell_or_dialog_and_no_screen_in_the_refusal(
    screen: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reply(self: Typist, request: dict[str, object]) -> object:
        assert request == {"pid": 4242, "kind": "screen", "session": ""}
        return {"ok": True, "screen": screen, "token": "seen"}

    monkeypatch.setattr(Typist, "_exchange", reply)
    with pytest.raises(Untyped) as error:
        _ = typist(Path("/socket")).screen()
    assert "private" not in str(error.value)


@pytest.mark.outside
def test_read_only_probe_distinguishes_old_and_connected_helpers_at_the_same_address(short_dir: Path) -> None:
    address = short_dir / "helper.sock"
    request = {"pid": 4242, "kind": "screen", "session": SID}

    def old(client: Typist) -> None:
        with pytest.raises(Untyped, match="Start claude in a new window"):
            _ = replace(client, session=SID).screen()

    def ready(client: Typist) -> None:
        box, token = replace(client, session=SID).screen()
        assert not box.drafted
        assert token == "visible"

    rejected = {"ok": False, "reason": 'no request kind named "screen"'}
    assert asked(address, (json.dumps(rejected) + "\n").encode(), old) == request
    address.unlink(missing_ok=True)
    rule = "─" * 40
    answer = {"ok": True, "screen": f"{rule}\n❯\u00a0\n{rule}\n  ? for shortcuts", "token": "visible"}
    assert asked(address, (json.dumps(answer) + "\n").encode(), ready) == request


@pytest.mark.outside
def test_a_draft_requires_the_hook_receipt_on_its_own_socket(short_dir: Path) -> None:
    def submit(client: Typist) -> None:
        replace(client, session=SID).guarded(Text(PromptText("Do not execute.")), "frame", draft=True)

    sent = asked(short_dir / "taken", b'{"ok":true,"accepted":true}\n', submit)
    assert sent == {
        "kind": "guarded_draft",
        "session": SID,
        "pid": 4242,
        "text": " Do not execute.",
        "submit": "enter",
        "token": "frame",
    }
    with pytest.raises(Unconfirmed, match="did not confirm"):
        asked(short_dir / "bytes", b'{"ok":true}\n', submit)
    with pytest.raises(Unconfirmed, match="hung up"):
        asked(short_dir / "lost", b"", submit)
    with pytest.raises(Untyped, match="occupied"):
        asked(short_dir / "held", b'{"ok":false,"reason":"occupied"}\n', submit)


@pytest.mark.outside
def test_setup_rechecks_one_session_without_sending_input(short_dir: Path) -> None:
    address = short_dir / "check.sock"
    member = Membership(SID, 4242, Path("/project"), Path("/transcript"), address)
    request = {"pid": 4242, "kind": "screen", "session": SID}
    sockets = FritterSockets(answer=0.5)
    assert "lost" in readiness.prompt(member, sockets.inspect).detail

    def check(answer: dict[str, object], expected: str) -> None:
        def inspect(_client: Typist) -> None:
            finding = readiness.prompt(member, sockets.inspect)
            assert expected in finding.said
            assert "private" not in finding.said

        address.unlink(missing_ok=True)
        assert asked(address, (json.dumps(answer) + "\n").encode(), inspect) == request

    check({"ok": False, "reason": 'no request kind named "screen"'}, "older")
    check({"ok": False, "reason": "Finish the current input in Terminal. private"}, "unfinished keyboard")
    check({"ok": False, "reason": "private reason"}, "Can’t verify")
    rule = "─" * 40
    check({"ok": True, "screen": f"{rule}\n❯\u00a0private\n{rule}\n  ? for shortcuts", "token": "seen"}, "Finish")
    check({"ok": True, "screen": f"{rule}\n❯\u00a0\n{rule}\n  ? for shortcuts", "token": "seen"}, "available")
