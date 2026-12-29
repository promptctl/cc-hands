"""Typing into a session through the fritter that wrapped it: the one real adapter of
`hands.sessions.terminals.Fritters`.

fritter runs a session's `claude` on a pseudo-terminal and listens on a unix socket
beside it; text asked for there is typed into that session's input and sent with Return,
as someone at the keyboard would. This is the client side of that socket. The other half
of hands' dependence on fritter is the name `FRITTER_SOCKET`, which the plugin's hook
script spools out of a wrapped session's environment (hands.sessions.hookconfig.script).

It decides nothing about *what* to type. Whether a draft is ready, whether a session can
be sent to, and whether a leading slash is escaped are all settled in the core before anything
reaches here `[LAW:single-enforcer]`.
"""

import json
import socket
from asyncio import to_thread
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from hands.clock import Clock
from hands.core.effects import Command, Fritter, Input, Key, Text, Type
from hands.core.screen import Box, typable
from hands.core.session import Keystroke, PromptText, Submit
from hands.sessions.payload import Payload, Rejected
from hands.sessions.terminals import OrdinaryFritter, PromptStatus, SubmitPrompt, Unconfirmed, Untyped

# A draft also allows the helper five seconds to hear UserPromptSubmit after the write.
ANSWER_TIMEOUT = 5.0


class Editing(Untyped):
    """The keyboard or a visible draft has the input."""


@dataclass(frozen=True)
class Typist:
    """A session fritter wrapped: where its socket is, and the process fritter wrapped. Which session that process is in
    is the process's to change, by a /clear or a /resume, so a typist names none."""

    socket: Path
    # fritter types only into the process it wrapped, and its address is inherited, so a
    # session started from inside a wrapped one carries its parent's. Every request names this.
    pid: int
    # How long fritter has to answer each ask.
    answer: float = ANSWER_TIMEOUT
    session: str = ""

    def type(self, text: PromptText, submit: Submit) -> None:
        """Type text into the session's input and press `submit`, the chord that sends it: Return at Claude Code's
        defaults, the brain's own chord for the brain (`hands.brain.process.SUBMIT`)."""
        self._ask({"pid": self.pid, "kind": "text", "text": str(text), "submit": submit})

    def command(self, command: Command) -> None:
        """Type a slash command into the session's input and press Return: the command as keys, and its arguments
        pasted behind it, so a long paste Claude Code folds into a placeholder cannot fold the command in with it."""
        self._ask(
            {
                "pid": self.pid,
                "kind": "command",
                "command": command.word,
                "text": "" if command.args is None else str(command.args),
            }
        )

    def press(self, key: Keystroke) -> None:
        """Press one named chord."""
        self._ask({"pid": self.pid, "kind": "key", "key": key})

    def pasting(self) -> None:
        """Returns if the session has turned bracketed paste on, which Claude Code does once its input is up, and raises
        Untyped saying why if it has not. Types nothing."""
        self._ask({"pid": self.pid, "kind": "pasting"})

    def _exchange(self, request: dict[str, object]) -> object:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.answer)
            try:
                connection.connect(str(self.socket))
                # fritter acts on a whole line: one cut short before its newline is never typed.
                connection.sendall(json.dumps(request).encode() + b"\n")
            except OSError as error:
                raise Untyped(f"cannot talk to the fritter wrapping {self.pid} at {self.socket}: {error}") from error
            try:
                said = connection.makefile("rb").readline()
            except OSError as error:
                # [LAW:no-silent-failure] fritter has the request, and may have typed it before its answer was lost.
                raise Unconfirmed(
                    f"the fritter wrapping {self.pid} at {self.socket} was asked to type and never said whether it did: {error}"
                ) from error
        return _answer(said)

    def screen(self) -> tuple[Box, str]:
        # A lost response to a read is a definite refusal. No typing request has been made.
        try:
            reply = Payload.of(
                self._exchange({"pid": self.pid, "kind": "screen", "session": self.session}), "Terminal response"
            )
            if not reply.flag("ok"):
                reason = reply.text("reason")
                if "no request kind" in reason:
                    raise OrdinaryFritter("Fritter does not report the screen.")
                if reason.startswith("Finish the current input in Terminal."):
                    raise Editing(reason)
                raise Untyped(reason)
            box = typable(reply.text("screen"))
            token = reply.text("token")
        except (Rejected, Unconfirmed) as error:
            raise Untyped("Can’t read the terminal. Check Claude Code before trying again.") from error
        if not isinstance(box, Box) or not token:
            raise Untyped("Return to the regular Claude Code prompt in Terminal before sending.")
        if box.drafted:
            raise Editing("Finish or save what you’re typing in Terminal first.")
        return box, token

    def guarded(self, input: Input, token: str, *, draft: bool = False) -> None:
        # Old helpers ignore unknown fields, so a guarded write has its own request kind.
        match input:
            case Key(key=key):
                self._ask({"pid": self.pid, "kind": "guarded_key", "session": self.session, "key": key})
            case Text() as text:
                self._ask(
                    {
                        "pid": self.pid,
                        "kind": "guarded_draft" if draft else "guarded_text",
                        "session": self.session,
                        "text": text.typed,
                        "submit": "enter",
                        "token": token,
                    }
                )
            case Command() as command:
                self._ask(
                    {
                        "pid": self.pid,
                        "kind": "guarded_command",
                        "session": self.session,
                        "command": command.word,
                        "text": command.args or "",
                        "token": token,
                    }
                )

    def _ask(self, request: dict[str, object]) -> None:
        reply = self._exchange(request)
        if reply == b"":
            raise Unconfirmed(
                f"the fritter wrapping {self.pid} at {self.socket} was asked to type and hung up without saying whether it did"
            )
        if isinstance(reply, dict):
            fields = cast(dict[str, object], reply)
            reason = fields.get("reason")
            if fields.get("unconfirmed") is True:
                raise Unconfirmed(reason if isinstance(reason, str) else "No terminal confirmation.")
            if fields.get("ok") is True:
                if request["kind"] == "guarded_draft" and fields.get("accepted") is not True:
                    raise Unconfirmed("The terminal did not confirm that Claude accepted the prompt.")
                return
            if fields.get("ok") is False and isinstance(reason, str):
                if request["kind"] == "guarded_key" and "no request kind" in reason:
                    raise OrdinaryFritter(reason)
                raise Untyped(f"the fritter wrapping {self.pid} did not type: {reason}")
        raise Unconfirmed(
            f"the fritter wrapping {self.pid} at {self.socket} was asked to type and answered {reply!r}, which says neither"
        )


def _answer(said: bytes) -> object:
    """What fritter answered: the JSON it said, or what it said where that is none."""
    try:
        return json.loads(said)
    except ValueError:
        return said


class FritterSockets:
    """The fritters that wrapped sessions, each asked at its control socket and given `answer` seconds to answer."""

    def __init__(self, answer: float = ANSWER_TIMEOUT, *, guard: Clock | None = None) -> None:
        self._answer = answer
        self._guard = guard

    def inspect(self, fritter: Fritter, session: str) -> PromptStatus:
        """One read-only snapshot for project readiness. A screen, token or raw refusal never leaves this adapter."""
        try:
            _ = Typist(fritter.socket, fritter.pid, self._answer, session).screen()
        except OrdinaryFritter:
            return "ordinary"
        except Editing:
            return "editing"
        except Untyped as error:
            if isinstance(error.__cause__, (ConnectionRefusedError, FileNotFoundError)):
                return "lost"
            return "unknown"
        except OSError:
            return "unknown"
        return "available"

    async def type(self, fritter: Fritter, input: Input, *, session: str = "") -> None:
        typist = Typist(fritter.socket, fritter.pid, self._answer, session)
        if self._guard is None:
            await to_thread(_by_fritter, typist, input)
            return
        try:
            token = "" if isinstance(input, Key) else await _settled(typist, self._guard)
            await to_thread(typist.guarded, input, token)
        except OrdinaryFritter:
            # Only an explicit unsupported request means no write took place.
            await to_thread(_by_fritter, typist, input)

    async def prepare(self, effect: Type[Text]) -> SubmitPrompt:
        if not isinstance(effect.writer, Fritter) or self._guard is None:
            raise Untyped("This destination has no guarded Fritter keyboard.")
        typist = Typist(effect.writer.socket, effect.writer.pid, self._answer, effect.session)
        token = await _settled(typist, self._guard)
        sending = Typist(typist.socket, typist.pid, self._answer + 5, typist.session)

        async def submit() -> None:
            await to_thread(sending.guarded, effect.input, token, draft=True)

        return submit


async def _settled(typist: Typist, clock: Clock) -> str:
    before, _ = await to_thread(typist.screen)
    await clock.sleep(0.02)
    after, token = await to_thread(typist.screen)
    if before != after:
        raise Untyped("The input in Terminal changed. Check the prompt before trying again.")
    return token


def _by_fritter(typist: Typist, input: Input) -> None:
    match input:
        case Text() as typed:
            # A wrapped session runs on Claude Code's own keybindings, where Return sends the prompt.
            typist.type(typed.typed, "enter")
        case Command() as command:
            typist.command(command)
        case Key(key=key):
            typist.press(key)
