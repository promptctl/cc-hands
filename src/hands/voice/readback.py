"""What the user hears about a draft, a command, or an interrupt, built from what happened to it, never from the model repeating itself.

A draft is read back so the user can check what will be typed before it is, so its text and resolutions are
`verbalized` rather than left to the speaker's filter, which says a path as its file name and would have the user
confirm "fix auth" for `src/auth.py` and `lib/auth.py` alike.
"""

import re
from collections.abc import Iterable, Mapping

from hands.core import session
from hands.core.drafts import (
    DestinationUnavailable,
    DifferentDraft,
    DraftAmended,
    DraftDiscarded,
    DraftKept,
    DraftOutcome,
    DraftStaged,
    NothingStaged,
    Queued,
)
from hands.core.effects import Command, Key, MaybeTyped, NotTyped, Text, Typed
from hands.core.keyboard import InBackground, KeyboardOutcome, NothingRunning
from hands.core.reach import AtItsDialog, SessionEnded, UnknownSession, Unwrapped
from hands.core.session import Known, Mode, PermissionMode, Resolution, SessionId, Staged, UnknownMode
from hands.core.spoken import counted, verbalized
from hands.core.tmux import Behind, NotInTmux, PaneUnread
from hands.sessions.codex import is_chat
from hands.sessions.registry import Listing, Sessions

_WORDS = re.compile(r"[^\s]+|\n")


def draft_reading(draft: Staged, name: str) -> str:
    return f"Draft for {name}{_reading(draft.resolutions)}: {_said(draft.text)}"


def readback(outcome: DraftOutcome, name: str) -> str:
    """One spoken reply for the outcome; `name` is how the user knows the session."""
    match outcome:
        case DifferentDraft():
            return f"Nothing was sent. Ask me to read the current draft for {name} again."
        case DraftStaged(draft=draft, replaced=None):
            return draft_reading(draft, name)
        case DraftStaged(draft=draft):
            return f"New draft for {name}, replacing the last one{_reading(draft.resolutions)}: {_said(draft.text)}"
        case DraftAmended(before=before, after=after):
            added = [resolution for resolution in after.resolutions if resolution not in before.resolutions]
            return f"New draft for {name}{_reading(added)}: {_said(after.text)}"
        case DraftDiscarded():
            return f"Discarded the draft for {name}."
        case UnknownSession(session=session):
            return f"There is no session {session}."
        case NothingStaged():
            return f"There is no draft for {name}."
        case SessionEnded():
            return f"{name} has ended, so its draft cannot be staged, changed, or sent."
        case DestinationUnavailable():
            return f"I couldn’t check {name}. Your draft is saved. Ask me to read it again before sending."
        case Queued():
            return f"Queued the draft for {name}."
        case Typed():
            return f"Sent the draft to {name}."
        case DraftKept(reason=reason):
            return f"The draft for {name} was not sent: {reason}. Your draft is still staged."
        case NotTyped(input=Text(prompt=text), reason=reason):
            return f"The draft for {name} was not sent, and is no longer staged: {reason}. It said: {_said(text)}"
        case MaybeTyped(session=id) if is_chat(id):
            return f"I couldn't confirm the draft for {name}. Check that chat in Codex before sending again."
        case MaybeTyped():
            return f"I couldn't confirm the draft for {name}. Check that terminal before sending again. It may already be there."
        case Unwrapped() as unwrapped:
            return f"{_unreachable(unwrapped, name)} The draft is still staged."
        case AtItsDialog():
            return (
                f"{name} is waiting at a dialog, which would take the draft as its answer. The draft is still staged."
            )


def keyboard_readback(outcome: KeyboardOutcome, name: str) -> str:
    """One spoken reply for what came of a command or an interrupt; `name` is how the user knows the session."""
    match outcome:
        case Typed(input=input):
            return f"Typed {_spoken_input(input)} into {name}."
        case NotTyped(input=input, reason=reason):
            return f"{_spoken_input(input)} was not typed into {name}: {reason}."
        case MaybeTyped(input=input, reason=reason):
            return (
                f"{_spoken_input(input)} may have been typed into {name}: {reason}. Read {name} before typing it again."
            )
        case NothingRunning():
            return f"{name} is at its prompt, so there is nothing to interrupt."
        case InBackground(subagents=subagents):
            return f"{name} is at its prompt, so there is nothing to interrupt. It has {counted(subagents, 'subagent')} working in the background, which Escape does not stop, so nothing was typed."
        case UnknownSession(session=session):
            return f"There is no session {session}."
        case SessionEnded():
            return f"{name} has ended."
        case Unwrapped() as unwrapped:
            return _unreachable(unwrapped, name)
        case AtItsDialog():
            return f"{name} is waiting at a dialog, which would take the command as its answer. Nothing was sent."


def _unreachable(unwrapped: Unwrapped, name: str) -> str:
    match unwrapped.pane:
        case Behind(pane=pane):
            return f"{name} was not started under fritter, and another program has the keyboard of its tmux pane {pane.id}, so hands cannot type into it: it is stopped, runs inside another program such as an editor or ssh, or was started from inside another session."
        case NotInTmux():
            return f"{name} is visible, but Hands can’t type there. Open a new terminal connected to Hands and run claude in that project."
        case PaneUnread(reason=reason):
            return f"{name} was not started under fritter, and which tmux pane it runs in could not be read, so hands cannot type into it: {reason}."


def _spoken_input(input: Command | Key) -> str:
    match input:
        case Command():
            return input.typed
        case Key(key=key):
            return key.replace("_", " ").capitalize()


def identifier(listing: Listing[Known]) -> str:
    """A listed session as it is spoken and addressed."""
    return session.identifier(listing.session.membership.cwd, listing.name)


# Each mode as the footer of a session's own screen names it, so what is heard is what the user would read there:
# The footer shows the default mode as "manual mode on".
_MODES: Mapping[PermissionMode, str] = {
    "default": "manual mode",
    "acceptEdits": "accept edits mode",
    "plan": "plan mode",
    "auto": "auto mode",
    "dontAsk": "don't ask mode",
    "bypassPermissions": "bypass permissions mode",
}


def spoken_mode(mode: Mode) -> str:
    match mode:
        case UnknownMode(name=name):
            return f"a mode hands does not know, named {name}"
        case known:
            return _MODES[known]


def spoken_name(sessions: Sessions, session: SessionId) -> str:
    """How the user knows a session: its identifier, or its id when the registry has never heard of it."""
    if chat := sessions.chats.get(session):
        return chat.chat.label
    listing = sessions.listing(session)
    return session if listing is None else identifier(listing)


def _reading(resolutions: Iterable[Resolution]) -> str:
    return "".join(f", reading '{resolution.heard}' as {verbalized(resolution.meant)}" for resolution in resolutions)


def _said(text: str) -> str:
    """A draft as it is read back: its words `verbalized`, its line breaks as words, so the speaker's filter finds no
    list, quote or heading in it to say instead of what will be typed."""
    return _spoken(_WORDS.findall(text))


def _spoken(words: list[str]) -> str:
    return " ".join("a line break" if word == "\n" else verbalized(word) for word in words)
