"""What the brain is told of how the sessions stand, and never what any of them did.

Pointers, not content (docs/architecture.md, 'Push pointers, pull content'): a session's history stays in its
transcript, where read_session pulls it on demand, so what the model is told is the same size after a week of work as
after none. It is told at the tail of every request its turn makes, composed fresh each time, so it reads how the
sessions stand as the request leaves and no stale note piles up in its history.
"""

from collections.abc import Mapping, Sequence

from hands.sessions.focus import Focus, Unreadable, focused
from hands.sessions.home import Home
from hands.sessions.registry import Sessions
from hands.voice.tools import standing


def tail(listed: Sequence[Mapping[str, str]], focus: Focus) -> str:
    """How the sessions stand as a request leaves, in list_sessions' words, and the focus: what hands appends to its
    newest message."""
    if not listed:
        return f"[hands] No Claude Code sessions are running on the hub. {_focus_said(listed, focus)} Mention this only if the user asks."
    desktop = sum(item["mode"] == "Codex Desktop" for item in listed)
    agents = "Claude Code"
    if desktop:
        agents = "Codex Desktop" if desktop == len(listed) else "Claude Code and Codex Desktop"
    return (
        f"[hands] The {agents} sessions running on the hub: {_running(listed)}. {_focus_said(listed, focus)} "
        "That is how they stand as this message is sent. Mention this only if the user asks."
    )


def as_sent(sessions: Sessions, home: Home) -> str:
    """The tail as a request leaves: the sessions and the focus, both read as it is composed."""
    return tail(standing(sessions), focused(home))


def _focus_said(listed: Sequence[Mapping[str, str]], focus: Focus) -> str:
    """The default destination for a new prompt."""
    match focus:
        case None:
            return "No session is focused."
        case Unreadable(reason):
            # [LAW:no-silent-failure] the model is told the focus is unknown, never that there is none.
            return f"Which session is focused cannot be read: {reason}."
        case session:
            match [listing["name"] for listing in listed if listing["id"] == session]:
                case [name]:
                    return f'The focused session for new prompts is "{name}" (id {session}).'
                case _:
                    return f"The focused session (id {session}) is not running now."


def _running(listed: Sequence[Mapping[str, str]]) -> str:
    return "; ".join(
        f'"{session["name"]}" (id {session["id"]}), {session["state"]}'
        + ("" if session["mode"] == "Codex Desktop" else f', permission mode: {session["mode"]}')
        for session in listed
    )
