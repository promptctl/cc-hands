"""The Mini Player chooses the same local default for new prompts as focus_session."""

from asyncio import to_thread
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TypedDict

from loguru import logger

from hands.core.session import SessionId
from hands.sessions.codex import is_chat
from hands.sessions.focus import Unreadable, focused
from hands.sessions.home import Home
from hands.sessions.hostregistry import HostRegistry
from hands.sessions.hostreport import HostName
from hands.sessions.overview import Row, overview
from hands.sessions.registry import Sessions
from hands.sessions.reporter import local_standing
from hands.voice.longpoll import version_of
from hands.voice.refocus import NotRunning, move_focus

CLEAR = "focus/none"
CHANGED = "Session changed or closed. Choose again."


class Option(TypedDict):
    action: str
    label: str
    agent: str
    state: str
    selected: bool


class PickerView(TypedDict):
    current: str
    clear: str | None
    options: list[Option]


@dataclass(frozen=True)
class SessionPicker:
    home: Home
    sessions: Sessions
    registry: HostRegistry
    local: HostName

    def _choices(self) -> dict[str, Row]:
        hosts = tuple(host for host in self.registry.snapshot() if host.host == self.local)
        reported = {item.session.id: item.session for host in hosts for item in host.sessions}
        live = local_standing(self.sessions)
        choices: dict[str, Row] = {}
        for row in overview(hosts, include_quiet=True)["sessions"]:
            sid = row["ref"]["session_id"]
            # A restart, rename or exit can reach the registry before the corresponding host report.
            session = live.get(sid)
            if row["stale"] or session is None or not reported[sid].same_choice(session):
                continue
            # [LAW:no-ambient-temporal-coupling] A click names the offered session even if
            # a permission request has since moved a different row to the top.
            key = version_of((row["ref"], row["membership"], row["label"], str(session.cwd), session.generation))
            choices[f"focus/{key}"] = row
        return choices

    def view(self) -> Awaitable[PickerView]:
        async def read() -> PickerView:
            focus = await to_thread(focused, self.home)
            current = "No session selected"
            if isinstance(focus, Unreadable):
                current = "Couldn’t read the selected session"
            elif focus is not None:
                current = "Selected session is no longer available"
            options: list[Option] = []
            for action, row in self._choices().items():
                sid = row["ref"]["session_id"]
                if sid == focus:
                    current = row["label"]
                options.append(Option(
                    action=action, label=row["label"], agent="Codex" if is_chat(sid) else "Claude Code",
                    state=row["state"], selected=sid == focus,
                ))
            return PickerView(current=current, clear=CLEAR if focus is not None else None, options=options)

        return read()

    def choose(self, action: str) -> Awaitable[str | None]:
        async def apply() -> str | None:
            target: SessionId | None = None
            if action != CLEAR:
                row = self._choices().get(action)
                if row is None:
                    return CHANGED
                target = row["ref"]["session_id"]
                if not is_chat(target):
                    await self.sessions.refresh_title(target)
                    if action not in self._choices():
                        return CHANGED
            try:
                await move_focus(self.sessions, self.home, target)
            except NotRunning:
                return CHANGED
            except OSError as error:
                logger.error(f"Cannot save the Mini Player session choice: {error}")
                return "Couldn’t save the selection. Try again."
            return None

        return apply()
