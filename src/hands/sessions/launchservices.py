"""The Mac's screen as LaunchServices and the app in front say it: the one real adapter of
`hands.sessions.screen.Screen`. LaunchServices names the app in front; an app that can say which of its tabs is in front
by AppleScript is asked."""

import re
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass

from hands.core.front import FrontUnread
from hands.sessions import child, waitstatus
from hands.sessions.applescript import AppleScript, ScriptError
from hands.sessions.child import Children
from hands.sessions.screen import FrontApp, FrontTab
from hands.sessions.terminals import device

# Each app that says by AppleScript which terminal its front tab shows, by bundle id. Only the app in front is asked:
# telling an app anything launches it. The time limit is the Apple event's own, which otherwise waits two minutes on an
# app that does not answer, or on the user deciding whether hands may ask it at all.
_FRONT_TAB: Mapping[str, str] = {
    bundle: f'with timeout of 2 seconds\ntell application id "{bundle}" to {asked}\nend timeout'
    for bundle, asked in (
        ("com.googlecode.iterm2", "tty of current session of current window"),
        ("com.apple.Terminal", "tty of selected tab of front window"),
    )
}

_LSAPPINFO = "/usr/bin/lsappinfo"
# lsappinfo's `info -only ... -long` names each field asked one a line, by LaunchServices' own key: "pid"=93900,
# "CFBundleIdentifier"="com.google.Chrome". Without -long, macOS 27 prints a human-readable summary instead. A string is
# printed raw, quotes and all, so it runs to the end of its line.
_FIELD = re.compile(r'^"(\w+)"=(?:"(.*)"|(\d+))$', re.MULTILINE)


@dataclass(frozen=True)
class Launched:
    """An app as LaunchServices names it: its pid, its bundle id where it has one, and its name."""

    pid: int
    bundle: str | None
    name: str


def serial_of(front: str) -> str | FrontUnread:
    """The app in front, by the serial number lsappinfo's `front` answer names it with."""
    serial = front.strip()
    return serial if serial.startswith("ASN:") else FrontUnread(f"no app is in front: lsappinfo said {serial!r}")


def launched(serial: str, info: str) -> Launched | FrontUnread:
    """The app lsappinfo's `info -only pid -only bundleid -only name -long` answer for `serial` names."""
    fields = {match[1]: match[2] if match[3] is None else match[3] for match in _FIELD.finditer(info)}
    match fields:
        case {"pid": pid, "LSDisplayName": name}:
            return Launched(int(pid), fields.get("CFBundleIdentifier"), name)
        case _:
            return FrontUnread(f"lsappinfo did not say which app {serial} is: {info!r}")


class _Unread(Exception):
    pass


def _known[T](read: T | FrontUnread) -> T:
    if isinstance(read, FrontUnread):
        raise _Unread(read.reason)
    return read


async def launched_in_front(children: Children) -> Launched | FrontUnread:
    """The app in front, as LaunchServices names it: read through lsappinfo alone, run by `children`, which asks no app
    anything. [LAW:decomposition] a read of its own, apart from the AppleScript ask, which it needs nothing of."""
    try:
        serial = _known(serial_of(await _ran(children, _LSAPPINFO, "front")))
    except _Unread as unread:
        return FrontUnread(str(unread))
    return await launched_as(children, serial)


async def launched_as(children: Children, serial: str) -> Launched | FrontUnread:
    """The app LaunchServices knows by `serial`, read through lsappinfo, run by `children`."""
    try:
        return launched(
            serial,
            await _ran(
                children, _LSAPPINFO, "info", "-only", "pid", "-only", "bundleid", "-only", "name", "-long", serial
            ),
        )
    except _Unread as unread:
        return FrontUnread(str(unread))


async def _ran(children: Children, *argv: str) -> str:
    ran = await children.run(*argv, limit=2)
    match ran:
        case child.Ran(ending=waitstatus.Exited(code=0), out=out):
            return out.text()
        case child.Ran() | child.NeverStarted() | child.Unreaped() | child.Lost():
            raise _Unread(f"{' '.join(argv)} {child.said(ran)}")


class LaunchServices:
    """The screen, read through lsappinfo, run by `children`, and the app in front's AppleScript, run by `scripts`."""

    def __init__(self, children: Children, scripts: AppleScript) -> None:
        self._children = children
        self._scripts = scripts

    def front(self) -> Awaitable[FrontTab | FrontApp | FrontUnread]:
        return _front(self._children, self._scripts)


async def _front(children: Children, scripts: AppleScript) -> FrontTab | FrontApp | FrontUnread:
    match await launched_in_front(children):
        case FrontUnread() as unread:
            return unread
        case Launched(bundle=str(bundle), name=name) if bundle in _FRONT_TAB:
            match await scripts.text(_FRONT_TAB[bundle]):
                case ScriptError(message=message):
                    return FrontUnread(f"{name} did not say which tab is in front: {message}")
                case tty:
                    try:
                        return FrontTab(name, device(tty))
                    except OSError as error:
                        return FrontUnread(f"the terminal {name} named its front tab's could not be read: {error}")
        case Launched(pid=pid, name=name):
            return FrontApp(pid, name)
