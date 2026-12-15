"""The start's preflight: what a start of hands refuses on in its home's files and in the environment it runs in, starting
no process. The start runs it once, as its own step before the configuration is read, and an edit to the settings and a
model chosen by voice are each weighed by it before hands restarts on them, so an edit the restart would refuse is said
and outlived, never restarted on. A restart is `execv` in this process, so the environment the start passed is the one the
restart runs in. The login is the one refusal it leaves out: only a Claude Code can say it, and a login lost since the
start is the brain's own API answers' to say (promptctl-phone-app-9d9y.h4s).

[LAW:single-enforcer] the one list of the start's refusals, and what a start that passes it is run with.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from hands.brain import configdir, pinned
from hands.core.session import Runnable
from hands.sessions import wrapper
from hands.sessions.files import Unread
from hands.sessions.home import HOME_VARIABLE, Home
from hands.sessions.payload import Rejected
from hands.voice import voicechoice
from hands.voice.wifiname import ZONE

# What the home's copy of fritter is to this hands, or why that cannot be told.
type FritterState = wrapper.Copy | Unread
# What the home's shim is to this hands: the one it writes, one an older hands wrote, no shim of hands' at all, or one
# that cannot be read.
type ShimState = Literal["current", "stale", "not-a-shim"] | Unread


@dataclass(frozen=True)
class Startable:
    """A home hands starts on: what its brain is run with, and the voice it keeps."""

    brain: Runnable
    voice: voicechoice.Chosen


@dataclass(frozen=True)
class Refused:
    """A start hands would not make: every refusal, each naming its fix, and what its brain is run with where its own
    config directory refuses no run of Claude Code on it, so its login is asked beside them; None where it does."""

    refusals: tuple[str, ...]
    brain: Runnable | None
    account: bool = False


@dataclass(frozen=True)
class Preflight:
    """What a start finds: the states of its home's fritter copy and shim, the version of Claude Code its brain was weighed
    against, the `HANDS_*` settings in the environment, and the files of the machine's policy it cannot read, which the
    start's event records, and whether it starts on them. The environment is the one weighed, so the login the start
    asks beside it is asked in the same one."""

    fritter: FritterState
    shim: ShimState
    claude_code: str
    # The `HANDS_*` settings the environment held when it was weighed, which refuse the start.
    stray: tuple[str, ...]
    # Each file of the machine's policy hands cannot read, which refuses nothing (configdir.unread_policy).
    unread_policy: tuple[str, ...]
    # Holds the process's secrets: left out of the repr and the comparison, as the brain's launch leaves its keys.
    environment: Mapping[str, str] = field(repr=False, compare=False)
    verdict: Startable | Refused

    def facts(self) -> dict[str, str]:
        """What the start's event records of them: the settings it refused are named, and none is said as none."""
        return {
            "fritter": _fact(self.fritter),
            "shim": _fact(self.shim),
            "claude_code": self.claude_code,
            "hands_settings": ", ".join(self.stray) or "none",
            "unread_policy": "; ".join(self.unread_policy) or "none",
        }


def _fact(state: FritterState | ShimState) -> str:
    match state:
        case Unread():
            return "unreadable"
        case str():
            return state


def preflight(home: Home, pin: pinned.Pin, machine: configdir.Machine, environment: Mapping[str, str]) -> Preflight:
    """Every refusal a start whose brain runs `pin` on `machine` would make on `home`'s files and in `environment`, the one
    the run was started in and a restart runs in. Hashes a pinned claude this process has not hashed since it changed, about 230 MB,
    so it is called off the loop."""
    config = configdir.read(home.brain, pin, machine)
    fritter = _fritter(home)
    shim = _shim(home)
    brain = configdir.runnable(config)
    voice = _voice(home)
    stray = _stray(home, environment)
    unread_policy = configdir.unread_policy(config)
    # [LAW:dataflow-not-control-flow] every file and the environment are weighed every time: one refused hides none after it.
    account = (
        *(() if isinstance(brain, Runnable) else brain),
        *configdir.around_proxy(config),
        *configdir.first_screens(config),
    )
    refusals = (
        # First: `hands install-fritter`, the fix of the two after it, cannot run until hands is rebuilt.
        *_unpackaged(),
        *_fritter_refusals(home, fritter),
        *_shim_refusals(home, shim),
        *account,
        *((voice.reason,) if isinstance(voice, Unread) else ()),
        *_environment_refusals(home, stray),
    )
    match brain, voice:
        case Runnable(), (str() | voicechoice.LibraryVoice()) as kept if not refusals:
            return Preflight(fritter, shim, pin.version, stray, unread_policy, environment, Startable(brain, kept))
        case _:
            return Preflight(
                fritter,
                shim,
                pin.version,
                stray,
                unread_policy,
                environment,
                Refused(refusals, brain if isinstance(brain, Runnable) else None, account=bool(account)),
            )


def beside(checked: Preflight, unread: Rejected) -> tuple[str, ...]:
    """Every refusal of a start whose settings do not parse: theirs, then every one `checked`, the home's preflight, found
    beside it, so a settings file that cannot be read hides none of the home's other refusals."""
    match checked.verdict:
        case Refused(refusals=refusals):
            return (str(unread), *refusals)
        case Startable():
            return (str(unread),)


def start_refusal(refusals: Iterable[str]) -> str:
    """The start's refusals as one sentence, said once after them all: the fix of each is made before hands is run again."""
    # [LAW:single-enforcer] the one place the preflight's refusals end, whichever step of the start says them.
    return "; ".join((*refusals, "then run hands again"))


def _stray(home: Home, environment: Mapping[str, str]) -> tuple[str, ...]:
    """The packaged launcher supplies its own Wi-Fi zone from the installed resources."""
    used = (HOME_VARIABLE, ZONE) if home.application else (HOME_VARIABLE,)
    return tuple(sorted(name for name in environment if name.startswith("HANDS_") and name not in used))


def _environment_refusals(home: Home, stray: tuple[str, ...]) -> tuple[str, ...]:
    # [LAW:no-silent-failure] a setting in the environment would be one silently not applied: settings are the home's
    # config.toml. The app also supplies its build’s phone service location.
    if names := ", ".join(stray):
        return (
            f"{names} set, and hands reads no setting from the environment: unset {names}, and put the setting in {home.config}",
        )
    return ()


def _unpackaged() -> tuple[str, ...]:
    try:
        wrapper.packaged()
    except wrapper.Unpackaged as error:
        return (str(error),)
    return ()


def _fritter(home: Home) -> FritterState:
    try:
        return wrapper.copy_of(home)
    except OSError as error:
        return Unread(str(error))


def _fritter_refusals(home: Home, state: FritterState) -> tuple[str, ...]:
    # [LAW:no-silent-failure] every session this home's shim starts runs the home's copy of fritter, which updating hands
    # leaves as the older hands copied it, so this hands may ask it what it cannot do. No copy yet, or a hands that
    # carries none, is the survey's to say.
    if home.application and (isinstance(state, Unread) or state == "stale"):
        return ("Open Hands in Applications to repair the Terminal helper in setup.",)
    match state:
        case Unread(reason=reason):
            return (
                f"cannot tell whether {home.fritter} is the fritter this hands carries ({reason}): run `hands install-fritter` to copy it again",
            )
        case "stale":
            return (
                f"{home.fritter} is not the fritter this hands carries, {wrapper.PACKAGED}, so sessions started under it may not do what this hands asks of them: run `hands install-fritter`",
            )
        case "current" | "absent" | "unpackaged":
            return ()


def _shim(home: Home) -> ShimState:
    match wrapper.shim_of(home.shim):
        case Unread() as unreadable:
            return unreadable
        case wrapper.Stale():
            return "stale"
        case None:
            return "not-a-shim"
        case wrapper.Shim():
            return "current"


def _shim_refusals(home: Home, state: ShimState) -> tuple[str, ...]:
    # The home's shim is the claude every session hands starts runs, and updating hands leaves it as the older hands wrote
    # it, without what this hands writes into it, its auto-updater switched off among the rest. A PATH whose claude is
    # not this home's shim is the survey's to say.
    if home.application and (isinstance(state, Unread) or state == "stale"):
        return ("Open Hands in Applications to repair the Terminal commands in setup.",)
    match state:
        case Unread(reason=reason):
            return (
                f"cannot tell whether {home.shim} is the shim this hands writes ({reason}): run `hands install-fritter` to write it again",
            )
        case "stale":
            return (
                f"{home.shim} is not the shim this hands writes, so sessions started through it may not do what this hands asks of them: run `hands install-fritter`",
            )
        case "current" | "not-a-shim":
            return ()


def _voice(home: Home) -> voicechoice.Chosen | Unread:
    """The voice the home keeps, or why a start would refuse it."""
    try:
        return voicechoice.chosen(home)
    except Rejected as error:
        return Unread(str(error))
    except OSError as error:
        return Unread(
            f"{home.voice} could not be read ({error}): correct it, or remove it to speak in {voicechoice.spoken(voicechoice.DEFAULT)}"
        )
