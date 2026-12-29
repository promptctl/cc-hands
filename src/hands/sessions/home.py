"""Where the daemon and the hooks of the sessions it hears meet on disk."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hands.core.session import SessionId
from hands.sessions.payload import Rejected
from hands.sessions.spool import SPOOL

PHONE_PORT = 47616
HUB_PORT = 47617


@dataclass(frozen=True)
class Home:
    root: Path
    application: bool = False

    # [LAW:one-source-of-truth] The same installation chooses the listeners and the
    # addresses we give to its clients, regardless of the order the apps start in.
    @property
    def phone_port(self) -> int:
        return 47626 if self.application else PHONE_PORT

    @property
    def hub_port(self) -> int:
        return 47627 if self.application else HUB_PORT

    @property
    def application_marker(self) -> Path:
        """Created only when Hands.app makes a new data directory for itself."""
        return self.root / ".com.promptctl.hands"

    @property
    def marketplace(self) -> Path:
        """The app's local source for Claude Code. The legacy updater removes the unrelated plugins folder."""
        return self.root / "cc-hands-marketplace"

    @property
    def trust(self) -> Path:
        """The certificates the brain trusts, hands' proxy's authority among them, written by the daemon's proxy as it
        starts (`hands.sessions.authority`)."""
        return self.root / "trusted.pem"

    @property
    def status(self) -> Path:
        """The heartbeat, written by the daemon alone."""
        return self.root / "status.json"

    @property
    def hang(self) -> Path:
        """Where the run's watchdog says what every thread was doing as it ends a run that stopped beating, written by
        the daemon alone, emptied as each run starts."""
        return self.root / "hang.txt"

    @property
    def lock(self) -> Path:
        """Locked by the daemon for its whole run: the one test of whether a daemon already runs on this home."""
        return self.root / "hands.lock"

    @property
    def audit(self) -> Path:
        """Everything the daemon did, heard, said, and failed at, one JSON line each, written by the daemon alone: a
        segmented log, the directory of its segments."""
        return self.root / "audit" / "app" if self.application else self.root / "audit"

    @property
    def attention(self) -> Path:
        """What hands says unprompted, written by the attention tool and `/hands:attention` alone."""
        return self.root / "attention.json"

    @property
    def config(self) -> Path:
        """The settings, read by the daemon once when it starts (hands.daemon.config), and written by the user alone."""
        return self.root / "config.toml"

    @property
    def voice(self) -> Path:
        """The voice hands speaks in, written by the daemon alone, when the user chooses one."""
        return self.root / "voice"

    @property
    def wake_word(self) -> Path:
        """The wake word's models, fetched on the first ask of the desk or the phone's page, unless already here (hands.voice.wakemodels)."""
        return self.root / "wake-word"

    @property
    def onnx_runtime(self) -> Path:
        """ONNX Runtime Web's files, which the phone's page runs the wake word on, fetched by the daemon when a page first asks (hands.voice.ortweb)."""
        return self.root / "onnxruntime-web"

    @property
    def clips(self) -> Path:
        """Each clip the desk or the phone heard, as hands heard it and with what hands was playing over it, one
        directory for each run, written by the daemon alone (hands.voice.recorder)."""
        return self.root / "clips" / "app" if self.application else self.root / "clips"

    @property
    def focus(self) -> Path:
        """The session the user is talking to when they name none, written by the daemon alone; absent for none."""
        return self.root / "focus"

    @property
    def summaries(self) -> Path:
        """The summary store: a summary for each content-addressed thing, written by the daemon alone."""
        return self.root / "summaries.db"

    @property
    def memberships(self) -> Path:
        """One file per session, written by the daemon from what the session's hooks spooled: the set of sessions hands is
        attached to."""
        return self.root / ("app-sessions" if self.application else "sessions")

    @property
    def spool(self) -> Path:
        """Every working session's hooks, written by the plugin's hook script whether or not hands runs (hands.sessions.spool)."""
        # Development hooks may be installed before their first session ever creates ~/.hands.
        # [LAW:one-source-of-truth] The app's hook and receiver share this distinct destination.
        return self.root / (f"app-{SPOOL}" if self.application else SPOOL)

    @property
    def terminal(self) -> Path:
        return self.root / "app-terminal"

    @property
    def commands(self) -> Path:
        """Only these two names join the search path in the app's terminal."""
        return self.terminal / "bin"

    @property
    def bin(self) -> Path:
        """fritter, and the claude that runs every interactive session under it, written by `hands install-fritter`."""
        return self.terminal / "helpers" if self.application else self.root / "bin"

    @property
    def fritter(self) -> Path:
        """The fritter every interactive session runs under, copied there by `hands install-fritter` from hands' package."""
        return self.bin / "fritter"

    @property
    def shim(self) -> Path:
        """The claude that runs every interactive session under fritter."""
        return self.bin / "claude"

    @property
    def brain(self) -> Path:
        """The brain's CLAUDE_CONFIG_DIR: its login, settings, and skills, and under it the empty directory it runs in."""
        return self.root / "brain"

    @property
    def phone(self) -> Path:
        """The phone's token, made by whichever of the daemon and `hands phone` asks first, and the certificates its page
        is served with, which the daemon alone writes."""
        return self.root / "phone"

    @property
    def hosts(self) -> Path:
        """A hub's: the token each host it enrolled is admitted on, and the identity its hosts know it by."""
        return self.root / "hosts"

    @property
    def hub(self) -> Path:
        """A host's: the hub it joined, written by `hands join`, which `hands host` reports to."""
        return self.root / "hub.json"

    def membership(self, session: SessionId) -> Path:
        return self.memberships / f"{session}.json"

    @property
    def overlays(self) -> Path:
        """One file per session saying how its news reaches the user, written by the daemon alone."""
        return self.root / "overlays"

    def overlay(self, session: SessionId) -> Path:
        return self.overlays / session


# [LAW:one-source-of-truth] the one variable of hands' own that is read: the start's preflight leaves it, and only it,
# among the `HANDS_*` variables it refuses.
HOME_VARIABLE = "HANDS_HOME"
# Where the home is without it, in the user's own home directory.
DEFAULT_HOME = ".hands"


def default_home(environment: Mapping[str, str]) -> Home:
    """HANDS_HOME, or ~/.hands: what the plugin's attention skill, which Claude Code runs with no arguments of hands', finds
    as the CLI does. The plugin's hook script is rendered from the same names, and refuses what this refuses
    (hands.sessions.hookconfig.script)."""
    # [LAW:one-source-of-truth] the one place the default is named in Python; the CLI's --home and the skill both start here.
    # HANDS_HOME is no setting but where the settings are: the one thing a process started by Claude Code, with no
    # arguments of hands', can be told.
    account = Path(environment["HOME"]) if environment.get("HOME") else Path.home()
    named = environment.get(HOME_VARIABLE) or str(account / DEFAULT_HOME)
    # [LAW:one-source-of-truth] a leading ~ alone or before a slash is the user's home, as the hook script reads it; no
    # other ~ is expanded, so the two never disagree on which home is meant.
    root = account if named == "~" else account / named[2:] if named.startswith("~/") else Path(named)
    # [LAW:parse-dont-validate] a hook runs in its session's directory, so a relative home would be a different
    # home in every project; it is refused here, where every reader of the home gets it.
    if not root.is_absolute():
        raise Rejected(f"HANDS_HOME must be an absolute path, got {str(root)!r}")
    return Home(root)
