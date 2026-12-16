"""hands reaches the user's tmux servers through `hands.sessions.tmux`, the fritters that wrapped sessions through
`hands.sessions.typing`, the Mac's screen through `hands.sessions.launchservices`, and the app in front's AppleScript
through `hands.sessions.nsapplescript`, and only the composition root that builds the run reaches any of them, handing it
on as `Terminals`, `Fritters`, `Screen` or `AppleScript`: so every other module, and every test of one, runs on whatever
terminals, screen and scripts it is given."""

from pathlib import Path

from test_processes_boundary import importers

import hands

PACKAGE = Path(hands.__file__).parent
# The root that builds the run, and `hands status`'s check of which pane a session's keys reach.
ROOT = "hands.daemon.cli"
# The brain types into its own pane through fritter past Fritters, marked as the exception it is;
# promptctl-testing-c3u.fhu hands it Fritters and deletes it from here.
BRAIN = "hands.brain.process"


def test_only_the_root_reaches_tmux() -> None:
    assert set(importers(PACKAGE, "hands.sessions.tmux")) <= {ROOT}


def test_only_the_root_reaches_fritter_but_the_brain_on_its_own_pane() -> None:
    assert set(importers(PACKAGE, "hands.sessions.typing")) <= {ROOT, BRAIN}


def test_only_the_root_reaches_the_screen() -> None:
    assert set(importers(PACKAGE, "hands.sessions.launchservices")) <= {ROOT}


def test_only_the_root_reaches_applescript() -> None:
    assert set(importers(PACKAGE, "hands.sessions.nsapplescript")) <= {ROOT}
