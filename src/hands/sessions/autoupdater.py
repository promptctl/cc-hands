"""Claude Code's background auto-updater, off in every Claude Code hands itself starts."""

# [LAW:one-source-of-truth] what every Claude Code hands itself starts runs with, the brain's, smoke's and `hands check`'s
# `claude plugin list` alike: the auto-updater off, so no release is installed under ~/.local/share/claude/versions and
# ~/.local/bin/claude is never repointed by a claude hands started. Never a session's the user runs through hands' shim,
# which updates as the user's terminal and settings say. Its auto-update of marketplace plugins is the same updater and
# stops with it; FORCE_AUTOUPDATE_PLUGINS alone would keep that on. `claude update` still updates; only DISABLE_UPDATES
# stops that.
UPDATER_OFF = {"DISABLE_AUTOUPDATER": "1"}
