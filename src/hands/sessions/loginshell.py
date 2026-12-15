"""The Terminal login shared by setup, Project Terminal and projects opened by voice."""

import shlex
from collections.abc import Mapping
from pathlib import Path

from hands.sessions.home import Home

SUPPORTED = ("/bin/zsh", "/bin/bash")


class Conflict(Exception):
    """A problem the guide can explain without revealing terminal output or changing the user's command."""


def environment(inherited: Mapping[str, str]) -> dict[str, str]:
    """[LAW:one-source-of-truth] Start the login with the Mac account, free of the app runtime's private paths."""
    return {
        **{
            key: inherited[key]
            for key in ("HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "LC_ALL", "LC_CTYPE", "TZ")
            if key in inherited
        },
        "SHELL": inherited.get("SHELL", "/bin/zsh"),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "TERM_PROGRAM": "Apple_Terminal",
        "TERM": "xterm-256color",
    }


def command_path(home: Home) -> str:
    directory = str(home.commands)
    if ":" in directory or "\n" in directory:
        raise Conflict("Terminal can’t add this folder to its command search.")
    return f'export PATH={shlex.quote(directory)}:"$PATH"'


def project_exports(home: Home, plugin: Path) -> str:
    """[LAW:single-enforcer] Select this project's commands and hooks after the login files run."""
    if ":" in str(plugin):
        raise Conflict("This folder can’t be used for a session-only plugin.")
    return f"""export CLAUDE_CODE_PLUGIN_DIRS={shlex.quote(str(plugin))}${{CLAUDE_CODE_PLUGIN_DIRS:+:$CLAUDE_CODE_PLUGIN_DIRS}}
export CLAUDE_CODE_PLUGIN_DIR_WATCH=0
{command_path(home)}"""
