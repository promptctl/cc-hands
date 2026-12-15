"""Exercise the packaged guide and an ordinary terminal, without a developer's settings, network or account."""

import hashlib
import os
import select
import shlex
import subprocess
import tempfile
from collections.abc import Awaitable, Mapping
from pathlib import Path
from typing import override

from hands.brain import pinned
from hands.clock import SYSTEM
from hands.daemon import terminal
from hands.daemon.desktop import Page, TerminalSetup
from hands.sessions.child import Captured, Outcome, Ran, SpawnedChildren
from hands.sessions.home import Home
from hands.sessions.waitstatus import Exited
from hands.sessions.wide import WideEvent
from hands.sessions.wrapper import install, shim_script

BUILD = b"""#!/bin/sh
case "$*" in
    --version) echo '2.1.299 (Claude Code)' ;;
    'auth status --json')
        [ "$DISABLE_AUTOUPDATER" = 1 ] || exit 9
        if [ "$TEST_PROVIDER" = controlled ]; then
            echo '{"loggedIn":true, "apiProvider":"third_party","email":"private@example.org"}'
        else
            echo '{"loggedIn":false}'
            exit 1
        fi ;;
    '')
        [ -t 0 ] && [ -t 1 ] || exit 8
        printf 'Trust %s?\\n' "$PWD"
        read -r decision
        [ "$decision" = 'yes' ] || exit 2
        printf 'Interactive prompt in %s\\n' "$PWD" ;;
    *) exit 7 ;;
esac
"""
DIGEST = hashlib.sha256(BUILD).hexdigest()
RELEASE = pinned.Pin("2.1.299", DIGEST, DIGEST, DIGEST, DIGEST)


class ControlledPublisher(SpawnedChildren):
    """A controlled signed release. The shells, their PTYs and all other commands are real."""

    @override
    def run_blocking(
        self, *argv: str, limit: float, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> Outcome:
        if argv[0] == "/usr/bin/codesign":
            assert "-R=" + terminal.CLAUDE_CODE in argv
            return Ran(Exited(0 if Path(argv[-1]).read_bytes() == BUILD else 1), Captured(b""), Captured(b""))
        return super().run_blocking(*argv, limit=limit, cwd=cwd, env=env)


def click(page: Page, button: str) -> Page:
    assert page.action == button, page
    assert page.advance
    return page.advance()


def session(login: terminal.Login, expected: Path) -> None:
    shop = login.account / "Shop Project"
    shop.mkdir(exist_ok=True)
    controller, tty = os.openpty()
    with subprocess.Popen(
        [login.shell, "-ilc", 'cd "$HOME/Shop Project" && command -v claude && claude'],
        stdin=tty,
        stdout=tty,
        stderr=tty,
        env=login.environment,
        cwd=login.account,
    ) as process:
        os.close(tty)
        try:

            def until(mark: str) -> str:
                seen = b""
                while mark.encode() not in seen and len(seen) < 65536:
                    assert select.select([controller], [], [], 10)[0], seen
                    part = os.read(controller, 4096)
                    assert part
                    seen += part
                assert mark.encode() in seen
                return seen.decode()

            before = until(f"Trust {shop}?")
            assert str(expected) in before
            assert "Interactive prompt" not in before
            _ = os.write(controller, b"yes\n")
            _ = until(f"Interactive prompt in {shop}")
            assert process.wait(timeout=5) == 0
            print(
                f"{login.shell} resolved ~/{expected.relative_to(login.account)} and reached Shop Project’s prompt after explicit trust"
            )
        finally:
            os.close(controller)
            if process.poll() is None:
                process.kill()


def verify(shell: str, home: Path) -> None:
    login = terminal.Login.of(
        {"HOME": str(home), "SHELL": shell, "PATH": "/finder", "LANG": "en_US.UTF-8"}, Home(home / "private")
    )
    profile = login.profile(str(home))
    original = "export PATH=/usr/bin:/bin\n"
    _ = profile.write_text(original)
    events: list[WideEvent] = []
    children = ControlledPublisher(SYSTEM, events.append)

    def fetch(url: str, write: pinned.Write) -> Awaitable[None]:
        assert url.endswith("/darwin-arm64/claude")
        _ = write(BUILD)
        return children.clock.sleep(0)

    guide = TerminalSetup(login, children, events.append, RELEASE, pinned.Source(pinned.RELEASE.url, fetch, ()))
    connect = click(guide.page(), "Install Claude Code")
    assert profile.read_text() == original
    ready = click(connect, "Set up Terminal")
    assert "first run claude" in ready.detail, ready
    session(login, login.command)
    installed = profile.read_text()
    _ = profile.write_text(installed + 'if [ -t 1 ]; then alias claude="other private"; fi\n')
    masked = guide.page()
    assert "alias" in masked.detail, masked
    development = Home(home / "developer")
    shim = install(development).shim
    script = shim.read_text()
    _ = shim.write_text(shim_script(Path("/usr/bin/true")))
    existing = (
        installed
        + 'export PATH="$HOME/developer/bin:$PATH" CLAUDE_CONFIG_DIR="$HOME/managed" TEST_PROVIDER=controlled\n'
    )
    _ = profile.write_text(existing)
    broken = click(masked, "Try again")
    assert "fritter" in broken.detail, broken
    _ = shim.write_text(script)
    again = click(broken, "Try again")
    assert "keep using" in again.detail, again
    managed = terminal.inspect(login, children)
    assert managed == terminal.Ready(login.command.resolve(), home / "managed", RELEASE.version, True)
    assert profile.read_text() == existing
    assert shim.read_text() == script
    session(login, shim)
    # A different development build must never be launched merely by opening the installer.
    original_helper = development.fritter.rename(development.bin / "my helper")
    marker = home / "helper launched"
    _ = development.fritter.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >> {shlex.quote(str(marker))}\nexec {shlex.quote(str(original_helper))} "$@"\n'
    )
    development.fritter.chmod(0o755)
    permission = guide.page()
    assert not marker.exists()
    # Replace the development helper on entry to the second login shell, after the user's click and
    # verification. The approved build runs, the replacement cannot run and setup must recheck.
    replacement = development.bin / "update"
    _ = replacement.write_text('#!/bin/sh\ntouch "$HOME/replacement ran"\n')
    replacement.chmod(0o755)
    _ = profile.write_text(
        existing
        + """
if [[ -e "$HOME/developer/bin/update" ]]; then
    if [[ -e "$HOME/checked" ]]; then
        /bin/mv "$HOME/developer/bin/update" "$HOME/developer/bin/fritter"
    else
        /usr/bin/touch "$HOME/checked"
    fi
fi
"""
    )
    changed = click(permission, "Run this helper once")
    assert "changed during setup" in changed.detail, changed
    assert not (home / "replacement ran").exists()
    assert marker.read_text().count("--version") == 1
    assert guide.page().action == permission.action
    assert marker.read_text().count("--version") == 1
    assert "private@example.org" not in repr(events)
    print(f"{shell} identified a terminal-only alias and retained the managed account and development wrapper")


if __name__ == "__main__":
    for shell in ("/bin/zsh", "/bin/bash"):
        with tempfile.TemporaryDirectory(prefix="Hands account ") as account:
            verify(shell, Path(account).resolve())
