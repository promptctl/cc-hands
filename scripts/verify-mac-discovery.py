"""Run the app's session setup in two disposable accounts, using the same arguments and sandbox as verify-mac-account."""

import json
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import override

from hands.brain.configdir import this_machine
from hands.clock import SYSTEM
from hands.daemon import desktop, discovery, terminal
from hands.daemon.starting import invocation
from hands.sessions import hookconfig, spool
from hands.sessions.child import Captured, Outcome, Ran, SpawnedChildren
from hands.sessions.home import Home
from hands.sessions.marketplace import Catalog
from hands.sessions.payload import Payload
from hands.sessions.waitstatus import Exited


class Windows(SpawnedChildren):
    """Capture the command for a new Terminal window so we can run it inside the disposable account."""

    launch: Path | None = None

    @override
    def run_blocking(
        self, *argv: str, limit: float, cwd: Path | None = None, env: Mapping[str, str] | None = None
    ) -> Outcome:
        if argv[0] == "/usr/bin/open":
            assert argv[1:3] == ("-b", "com.apple.Terminal")
            self.launch = Path(argv[3])
            return Ran(Exited(0), Captured(b""), Captured(b""))
        return super().run_blocking(*argv, limit=limit, cwd=cwd, env=env)


def received(home: Home) -> Counter[str]:
    events: Counter[str] = Counter()
    for file in home.spool.glob(f"*{spool.EVENTS}"):
        for line in file.read_bytes().splitlines():
            if line.strip():
                record = spool.parse_record(home.spool, line)
                if isinstance(record, spool.Heard):
                    assert record.fritter is None
                    assert record.hook.session_id() == file.stem
                    events[record.hook.text("hook_event_name")] += 1
    return events


def rehearse(root: Path, executable: Path, mock: Path, network: dict[str, str], *, existing: bool) -> None:
    development = Home(root / ".hands")
    root.mkdir(parents=True)
    if not existing:
        development.root.mkdir()
    home = desktop.application_home(root)
    ordinary = root / "ordinary"
    project = root / "Shop Project"
    project.mkdir()
    login = terminal.Login.of({"HOME": str(root), "SHELL": "/bin/zsh"}, home)
    login.command.parent.mkdir(parents=True)
    login.command.symlink_to(executable)
    _ = (root / ".zshrc").write_text('export CLAUDE_CODE_PLUGIN_DIRS=""\n')
    _ = (root / ".zlogin").write_text(
        'export PATH="$HOME/.local/bin:/usr/bin:/bin" CLAUDE_CONFIG_DIR="$HOME/ordinary/"\n'
        "export DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1\n"
    )
    env = {**login.environment, **network, "CFFIXED_USER_HOME": str(root)}
    _ = subprocess.run([mock, "login", ordinary, "--trust", project], env=env, check=True, capture_output=True)
    settings = ordinary / "settings.json"
    _ = settings.write_text('{"env":{"EXAMPLE":"kept"}}')

    def shell(command: str, given: str = "") -> int:
        return subprocess.run(
            [login.shell, "-ilc", command], cwd=root, env=env, input=given, text=True, capture_output=True, timeout=45
        ).returncode

    app = Path(sys.prefix).parents[1] / "MacOS/Hands"
    catalog = Catalog.bundled(home, app)
    windows = Windows(SYSTEM, lambda _: None)
    guide = discovery.Setup(catalog, login, windows, lambda _: None, this_machine())
    if existing:
        # The developer registered a plugin but has never created ~/.hands by using it.
        assert home.root == development.root
        assert home.spool != development.spool
        # The application restart goes through the native entry point even when both homes share a path.
        restarted = subprocess.run(invocation(home, "recall"), env=env, cwd=root, capture_output=True, timeout=30)
        assert restarted.returncode == 0, restarted.returncode
        other = root / "Development source"
        for relative, contents in catalog.files.items():
            target = other / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative == Path("plugin") / hookconfig.HOOK_SCRIPT:
                contents = hookconfig.script()
            _ = target.write_text(contents)
        assert shell(f"claude plugin marketplace add {shlex.quote(str(other))} --scope user --json") == 0
        assert shell("claude plugin install hands@cc-hands --scope user --json") == 0
    # A shell-local setting cannot grant consent for editing another account.
    profile = root / ".zlogin"
    original = profile.read_text()
    _ = profile.write_text('export PATH="$HOME/.local/bin:/usr/bin:/bin"\nCLAUDE_CONFIG_DIR="$HOME/other"\n')
    default = root / ".claude"
    default.mkdir(exist_ok=True)
    disabled_choice = default / "settings.json"
    _ = disabled_choice.write_text('{"enabledPlugins":{"hands@cc-hands":false}}')
    preserved = disabled_choice.read_bytes()
    assert "disabled" in guide.page().detail
    _ = profile.write_text(original)
    before = settings.read_bytes()
    ask = guide.page()
    assert ask.action == ("Use a test terminal" if existing else "Connect sessions"), (ask.title, ask.detail)
    assert ask.advance
    result = ask.advance()
    turn = 'cd "$HOME/Shop Project" && claude -p "say hello" --max-turns 1 --model sonnet </dev/null'
    if existing:
        assert result.title == "Start Claude Code in the test terminal", (result.title, result.detail)
        assert windows.launch
        assert shell("exec " + shlex.quote(str(windows.launch)), turn + "\nexit $?\n") == 1
        assert settings.read_bytes() == before
    else:
        assert result.title == "Session discovery is set up", (result.title, result.detail)
        assert guide.page().title == result.title
        assert shell(turn) == 1
    # The mock requests a harmless permission. One turn is the limit and no permission is given.
    expected = Counter(["SessionStart", "UserPromptSubmit", "PermissionRequest", "SessionEnd"])
    assert received(home) == expected, received(home)
    assert not received(development), received(development)
    assert not (project / "permission-sentinel").exists()
    assert Payload.parse(settings.read_bytes()).mapping("env")["EXAMPLE"] == "kept"
    if existing:
        assert shell(turn) == 1
        assert received(home) == expected
        assert received(development) == expected, received(development)
        assert settings.read_bytes() == before
        assert not (project / "permission-sentinel").exists()
        print("A test terminal reached the app alone. The next ordinary login reached development alone.")
    else:
        assert shell("claude plugin disable hands@cc-hands --scope user") == 0
        disabled = settings.read_bytes()
        assert "disabled" in guide.page().detail
        assert settings.read_bytes() == disabled
        print("New and repeated setup delivered each hook once to the stopped app and respected Disable.", flush=True)
    assert disabled_choice.read_bytes() == preserved


def main(executable: Path, mock: Path) -> None:
    with tempfile.TemporaryDirectory() as stage:
        root = Path(stage).resolve()
        scenarios = root / "scenarios"
        scenarios.mkdir()
        request = {"type": "tool_use", "name": "Bash", "input": {"command": "touch permission-sentinel"}}
        reply = {"kind": "message", "content": [request], "stop_reason": "tool_use"}
        _ = (scenarios / "permission.json").write_text(
            json.dumps({"match": {"lastUserContains": ["say hello"]}, "reply": reply})
        )
        with subprocess.Popen(
            [mock, "serve", "--port", "0", "--scenarios", scenarios], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as provider:
            try:
                assert provider.stdout
                ready = Payload.parse(provider.stdout.readline())
                address = f"http://127.0.0.1:{ready.integer('port')}"
                network = {
                    "HTTP_PROXY": address,
                    "HTTPS_PROXY": address,
                    "NODE_EXTRA_CA_CERTS": ready.text("ca"),
                    "NO_PROXY": "127.0.0.1,localhost",
                }
                rehearse(root / "new", executable, mock, network, existing=False)
                rehearse(root / "developer", executable, mock, network, existing=True)
            finally:
                provider.terminate()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
