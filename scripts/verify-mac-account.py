"""Rehearse the packaged Hands account check with the real pin and a loopback-only mock.

Run with tests/offline.sb, the app's isolated Python, and two arguments, the pinned Claude
binary and the mock-anthropic executable from the checkout's test cache. No personal login.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from hands.brain import configdir, pinned, process
from hands.brain.check import QUESTION
from hands.clock import SYSTEM
from hands.core.session import SessionId
from hands.daemon import account, cli, desktop
from hands.sessions.home import Home
from hands.sessions.payload import Payload
from hands.sessions.wide import WideEvent


def rehearse(root: Path, executable: Path, mock: Path) -> None:
    development = root / ".hands"
    development.mkdir()
    _ = (development / "keep").write_text("original history")
    ordinary = root / ".claude"
    ordinary.mkdir()
    _ = (ordinary / "settings.json").write_text('{"env":{"ORDINARY":"yes"}}')
    home = desktop.application_home(root)
    runtime = Path(sys.prefix)
    app = runtime.parents[1] / "MacOS/Hands"
    target = pinned.PIN.claude(home.brain)
    target.parent.mkdir(parents=True)
    _ = shutil.copy2(executable, target)
    _ = pinned.PIN.verified(home.brain)
    settings = desktop.environment({"HOME": str(root), "ANTHROPIC_API_KEY": "foreign"}, home, runtime)
    events: list[WideEvent] = []
    for name, reply in [
        ("allowed", {"kind": "message", "content": [{"type": "text", "text": "ready"}], "stop_reason": "end_turn"}),
        (
            "expired",
            {
                "kind": "literal",
                "status": 401,
                "headers": {"content-type": "application/json"},
                "body": json.dumps(
                    {"type": "error", "error": {"type": "authentication_error", "message": "Session expired"}}
                ),
            },
        ),
    ]:
        scenarios = root / name
        scenarios.mkdir()
        _ = (scenarios / "check.json").write_text(
            json.dumps({"match": {"lastUserContains": [QUESTION]}, "reply": reply})
        )
        run_check(root, scenarios, settings, events, app, mock, home, name == "expired")
    assert (ordinary / "settings.json").read_text() == '{"env":{"ORDINARY":"yes"}}'
    assert (development / "keep").read_text() == "original history"
    private = ("user@mock-anthropic.invalid", "Mock Organization", "foreign", "127.0.0.1", "https://")
    assert all(value not in repr(events) for value in private)


def run_check(
    root: Path,
    scenarios: Path,
    settings: dict[str, str],
    events: list[WideEvent],
    app: Path,
    mock: Path,
    home: Home,
    expired: bool,
) -> None:
    with (
        (root / "provider.log").open("w") as log,
        subprocess.Popen(
            [mock, "serve", "--port", "0", "--scenarios", scenarios],
            env=settings,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as provider,
    ):
        try:
            assert provider.stdout
            ready = Payload.parse(provider.stdout.readline())
            address = f"http://127.0.0.1:{ready.integer('port')}"
            controlled = {
                **settings,
                "HTTPS_PROXY": address,
                "HTTP_PROXY": address,
                "NODE_EXTRA_CA_CERTS": ready.text("ca"),
                "NO_PROXY": "127.0.0.1,localhost",
                "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
            }
            guide = account.setup(
                home, controlled, app, cli.parties_on(configdir.this_machine()), SYSTEM, events.append
            )
            if expired:
                consent = guide.page()
                assert consent.action == "Ask Claude", consent.title
                assert consent.advance
                renew = consent.advance()
                assert renew.action == "Sign in again", (renew.title, renew.detail)
                assert "expired" in renew.title
                assert process.held(home.brain).read_text().strip() == "previous"
                print("The test service refused the account and Hands offered sign-in without replay.")
                return
            new = guide.page()
            assert new.action == "Open sign-in", new.title
            assert new.alternative
            assert new.alternative[0] == "Use API billing"
            console = new.alternative[1]()
            assert "API billing" in console.detail
            assert process.selected_billing(home.brain) == "console"
            assert console.alternative
            assert console.alternative[0] == "Use Claude plan"
            plan = console.alternative[1]()
            assert "Claude plan" in plan.detail
            assert process.selected_billing(home.brain) == "claudeai"
            print("The guide saved and reversed an explicit billing choice before sign-in.", flush=True)
            # Only the mock's disposable account trusts the mock's own empty working directory.
            _ = subprocess.run(
                [mock, "login", home.brain, "--trust", process.workdir(home.brain).resolve()],
                env=settings,
                check=True,
                capture_output=True,
            )
            process.hold(home.brain, SessionId("previous"))
            print(f"Claude Code {pinned.PIN.version} offered sign-in, then recognized the test login.", flush=True)
            consent = guide.page()
            assert consent.action == "Ask Claude", consent.title
            assert consent.advance
            assert "Claude plan" in consent.detail
            assert "user@mock-anthropic.invalid" in consent.detail
            assert "Mock Organization" in consent.detail
            answer = consent.advance()
            assert answer.title == "Claude answered", (answer.title, answer.detail)
            assert process.held(home.brain).read_text().strip() == "previous"
            print("The model answered through the packaged proxy. The previous conversation was retained.")
        finally:
            provider.terminate()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="Hands mock account ") as directory:
        rehearse(Path(directory).resolve(), Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
