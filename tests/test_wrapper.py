"""The claude shim: a session on a terminal runs under fritter, anything else runs the real claude as it is."""

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from conftest import SYSTEM_PATH, executable
from fakeparties import main_on_fakes

from hands.brain import process
from hands.clock import SYSTEM
from hands.core.wire import ThroughProxy
from hands.sessions import startsession, wrapper
from hands.sessions.audit import segment
from hands.sessions.child import SpawnedChildren
from hands.sessions.files import Unread
from hands.sessions.home import Home
from hands.sessions.wrapper import shim_script

# Each stand-in says what it was run with, and whether it carries a fritter address.
RECORDER = '#!/bin/sh\nprintf "%s %s socket=%s\\n" "$(basename "$0")" "$*" "${FRITTER_SOCKET-unset}"\n'


@pytest.fixture
def root() -> Iterator[Path]:
    # Short on purpose: a real fritter puts its socket under here, and macOS caps a socket path near 104 bytes.
    root = Path(tempfile.mkdtemp(prefix="wrap-", dir="/tmp")).resolve()
    yield root
    shutil.rmtree(root)


def installed_shim(root: Path) -> Path:
    """A shim in root/bin, beside a recording fritter; the real claude, a recorder too, is in root/real."""
    bin = root / "bin"
    executable(bin / "fritter", RECORDER)
    executable(root / "real" / "claude", RECORDER)
    return executable(bin / "claude", shim_script(bin / "fritter"))


def on_a_pipe(argv: Sequence[str], path: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, env=os.environ | {"PATH": path, **(env or {})}, stdin=subprocess.DEVNULL, capture_output=True, text=True
    )


def on_a_terminal(argv: Sequence[str], path: str, env: dict[str, str] | None = None) -> str:
    """What argv prints when a terminal is its stdin, stdout, and stderr."""
    controller, terminal = os.openpty()
    process = subprocess.Popen(
        argv,
        env=os.environ | {"PATH": path, "TMPDIR": "/tmp", **(env or {})},
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        start_new_session=True,
    )
    os.close(terminal)
    printed = b""
    while True:
        try:
            chunk = os.read(controller, 4096)
        except OSError:  # EIO: the last process holding the terminal let go of it
            break
        if not chunk:
            break
        printed += chunk
    process.wait(timeout=10)
    os.close(controller)
    return printed.decode().replace("\r\n", "\n")


@pytest.mark.outside
@pytest.mark.parametrize(("shell", "profile"), [("/bin/zsh", ".zlogin"), ("/bin/bash", ".bash_profile")])
def test_app_voice_project_loads_its_terminal_login_then_selects_its_own_hooks(
    root: Path, shell: str, profile: str
) -> None:
    home = Home(root / "Hands Data", application=True)
    project = root / "Shop's project"
    project.mkdir()
    _ = (root / profile).write_text(
        'cd "$HOME"\nexport PATH="$HOME/.local/bin:/usr/bin:/bin"\n'
        'export CLAUDE_CONFIG_DIR="$HOME/ordinary" CLAUDE_CODE_PLUGIN_DIRS="$HOME/extra"\n'
    )
    _ = executable(home.shim, shim_script(home.fritter, guarded=True))
    _ = executable(home.fritter, '#!/bin/sh\n[ "$1" = --guarded ] || exit 2\nshift 2\nexec "$@"\n')
    _ = executable(
        root / ".local/bin/claude",
        '#!/bin/sh\nprintf "project=%s\\naccount=%s\\nplugins=%s\\nmodel=%s\\n" '
        '"$PWD" "$CLAUDE_CONFIG_DIR" "$CLAUDE_CODE_PLUGIN_DIRS" "$3"\n',
    )
    runtime = {"HOME": str(root), "SHELL": shell, "PATH": "/private/runtime/bin:/usr/bin:/bin"}
    command, window = startsession.project_window(home, project, "opus", runtime)
    output = on_a_terminal(command, runtime["PATH"], {**runtime, **window})
    assert f"project={project}\naccount={root}/ordinary\nplugins={home.marketplace}/plugin:{root}/extra\nmodel=--model=opus\n" in output


@pytest.mark.outside
def test_a_session_on_a_terminal_runs_under_fritter_around_the_real_claude(root: Path) -> None:
    shim = installed_shim(root)
    printed = on_a_terminal([str(shim), "--resume", "abc"], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed == f"fritter -- {root / 'real' / 'claude'} --resume abc socket=unset\n"


@pytest.mark.outside
@pytest.mark.parametrize(
    "args",
    [["-p", "hello"], ["--print", "hello"], ["--model", "opus", "-p", "hello"], ["-cp", "hello"], ["-pc", "hello"]],
)
def test_print_on_a_terminal_runs_the_real_claude(root: Path, args: list[str]) -> None:
    shim = installed_shim(root)
    printed = on_a_terminal([str(shim), *args], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed == f"claude {' '.join(args)} socket=unset\n"


@pytest.mark.outside
def test_a_prompt_after_the_options_that_says_p_is_still_a_session(root: Path) -> None:
    shim = installed_shim(root)
    printed = on_a_terminal([str(shim), "--", "-p"], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed.startswith("fritter -- ")


@pytest.mark.outside
def test_off_a_terminal_the_real_claude_runs_without_the_address_of_the_session_it_was_started_from(root: Path) -> None:
    shim = installed_shim(root)
    ran = on_a_pipe(
        [str(shim), "mcp", "serve"],
        f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}",
        {"FRITTER_SOCKET": "/tmp/fritter-parent/sock"},
    )
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "claude mcp serve socket=unset\n", "")


# Says what the claude it stands in for was given for Claude Code's auto-updater.
UPDATER_RECORDER = '#!/bin/sh\nprintf "%s updater=%s\\n" "$(basename "$0")" "${DISABLE_AUTOUPDATER-unset}"\n'


@pytest.mark.outside
@pytest.mark.parametrize(
    ("given", "updater"), [({}, "unset"), ({"DISABLE_AUTOUPDATER": "0"}, "0"), ({"DISABLE_AUTOUPDATER": "1"}, "1")]
)
def test_every_claude_the_shim_runs_updates_as_the_users_terminal_says(
    root: Path, given: dict[str, str], updater: str
) -> None:
    # A session's claude inherits fritter's environment, so what fritter is started with is what the session runs with.
    bin = root / "bin"
    executable(bin / "fritter", UPDATER_RECORDER)
    executable(root / "real" / "claude", UPDATER_RECORDER)
    shim = executable(bin / "claude", shim_script(bin / "fritter"))
    path = f"{bin}:{root / 'real'}:{SYSTEM_PATH}"
    assert on_a_terminal([str(shim), "--resume", "abc"], path, given) == f"fritter updater={updater}\n"
    assert on_a_pipe([str(shim), "-p", "hello"], path, given).stdout == f"claude updater={updater}\n"
    assert on_a_terminal([str(shim), "update"], path, given) == f"claude updater={updater}\n"


@pytest.mark.outside
@pytest.mark.parametrize("args", [["-dp"], ["-rp"]])
def test_an_option_whose_value_is_p_is_a_session(root: Path, args: list[str]) -> None:
    # -d and -r take a value, so -dp is a debug filter and -rp a session to resume.
    shim = installed_shim(root)
    printed = on_a_terminal([str(shim), *args], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed.startswith("fritter -- ")


@pytest.mark.outside
def test_every_hands_shim_is_skipped_however_path_names_it(root: Path) -> None:
    # Two homes' shims on one PATH would each take the other for the real claude, and nest fritters without end.
    shim = installed_shim(root)
    other = executable(root / "other" / "claude", shim_script(root / "other" / "fritter"))
    (root / "alias").mkdir()
    (root / "alias" / "claude").symlink_to(shim)
    ran = on_a_pipe(
        [str(shim)], f"{root / 'alias'}:{root / 'bin'}:{other.parent}:{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}"
    )
    assert ran.stdout == "claude  socket=unset\n"


def test_the_real_claude_is_found_as_the_shim_finds_it_past_every_shim(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `hands check` asks after the person's own claude, the one the shim runs: a shim it found would be taken for it.
    shim = installed_shim(root)
    other = executable(root / "other" / "claude", shim_script(root / "other" / "fritter"))
    (root / "alias").mkdir()
    (root / "alias" / "claude").symlink_to(shim)
    assert (
        wrapper.real_claude(f"{root / 'alias'}:{other.parent}:{root / 'bin'}:{root / 'real'}")
        == root / "real" / "claude"
    )
    assert wrapper.real_claude(f"{root / 'bin'}:{other.parent}") is None
    monkeypatch.chdir(root / "real")
    assert wrapper.real_claude(f"{root / 'bin'}::/usr/bin") == root / "real" / "claude"


@pytest.mark.outside
@pytest.mark.parametrize("entries", ["{bin}::/usr/bin:/bin", "{bin}:/usr/bin:/bin:", ":{bin}:/usr/bin:/bin"])
def test_an_empty_path_entry_is_the_current_directory(root: Path, entries: str) -> None:
    shim = installed_shim(root)
    path = entries.format(bin=root / "bin")
    ran = subprocess.run(
        [str(shim)],
        env=os.environ | {"PATH": path},
        cwd=root / "real",
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert ran.stdout == "claude  socket=unset\n"


def test_any_home_s_shim_names_the_fritter_it_runs_and_nothing_else_is_one(root: Path) -> None:
    shim = installed_shim(root)
    other = executable(root / "it's other" / "claude", shim_script(root / "it's other" / "fritter"))
    assert wrapper.shim_of(shim) == wrapper.Shim(root / "bin" / "fritter")
    assert wrapper.shim_of(other) == wrapper.Shim(root / "it's other" / "fritter")
    unreadable = executable(root / "locked" / "claude", "#!/bin/sh\n")
    unreadable.chmod(0o111)
    for path in (root / "real" / "claude", root / "nowhere" / "claude"):
        assert wrapper.shim_of(path) is None
    # There, and not to be read: whether it is a shim is not known, so it is never taken for none.
    for path in (unreadable, root / "bin"):
        assert isinstance(wrapper.shim_of(path), Unread)


@pytest.mark.parametrize(
    "lines",
    # The second is a shim as hands wrote it while fritter tapped each session: a fritter and the wire it copied to.
    [
        "fritter=f\n\nexec f",
        "fritter=f\nwire=w",
        "fritter=",
        "fritter='x",
        "fritter=a b",
        "wire=w\nfritter=f",
    ],
)
def test_a_marked_file_that_is_not_the_shim_this_hands_writes_is_stale(root: Path, lines: str) -> None:
    assert wrapper.shim_of(executable(root / "claude", f"#!/bin/sh\n{wrapper.MARK}\n{lines}\n")) == wrapper.Stale()


@pytest.mark.outside
def test_no_real_claude_on_path_is_said_and_runs_nothing(root: Path) -> None:
    shim = installed_shim(root)
    ran = on_a_pipe([str(shim)], f"{root / 'bin'}:{SYSTEM_PATH}")
    assert ran.returncode == 127
    assert (ran.stdout, ran.stderr) == ("", "claude: nothing on PATH named claude but hands' shims\n")


@pytest.mark.outside
def test_a_path_with_spaces_and_quotes_is_the_path_the_shim_names(root: Path) -> None:
    bin = root / "it's a bin"
    executable(bin / "fritter", RECORDER)
    executable(root / "real" / "claude", RECORDER)
    shim = executable(bin / "claude", shim_script(bin / "fritter"))
    printed = on_a_terminal([str(shim)], f"{bin}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed == f"fritter -- {root / 'real' / 'claude'} socket=unset\n"


@pytest.mark.outside
def test_install_copies_the_packaged_fritter_with_no_go_and_says_whether_path_finds_its_claude(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(root / "home")
    executable(root / "real" / "claude", RECORDER)
    tools = f"{root / 'real'}:{SYSTEM_PATH}"
    assert shutil.which("go", path=tools) is None

    monkeypatch.setenv("PATH", tools)
    # Installed, on a PATH that finds another claude first: the PATH's fix, and its own exit.
    assert (
        main_on_fakes(["--home", str(home.root), "install-fritter"], clock=SYSTEM, children_on=SpawnedChildren)
        == wrapper.Installing.UNFOUND
    )
    said = capsys.readouterr().err
    assert f"`claude` on this PATH is {root / 'real' / 'claude'}, not hands' shim" in said
    assert f'export PATH="{home.bin}:$PATH"' in said
    assert "install-fritter" not in said
    first = (home.bin / "claude").read_bytes()

    monkeypatch.setenv("PATH", f"{home.bin}:{tools}")
    assert main_on_fakes(["--home", str(home.root), "install-fritter"], clock=SYSTEM, children_on=SpawnedChildren) == 0
    assert f"copied {wrapper.PACKAGED} to {home.fritter}" in (out := capsys.readouterr().out)
    assert f"`claude` on this PATH is hands' shim, {home.shim}" in out
    assert (home.bin / "claude").read_bytes() == first
    assert home.fritter.read_bytes() == wrapper.PACKAGED.read_bytes()
    assert sorted(entry.name for entry in home.bin.iterdir()) == ["claude", "fritter"]

    printed = on_a_terminal(["claude", "say hi"], f"{home.bin}:{tools}")
    assert printed.startswith("claude say hi socket=/tmp/fritter-")
    # [LAW:nothing-unseen] each install's event: where it copied from and to, and whether PATH found its claude.
    events = [
        line
        for line in (json.loads(line) for line in segment(home.audit, 0).read_text().splitlines())
        if line.get("event") == "fritter.install"
    ]
    facts = {"packaged": str(wrapper.PACKAGED), "fritter": str(home.fritter), "shim": str(home.shim)}
    assert [(event["event"], event["outcome"], event["facts"]) for event in events] == [
        ("fritter.install", "ok", {**facts, "path_finds_it": False}),
        ("fritter.install", "ok", {**facts, "path_finds_it": True}),
    ]
    # The command that found another claude first fails saying so, in the words it printed.
    commands = [
        line
        for line in (json.loads(line) for line in segment(home.audit, 0).read_text().splitlines())
        if line.get("event") == "hands.command"
    ]
    assert [command.get("error") for command in commands] == [f"exited 3: {said.rstrip()}", None]


def test_install_without_a_packaged_fritter_fails_naming_where_it_looked(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(root / "home")
    monkeypatch.setattr(wrapper, "PACKAGED", root / "package" / "bin" / "fritter")
    assert main_on_fakes(["--home", str(home.root), "install-fritter"], clock=SYSTEM) == wrapper.Installing.BROKEN
    assert (
        f"hands install-fritter: hands' package carries no fritter at {root / 'package' / 'bin' / 'fritter'}: install hands again"
        in capsys.readouterr().err
    )
    # Refused before anything is written: not even the home's bin.
    assert not home.bin.exists()
    [event] = [
        line
        for line in (json.loads(line) for line in segment(home.audit, 0).read_text().splitlines())
        if line.get("event") == "fritter.install"
    ]
    assert (event["event"], event["outcome"], event["facts"]) == (
        "fritter.install",
        "failed",
        {"packaged": str(root / "package" / "bin" / "fritter")},
    )
    assert event["error"].startswith("hands' package carries no fritter at")
    [command] = [
        line
        for line in (json.loads(line) for line in segment(home.audit, 0).read_text().splitlines())
        if line.get("event") == "hands.command"
    ]
    assert command["error"] == f"exited 1: {event['error']}"


def test_an_install_whose_claude_does_not_work_even_first_on_path_fails_saying_what_was_found(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(root / "home")
    executable(root / "real" / "claude", RECORDER)
    monkeypatch.setenv("PATH", f"{root / 'real'}:{SYSTEM_PATH}")

    # An install that says it wrote the fritter and its claude, and wrote neither.
    def install(home: Home) -> wrapper.Installed:
        return wrapper.Installed(home.shim, home.fritter)

    monkeypatch.setattr(wrapper, "install", install)

    assert main_on_fakes(["--home", str(home.root), "install-fritter"], clock=SYSTEM) == wrapper.Installing.BROKEN

    # Said as the install's failure, with no PATH to add: hands' bin was first already.
    said = capsys.readouterr().err
    assert said.startswith(
        f"hands install-fritter: the claude it wrote does not work with {home.bin} first on PATH: `claude` on this PATH is {root / 'real' / 'claude'}, not hands' shim"
    )
    assert "export PATH" not in said
    [event] = [
        line
        for line in (json.loads(line) for line in segment(home.audit, 0).read_text().splitlines())
        if line.get("event") == "fritter.install"
    ]
    assert event["outcome"] == "failed"
    assert "path_finds_it" not in event["facts"]


def test_a_relative_home_is_this_directory_s(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The home is written into the shim, which runs from every directory.
    monkeypatch.chdir(root)
    homes: list[Home] = []

    def install(home: Home) -> wrapper.Installed:
        homes.append(home)
        raise wrapper.Uninstallable("enough")

    monkeypatch.setattr(wrapper, "install", install)
    assert main_on_fakes(["--home", "h", "install-fritter"], clock=SYSTEM) == wrapper.Installing.BROKEN
    assert homes == [Home(root / "h")]


# Says what the claude it stands in for would reach the API through.
REACH_RECORDER = '#!/bin/sh\nprintf "%s api=%s proxy=%s trust=%s mark=%s\\n" "$(basename "$0")" "${ANTHROPIC_BASE_URL-unset}" "${HTTPS_PROXY-unset}" "${NODE_EXTRA_CA_CERTS-unset}" "${PROXIED_THROUGH-unset}"\n'
# The user's own way to the API, as their terminal gives it.
OWN = {
    "ANTHROPIC_BASE_URL": "https://gateway.example",
    "HTTPS_PROXY": "http://corp:3128",
    "NODE_EXTRA_CA_CERTS": "/home/a/corp.pem",
}
OWN_REACH = "api=https://gateway.example proxy=http://corp:3128 trust=/home/a/corp.pem mark=unset"
# The brain's shell, in the environment hands gives the brain when started from that terminal: hands' proxy in place of
# the user's own, marked, what it replaced kept, and never a gateway's base URL.
FROM_THE_BRAIN = process.environment(
    Path("/tmp/hands/brain"), ThroughProxy("127.0.0.1:50000", "secret", Path("/tmp/hands/trusted.pem")), OWN
)
# A claude run there: the user's own proxy and trust given back, and still no base URL, which the brain never had.
BRAIN_REACH = "api=unset proxy=http://corp:3128 trust=/home/a/corp.pem mark=unset"
STARTED = pytest.mark.parametrize(
    ("given", "reach"),
    [(OWN, OWN_REACH), (FROM_THE_BRAIN, BRAIN_REACH)],
    ids=["from a terminal", "from the brain's shell"],
)


@pytest.mark.outside
@STARTED
def test_a_session_runs_under_fritter_on_the_users_own_way_to_the_api(
    root: Path, given: dict[str, str], reach: str
) -> None:
    # fritter only types into the session: the session, and every command it runs, reaches the API as the user's terminal
    # would have it. A claude run from the brain's shell is given back what routed the brain through hands' proxy.
    bin = root / "bin"
    executable(bin / "fritter", REACH_RECORDER)
    executable(root / "real" / "claude", RECORDER)
    shim = executable(bin / "claude", shim_script(bin / "fritter"))
    assert on_a_terminal([str(shim)], f"{bin}:{root / 'real'}:{SYSTEM_PATH}", given) == f"fritter {reach}\n"


@pytest.mark.outside
@STARTED
def test_a_print_run_reaches_the_api_on_the_users_own_way_to_it(root: Path, given: dict[str, str], reach: str) -> None:
    shim = installed_shim(root)
    executable(root / "real" / "claude", REACH_RECORDER)
    ran = on_a_pipe([str(shim), "-p", "hello"], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}", given)
    assert ran.stdout == f"claude {reach}\n"


@pytest.mark.outside
def test_a_proxy_set_again_in_the_brain_s_shell_is_the_one_a_claude_run_there_reaches_through(root: Path) -> None:
    shim = installed_shim(root)
    executable(root / "real" / "claude", REACH_RECORDER)
    ran = on_a_pipe(
        [str(shim), "-p", "hello"],
        f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}",
        {**FROM_THE_BRAIN, "HTTPS_PROXY": "http://other:8080"},
    )
    assert ran.stdout == "claude api=unset proxy=http://other:8080 trust=/tmp/hands/trusted.pem mark=unset\n"


@pytest.mark.outside
@pytest.mark.parametrize(
    ("args", "run"),
    [
        ([], "session"),
        (["--resume", "abc"], "session"),
        (["--model", "opus"], "session"),
        (["fix the readme"], "session"),
        (["Hello"], "session"),
        (["--model", "opus", "fix the readme"], "session"),
        (["--", "update"], "session"),
        (["-p", "hi"], "print"),
        (["--print"], "print"),
        (["--model", "opus", "-p", "hi"], "print"),
        (["-cp", "hi"], "print"),
        (["-pc"], "print"),
        (["-dp"], "session"),
        (["-rp"], "session"),
        (["--", "-p"], "session"),
        (["mcp", "serve"], "subcommand"),
        (["update"], "subcommand"),
        (["remote-control", "--spawn", "worktree"], "subcommand"),
        (["setup-token"], "subcommand"),
        (["bg-pty-host"], "subcommand"),
    ],
)
def test_a_claude_already_running_is_a_session_by_the_shims_own_test(root: Path, args: list[str], run: str) -> None:
    shim = installed_shim(root)
    printed = on_a_terminal([str(shim), *args], f"{root / 'bin'}:{root / 'real'}:{SYSTEM_PATH}")
    assert printed.startswith("fritter ") == (run == "session")
    assert wrapper.run(args, True) == run
    assert wrapper.run(args, False) == "piped"
