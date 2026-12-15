"""`hands update`: bring the code hands runs from up to date, then restart onto it in place.

The brain's hands:update skill runs it when the user asks hands to update or reinstall itself.
Each step is a command, run in order, and the first that fails stops the update: nothing after it runs, and hands is
not restarted, so the running hands goes on as it was and never restarts onto a half-installed build.

1. where: `uv tool dir`. A restart starts the daemon again on its own interpreter (hands.daemon.starting.invocation),
   so what the update brings current is the code of the environment this hands, and the running hands its heartbeat
   names, run from (`Target`): the uv tool environment, which gets master of promptctl/cc-hands; or a checkout's own
   `.venv`, which gets the checkout. Any other environment is refused: an update would change something else and
   restart hands onto what it ran before.
2. fetch (the tool environment): master is cloned fresh, never taken from a checkout on this machine, which may be
   stale or on a branch. pull (a checkout): `git pull --ff-only` of the branch it is on, which never loses a commit
   of the checkout's and stops the update where it cannot fast-forward.
3. commit: the commit that clone, or that checkout, holds: the one installed and the one the update reports.
4. constraints (the tool environment): uv.lock's versions, the ones master's tests ran on, as release.yml exports them
   for a release.
5. install (the tool environment): `uv tool install` of that commit from GitHub, on the very interpreter this hands'
   environment was made from: uv makes a new environment on any other, even one of the same version, under the
   running daemon. uv's record of the tool names the commit, not the clone, which is gone once the update ends, so
   `uv tool upgrade` still finds what it installed. sync (a checkout): `uv sync --locked`, hands rebuilt as the
   install does. Either builds hands, fritter with it, so it needs Go.
6. install-fritter and install-brain, each run by the hands just installed, so the fritter and the brain's Claude Code
   are the ones master carries and pins. One of them failing leaves master installed without it: the running hands
   is not restarted, while what starts from the environment from then on, its hooks and its own next start, is
   master's (Unfinished). install-fritter finding the claude it installed not first on the caller's PATH is no failure:
   it is the caller's shell, the brain's never has hands' bin first, so the update says it and goes on (Advised).
7. plugin-list, plugin-source, marketplace, plugin: only an enabled user plugin from this upstream GitHub
   marketplace follows master. Leave local, disabled and other registrations in place. The plugin is a directory
   (.claude-plugin/marketplace.json), so it is current only once Claude Code takes master's copy: the marketplace
   first, since an install from before the plugin was a plain directory holds an entry whose source is the removed
   command `hands plugin`, which `claude plugin update` would run and fail; then the plugin. A user who never
   installed the plugin has no user-scope entry in the list, and the two are not run for them. claude not found at
   all is said and gone past (Advised): there is no plugin to bring current.
8. rendered-plugins: the digest directories under the home's `plugins` that `hands plugin` rendered. Nothing reads
   them, so a failure to remove them is said and gone past (Advised), never a reason to leave hands unrestarted.
"""

import re
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from hands.daemon import readiness
from hands.daemon.starting import invocation
from hands.sessions import child, marketplace, waitstatus
from hands.sessions.child import Children
from hands.sessions.home import Home
from hands.sessions.hookconfig import PLUGIN_ID
from hands.sessions.payload import Rejected
from hands.sessions.wrapper import Installing

REPOSITORY = f"https://github.com/{marketplace.REPOSITORY}.git"
BRANCH = "master"
# The name `uv tool install` gives hands' environment in its tool directory: the package's.
TOOL = "hands"
COMMIT = re.compile(r"[0-9a-f]{40}")
# What `hands plugin` rendered its digest directories under, in the home: nothing writes or reads it any more, so its
# step goes with the ticket that removes it, hands-install-dye.uk8.
RENDERED = "plugins"


@dataclass(frozen=True)
class Tool:
    """hands runs from the uv tool environment, which the update replaces with master's."""


@dataclass(frozen=True)
class Checkout:
    """hands runs from the `.venv` of the checkout at `root`, which the update brings up to date."""

    root: Path


@dataclass(frozen=True)
class Unsupported:
    """hands runs from an environment that is neither the uv tool environment nor a checkout's own `.venv`."""


type Target = Tool | Checkout


def parse_target(prefix: Path, tool: Path) -> Target | Unsupported:
    """What the update brings current, from the environment hands runs from.

    [LAW:parse-dont-validate] the one place the environment is judged: everything after it matches on the Target and
    never asks where hands runs from again. A checkout is a project named hands whose `.venv` is `prefix`.
    """
    if prefix.resolve() == tool.resolve():
        return Tool()
    if prefix.name != ".venv":
        return Unsupported()
    root = prefix.parent
    try:
        project = tomllib.loads((root / "pyproject.toml").read_text()).get("project", {})
    except (OSError, tomllib.TOMLDecodeError):
        return Unsupported()
    return Checkout(root) if project.get("name") == TOOL else Unsupported()


class Step(StrEnum):
    """A step of the update, and how long its command has to finish before it is killed and the update stops: a clone,
    a build of hands with its fritter, and a download of the brain's Claude Code are minutes on a slow line; asking
    where uv keeps its tools, or git which commit it holds, is not."""

    limit: float

    def __new__(cls, value: str, limit: float) -> "Step":
        step = str.__new__(cls, value)
        step._value_ = value
        step.limit = limit
        return step

    WHERE = "where", 60
    FETCH = "fetch", 900
    PULL = "pull", 900
    COMMIT = "commit", 60
    CONSTRAINTS = "constraints", 300
    INSTALL = "install", 1800
    SYNC = "sync", 1800
    INSTALL_FRITTER = "install-fritter", 900
    INSTALL_BRAIN = "install-brain", 1800
    PLUGIN_LIST = "plugin-list", 120
    PLUGIN_SOURCE = "plugin-source", 120
    MARKETPLACE = "marketplace", 600
    PLUGIN = "plugin", 600
    RENDERED_PLUGINS = "rendered-plugins", 120


# What runs one step's command, in a directory and an environment, within the step's limit.
type Run = Callable[[Sequence[str], Path, Mapping[str, str], float], child.Outcome]


@dataclass(frozen=True)
class Taken:
    """One step taken, as the update's event records it: the step, the command it ran, and how it ended."""

    step: Step
    argv: tuple[str, ...]
    ended: str


@dataclass(frozen=True)
class Advised:
    """A step that did what it is for and found something of its caller's beside it, which the update says and goes on
    past: the step, and what it said of it."""

    step: Step
    said: str


@dataclass(frozen=True)
class Installed:
    """Every step ran and did what it is for: hands, its fritter, and the brain's Claude Code are the `target`'s at `sha`;
    `advised` is what any of them found of its caller's and went on past."""

    target: Target
    sha: str
    ran: tuple[Taken, ...]
    advised: tuple[Advised, ...]


@dataclass(frozen=True)
class Failed:
    """`step` failed, before hands was installed, for the reason `said` gives; `ran` is every step run, it last, and none
    after it ran."""

    step: Step
    said: str
    ran: tuple[Taken, ...]


@dataclass(frozen=True)
class Unfinished:
    """hands is installed from the `target` at `sha`, and `step`, after it, failed for the reason `said` gives: what starts
    from hands' environment from then on is the target's, short of what `step` installs. `ran` is every step run, it last, and none after it ran."""

    target: Target
    sha: str
    step: Step
    said: str
    ran: tuple[Taken, ...]


class _Stopped(Exception):
    def __init__(self, stopped: Failed | Unfinished) -> None:
        super().__init__(stopped.said)
        self.stopped = stopped


def failure(argv: Sequence[str], done: child.Outcome) -> str:
    """[LAW:one-source-of-truth] what a step's command did that was not what the step is for, as the update says it."""
    command = f"`{' '.join(argv)}`"
    match done:
        case child.Ran(ending=ended, out=out, err=err):
            return f"{command} {child.said(ended)}:\n{err.text()}{out.text()}"
        case child.NeverStarted() | child.Unreaped() | child.Lost():
            return f"{command} {child.said(done)}"


def exited(code: int) -> Callable[[child.Outcome], bool]:
    """A step's command that ran and exited `code`."""
    return lambda done: isinstance(done, child.Ran) and done.ending == waitstatus.Exited(code)


def failed_any_way(_done: child.Outcome) -> bool:
    """A step's command that failed, however it did: never started, ran and failed, or was never reaped."""
    return True


def install(
    home: Home, prefix: Path, runs_from: Path | None, caller: Mapping[str, str], work: Path, run: Run
) -> Installed | Failed | Unfinished:
    """Bring the code hands runs from, at `prefix`, up to date, as `parse_target` judges it, cloning master into `work`
    for the uv tool environment; or the step that failed. `runs_from` is the environment the running hands runs from,
    and its restart starts it again on, by its own word: None with none running, or one from before its heartbeat said. `caller` is the caller's
    environment, whose Claude Code config the plugin steps run under."""
    if home.application_marker.is_file():
        return Failed(Step.WHERE, "Update the installed app by opening the latest Hands.pkg.", ())
    ran: list[Taken] = []
    advised: list[Advised] = []
    # The target and commit installed, once the install step has put it in hands' environment, or the pull has put the
    # checkout's commit where hands runs from: a failure from then on is Unfinished.
    installed: tuple[Target, str] | None = None

    def ending(name: Step, said: str) -> _Stopped:
        return _Stopped(
            Failed(name, said, tuple(ran)) if installed is None else Unfinished(*installed, name, said, tuple(ran))
        )

    def ran_step(name: Step, argv: Sequence[str], cwd: Path, env: Mapping[str, str]) -> child.Outcome:
        """What the step's command did, recorded as it ran."""
        done = run(argv, cwd, env, name.limit)
        ran.append(Taken(name, tuple(argv), child.said(done.ending if isinstance(done, child.Ran) else done)))
        return done

    def judged(name: Step, argv: Sequence[str], done: child.Outcome) -> child.Ran:
        """What the step's command did, where it did what the step is for; it stops the update on anything else."""
        match done:
            case child.Ran(ending=waitstatus.Exited(code=0)):
                return done
            case _:
                raise ending(name, failure(argv, done))

    def step(name: Step, argv: Sequence[str], cwd: Path, env: Mapping[str, str] = caller) -> child.Ran:
        return judged(name, argv, ran_step(name, argv, cwd, env))

    def tried(name: Step, argv: Sequence[str], cwd: Path, past: Callable[[child.Outcome], bool]) -> None:
        """Run a step whose answer nothing after it reads: [LAW:types-are-the-program] a failure `past` takes, however it
        failed, is said and gone past; any other stops the update as a step's does."""
        match ran_step(name, argv, cwd, caller):
            case child.Ran(ending=waitstatus.Exited(code=0)):
                pass
            case child.Ran(ending=waitstatus.Exited(), err=err) as failed if past(failed):
                advised.append(Advised(name, err.text().strip()))
            case failed if past(failed):
                advised.append(Advised(name, failure(argv, failed)))
            case failed:
                raise ending(name, failure(argv, failed))

    def commit(cwd: Path, of: str) -> str:
        # [LAW:parse-dont-validate] the commit as git names it, or the step fails saying what git printed instead.
        sha = step(Step.COMMIT, ("git", "rev-parse", "--verify", "HEAD^{commit}"), cwd).out.text().strip()
        if not COMMIT.fullmatch(sha):
            raise ending(Step.COMMIT, f"git named the commit {of} is at as {sha!r}, not a commit's 40 hex digits")
        return sha

    clone, constraints = work / "cc-hands", work / "constraints.txt"
    try:
        tool = Path(step(Step.WHERE, ("uv", "tool", "dir"), work).out.text().strip()) / TOOL
        target = parse_target(prefix, tool)
        if isinstance(target, Unsupported):
            raise ending(
                Step.WHERE,
                f"this hands runs from {prefix}, which is neither {tool}, the uv tool environment the update installs master into, nor the .venv of a checkout of hands, so a restart would not run what it updated: run `hands update` with the hands `uv tool install` put on PATH, or from a checkout's own .venv",
            )
        if runs_from is not None and runs_from.resolve() != prefix.resolve():
            raise ending(
                Step.WHERE,
                f"the running hands runs from {runs_from}, not from {prefix}, the environment the update brings current, so the update would leave it running what it runs now: run hands from {prefix}",
            )
        match target:
            case Tool():
                step(
                    Step.FETCH,
                    (
                        "git",
                        "clone",
                        "--quiet",
                        "--filter=blob:none",
                        "--single-branch",
                        "--branch",
                        BRANCH,
                        REPOSITORY,
                        str(clone),
                    ),
                    work,
                )
                sha = commit(clone, BRANCH)
                step(
                    Step.CONSTRAINTS,
                    (
                        "uv",
                        "export",
                        "--quiet",
                        "--frozen",
                        "--no-dev",
                        "--no-emit-project",
                        "--no-hashes",
                        "--format",
                        "requirements.txt",
                        "-o",
                        str(constraints),
                    ),
                    clone,
                )
                # The interpreter itself, not its version: uv keeps an environment in place only on the one it was made from
                # (measured, uv 0.12.15: `--python 3.12` found another 3.12 and made a new environment).
                step(
                    Step.INSTALL,
                    (
                        "uv",
                        "tool",
                        "install",
                        *(("--torch-backend", "cpu") if sys.platform == "linux" else ()),
                        "--reinstall-package",
                        TOOL,
                        "--python",
                        made_from(),
                        "--constraints",
                        str(constraints),
                        f"{TOOL} @ git+{REPOSITORY}@{sha}",
                    ),
                    work,
                )
                installed = (target, sha)
            case Checkout(root=root):
                step(Step.PULL, ("git", "pull", "--quiet", "--ff-only"), root)
                sha = commit(root, "the checkout")
                # The checkout's source is hands' own, editable in its .venv: the pull is what a start runs from now, so a
                # sync that fails after it leaves the checkout's commit in place beside an environment not brought to it.
                installed = (target, sha)
                step(Step.SYNC, ("uv", "sync", "--locked", "--reinstall-package", TOOL), root)
        # Run by the interpreter the install just filled, so each is the target's own command.
        tried(Step.INSTALL_FRITTER, invocation(home, "install-fritter"), work, exited(Installing.UNFOUND))
        step(Step.INSTALL_BRAIN, invocation(home, "install-brain"), work)
        # [LAW:one-source-of-truth] hands check's own command, environment, and reading of the list: the plugin is
        # installed for the user or it is not; no claude at all is no plugin.
        under = readiness.plugin_environment(home, caller)
        match ran_step(Step.PLUGIN_LIST, readiness.PLUGIN_LIST, work, under):
            case child.NeverStarted() | child.Ran(ending=waitstatus.Exited(code=127)) as absent:
                # No claude that runs, none on PATH, one that is not executable, or a shim that found none (a shell's
                # 127), is no plugin to bring current.
                advised.append(Advised(Step.PLUGIN_LIST, f"`claude` {child.said(absent)}"))
                held = False
            case listing:
                try:
                    held = marketplace.remote_install(judged(Step.PLUGIN_LIST, readiness.PLUGIN_LIST, listing).out.data)
                except Rejected as error:
                    raise ending(
                        Step.PLUGIN_LIST, f"`claude plugin list --json` printed what hands cannot read: {error}"
                    ) from None
        if held:
            sources = step(Step.PLUGIN_SOURCE, ("claude", *marketplace.LIST), work, env=under)
            try:
                held = marketplace.upstream(sources.out.data)
            except Rejected as error:
                raise ending(Step.PLUGIN_SOURCE, f"Cannot read the plugin marketplace source: {error}") from None
            if not held:
                advised.append(Advised(Step.PLUGIN_SOURCE, "Left the other plugin source in place."))
        if held:
            step(Step.MARKETPLACE, ("claude", "plugin", "marketplace", "update", marketplace.NAME), work, env=under)
            step(Step.PLUGIN, ("claude", "plugin", "update", PLUGIN_ID, "--scope", "user"), work, env=under)
        tried(Step.RENDERED_PLUGINS, ("rm", "-rf", str(home.root / RENDERED)), work, failed_any_way)
    except _Stopped as stopped:
        return stopped.stopped
    return Installed(target, sha, tuple(ran), tuple(advised))


def made_from() -> str:
    """The interpreter this hands' environment was made from: Python's own name for it, which typeshed does not declare."""
    return cast(str, vars(sys)["_base_executable"])


def run(children: Children, argv: Sequence[str], cwd: Path, env: Mapping[str, str], limit: float) -> child.Outcome:
    """Run `argv` in `cwd` within `limit`, with nothing to read and no terminal to ask on, and what it did. Apart: what a
    command prints to its output is what the update reads, a path or a commit, and a warning on its errors is no part of
    that."""
    # git asks for a login on the terminal when a fetch is refused; the brain's has nobody at it.
    return children.run_blocking(*argv, limit=limit, cwd=cwd, env={**env, "GIT_TERMINAL_PROMPT": "0"})
