"""What a turn changed in the repository it ran in, read from git without disturbing it."""

import asyncio
import gc
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Literal, NoReturn, override

import pytest
from conftest import RealWall, events, patient
from fakechildren import Programs, exited
from fixtures.sessionregistry import new_sessions
from loguru import logger

from hands.clock import SYSTEM
from hands.core import status
from hands.core.delta import Branched, Delta, PullRequested, Pushed
from hands.core.effects import SessionGone, Summarise, ToldByRecord, ToldByStop
from hands.core.events import Dequeued, Ended, Joined, Prompted, Read, StatusReported, Stopped, Taken, Unqueued
from hands.core.session import Membership, Opened, PromptId, RequestId, SessionId
from hands.core.status import Report, Stamp
from hands.sessions.audit import Entry, Record
from hands.sessions.child import Children, ChildrenOn, SpawnedChildren
from hands.sessions.delta import (
    BASELINING,
    HELD,
    MOST_COMMITS,
    MOST_LINES,
    PATIENCE,
    SPARE,
    Asked,
    Baseline,
    Capture,
    Deltas,
    Standing,
    Unread,
)
from hands.sessions.registry import Sessions
from hands.sessions.wide import WideEvent

# When hands heard a Stop, on the clock Claude Code stamps a status with.
STOP_HEARD = Stamp(1500)
STOP_REQUEST = RequestId("stop")

SID = SessionId("s1")


class Breaks:
    """A repository reader that fails at both ends, which neither end of a turn may be made to care about."""

    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        raise RuntimeError("there is nowhere to put a scratch index")

    async def compare(self, session: SessionId, again: bool) -> None:
        raise RuntimeError("git is on fire")

    async def taken(self, session: SessionId) -> Delta:
        return Delta()


def attached(tmp_path: Path) -> Sessions:
    return new_sessions(clock=SYSTEM, changes=Breaks())


def git(repo: Path, *args: str) -> str:
    return subprocess.run(("git", "-C", str(repo), *args), capture_output=True, text=True, check=True).stdout.strip()


def repo(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    git(root.parent, "init", "-q", str(root))
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "Test")
    (root / "a.py").write_text("x = 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "first")
    return root


async def turn(on: ChildrenOn, root: Path, work: object = None, record: list[Entry] | None = None) -> Delta:
    """One turn, its git the children `on` makes: take the baseline of where the repository is, let `work` happen, then read
    what changed, writing its audit line to `record`."""
    deltas = patient(Deltas, (record if record is not None else []).append, on)
    await deltas.snapshot(SID, root)
    if callable(work):
        work()
    await deltas.compare(SID, again=False)
    return await deltas.taken(SID)


# git asked about a directory no repository holds, as it answers outside one and in a directory that is not there.
OUTSIDE_A_REPOSITORY = exited(128, err=b"fatal: not a git repository (or any of the parent directories): .git\n")


def readings(record: list[Entry]) -> list[WideEvent]:
    """The event of each reading in record, in the order they ended."""
    return [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.read"]


@pytest.mark.outside
async def test_a_turn_whose_only_change_came_from_a_shell_command_names_the_file_it_changed(tmp_path: Path) -> None:
    """The done bar. A formatter, a code generator, or a `sed` leaves no `Edited` step to name what it did."""
    root = repo(tmp_path)
    delta = await turn(SpawnedChildren, root, lambda: (root / "a.py").write_text("x = 1\ny = 2\n"))
    assert [(file.path, file.added, file.removed) for file in delta.files] == [("a.py", 1, 0)]
    assert "y = 2" in delta.patch
    assert delta  # there is something to tell


@pytest.mark.outside
async def test_a_file_a_turn_created_is_named_even_though_git_was_never_told_about_it(tmp_path: Path) -> None:
    """A code generator writes files nobody adds. `git stash create` holds none of them, which is why this does not use it."""
    root = repo(tmp_path)
    delta = await turn(SpawnedChildren, root, lambda: (root / "generated.py").write_text("# made by a generator\n"))
    assert [file.path for file in delta.files] == ["generated.py"]


@pytest.mark.outside
async def test_a_file_the_repository_ignores_is_not_a_result(tmp_path: Path) -> None:
    root = repo(tmp_path)
    (root / ".gitignore").write_text("*.log\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "ignore logs")
    delta = await turn(SpawnedChildren, root, lambda: (root / "noise.log").write_text("chatter\n"))
    assert delta.files == ()
    assert not delta


@pytest.mark.outside
async def test_a_commit_the_turn_made_is_named_and_the_work_in_it_is_still_the_turn_s(tmp_path: Path) -> None:
    """Committed work is still what the turn did: the delta is against where the turn began, not against HEAD."""
    root = repo(tmp_path)

    def commit() -> None:
        (root / "a.py").write_text("x = 2\n")
        git(root, "add", "-A")
        git(root, "commit", "-qm", "tidy up")

    delta = await turn(SpawnedChildren, root, commit)
    assert [commit.subject for commit in delta.commits] == ["tidy up"]
    assert [file.path for file in delta.files] == ["a.py"]


@pytest.mark.outside
async def test_work_already_in_the_tree_before_the_turn_is_not_the_turn_s(tmp_path: Path) -> None:
    """The baseline holds the working tree as it stood, so what was already changed is not reported as done now."""
    root = repo(tmp_path)
    (root / "a.py").write_text("x = 1\nleft over from before\n")
    delta = await turn(SpawnedChildren, root)
    assert not delta
    assert delta.files == ()


@pytest.mark.outside
async def test_a_turn_that_changed_nothing_has_nothing_to_tell(tmp_path: Path) -> None:
    assert not await turn(SpawnedChildren, repo(tmp_path))


@pytest.mark.outside
async def test_reading_a_repository_leaves_it_exactly_as_it_was_found(tmp_path: Path) -> None:
    """[LAW:effects-at-boundaries] reading what a turn did must never be something the user has to undo.

    Read over a repository with work in progress, which is the state that has something to lose: a modified
    file, a staged file, and an untracked one. Nothing here may stage, stash, commit, or revert any of them.
    """
    root = repo(tmp_path)
    (root / "a.py").write_text("x = 1\nuncommitted\n")
    (root / "staged.py").write_text("half done\n")
    git(root, "add", "staged.py")
    (root / "scratch.py").write_text("not git's yet\n")
    before = (
        git(root, "status", "--porcelain"),
        git(root, "rev-parse", "HEAD"),
        git(root, "stash", "list"),
        git(root, "diff"),
        git(root, "diff", "--cached"),
    )
    index = (root / ".git" / "index").read_bytes()

    await turn(SpawnedChildren, root)

    assert (root / ".git" / "index").read_bytes() == index, "the repository's own index was written to"
    assert (
        git(root, "status", "--porcelain"),
        git(root, "rev-parse", "HEAD"),
        git(root, "stash", "list"),
        git(root, "diff"),
        git(root, "diff", "--cached"),
    ) == before
    assert (root / "a.py").read_text() == "x = 1\nuncommitted\n"
    assert (root / "scratch.py").read_text() == "not git's yet\n"


def published(tmp_path: Path) -> Path:
    """A repository with a remote it has pushed its trunk to, as one a session opens pull requests from."""
    root = repo(tmp_path)
    git(tmp_path, "init", "-q", "--bare", str(tmp_path / "remote.git"))
    git(root, "remote", "add", "origin", str(tmp_path / "remote.git"))
    git(root, "push", "-q", "-u", "origin", "HEAD")
    return root


def forge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str) -> Path:
    """A `gh` on the PATH that answers every question with what `answering` last set, `answer` until then, and writes
    down what it was asked."""
    bin = tmp_path / "bin"
    bin.mkdir()
    asked = tmp_path / "asked"
    gh = bin / "gh"
    gh.write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(asked))}\ncat {shlex.quote(str(tmp_path / "answer"))}\n')
    gh.chmod(0o755)
    answering(tmp_path, answer)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    return asked


def answering(tmp_path: Path, answer: str) -> None:
    """What the forge answers from now on: set inside a turn, as `gh pr create` opens a pull request inside one, so its
    stamp falls between the turn's baseline and its end on any machine, however slow."""
    (tmp_path / "answer").write_text(answer)


def stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.outside
async def test_a_push_no_step_recorded_is_read_from_the_remote_tracking_ref_git_logged_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`git commit -m x && git push` carries no push operation, and the remote-tracking ref says it anyway."""
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "[]")

    def push() -> None:
        (root / "a.py").write_text("x = 2\n")
        git(root, "commit", "-qam", "tidy")
        git(root, "push", "-q")

    delta = await turn(SpawnedChildren, root, push)
    assert delta.changes == (Pushed(git(root, "branch", "--show-current")),)


@pytest.mark.outside
async def test_a_fetch_moves_the_same_ref_and_is_not_heard_as_a_push(tmp_path: Path) -> None:
    root = published(tmp_path)
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(tmp_path / "remote.git"), str(other))
    git(other, "config", "user.email", "t@example.com")
    git(other, "config", "user.name", "Test")
    git(other, "commit", "-q", "--allow-empty", "-m", "someone else")
    git(other, "push", "-q")
    delta = await turn(SpawnedChildren, root, lambda: git(root, "fetch", "-q"))
    assert delta.changes == ()


@pytest.mark.outside
async def test_a_branch_the_turn_made_is_read_from_the_branches_the_baseline_did_not_hold(tmp_path: Path) -> None:
    """`checkout -b` inside a compound command is the one Claude Code nearly never records."""
    root = repo(tmp_path)
    delta = await turn(SpawnedChildren, root, lambda: git(root, "checkout", "-q", "-b", "feature/narration"))
    assert delta.changes == (Branched("feature/narration", "created branch"),)
    assert delta  # a new branch alone is something to tell


@pytest.mark.outside
async def test_a_pull_request_opened_from_a_branch_the_turn_pushed_is_read_from_the_forge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`gh pr create` writes nothing in the repository, so the forge is the one witness — and a pull request the
    branch had before the turn is not the turn's."""
    root = published(tmp_path)
    asked = forge(tmp_path, monkeypatch, "[]")

    def open_one() -> None:
        git(root, "checkout", "-q", "-b", "fix")
        git(root, "push", "-q", "-u", "origin", "fix")
        now, before = datetime.now(UTC), datetime.now(UTC) - timedelta(days=1)
        answering(
            tmp_path,
            f'[{{"number": 7, "url": "https://x/7", "createdAt": "{stamp(now)}"}}, {{"number": 3, "url": "https://x/3", "createdAt": "{stamp(before)}"}}]',
        )

    delta = await turn(SpawnedChildren, root, open_one)
    assert delta.changes == (
        Branched("fix", "created branch"),
        Pushed("fix"),
        PullRequested(7, "https://x/7", "created"),
    )
    assert asked.read_text().split() == [
        "pr",
        "list",
        "--head",
        "fix",
        "--author",
        "@me",
        "--state",
        "all",
        "--json",
        "number,url,createdAt",
    ]


@pytest.mark.outside
async def test_the_forge_is_not_asked_about_a_turn_that_pushed_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    asked = forge(tmp_path, monkeypatch, "[]")

    def commit() -> None:
        (root / "a.py").write_text("x = 2\n")
        git(root, "commit", "-qam", "tidy")

    await turn(SpawnedChildren, root, commit)
    assert not asked.exists()


@pytest.mark.outside
async def test_a_forge_that_answers_in_a_shape_hands_does_not_read_costs_the_pull_request_and_not_the_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "not json")
    delta = await turn(
        SpawnedChildren,
        root,
        lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
    )
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))


def cloned(tmp_path: Path) -> Path:
    """A clone of a published repository, which knows the branch its remote's HEAD follows."""
    published(tmp_path)
    return clone(tmp_path, "clone")


def clone(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    git(tmp_path, "clone", "-q", str(tmp_path / "remote.git"), str(root))
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "Test")
    return root


def slow_forge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    bin = tmp_path / "bin"
    bin.mkdir()
    gh = bin / "gh"
    gh.write_text(f"#!/bin/sh\nsleep {seconds}\necho '[]'\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.outside
async def test_a_branch_made_and_pushed_in_another_worktree_is_not_this_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worktrees share every branch and remote-tracking ref; only the one checked out here is this session's."""
    root = published(tmp_path)
    asked = forge(tmp_path, monkeypatch, "[]")
    beside = tmp_path / "beside"

    def elsewhere() -> None:
        git(root, "worktree", "add", "-q", "-b", "theirs", str(beside))
        git(beside, "push", "-q", "-u", "origin", "theirs")

    delta = await turn(SpawnedChildren, root, elsewhere)
    assert delta.changes == ()
    assert not asked.exists()


@pytest.mark.outside
async def test_checking_out_a_branch_the_remote_already_had_is_not_making_one(tmp_path: Path) -> None:
    root = cloned(tmp_path)
    git(tmp_path / "work", "push", "-q", "origin", "HEAD:theirs")
    git(root, "fetch", "-q")
    delta = await turn(SpawnedChildren, root, lambda: git(root, "checkout", "-q", "theirs"))
    assert delta.changes == ()


@pytest.mark.outside
async def test_renaming_a_branch_is_not_making_one(tmp_path: Path) -> None:
    """A rename carries the log of the branch it renamed, and that branch was made before the turn began."""
    root = repo(tmp_path)
    git(root, "checkout", "-q", "-b", "old")
    await asyncio.sleep(1.1)  # git logs to the second
    delta = await turn(SpawnedChildren, root, lambda: git(root, "branch", "-m", "old", "new"))
    assert delta.changes == ()


@pytest.mark.outside
async def test_a_push_the_turn_followed_with_a_pull_is_still_a_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = cloned(tmp_path)
    forge(tmp_path, monkeypatch, "[]")
    other = clone(tmp_path, "other")
    git(root, "checkout", "-q", "-b", "fix")

    def push_then_pull() -> None:
        git(root, "push", "-q", "-u", "origin", "fix")
        git(other, "fetch", "-q")
        git(other, "checkout", "-q", "fix")
        git(other, "commit", "-q", "--allow-empty", "-m", "someone else")
        git(other, "push", "-q")
        git(root, "pull", "-q")

    delta = await turn(SpawnedChildren, root, push_then_pull)
    assert Pushed("fix") in delta.changes


@pytest.mark.outside
async def test_one_branch_pushed_to_two_remotes_is_one_push_and_one_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    git(tmp_path, "init", "-q", "--bare", str(tmp_path / "fork.git"))
    git(root, "remote", "add", "fork", str(tmp_path / "fork.git"))
    asked = forge(tmp_path, monkeypatch, "[]")

    def push_twice() -> None:
        git(root, "checkout", "-q", "-b", "fix")
        git(root, "push", "-q", "origin", "fix")
        git(root, "push", "-q", "fork", "fix")

    delta = await turn(SpawnedChildren, root, push_twice)
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    assert len(asked.read_text().splitlines()) == 1


@pytest.mark.outside
async def test_the_forge_is_not_asked_about_a_push_to_the_default_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No pull request is opened from the branch the remote's HEAD follows, and it is where most pushes go."""
    root = cloned(tmp_path)
    asked = forge(tmp_path, monkeypatch, "[]")

    def push() -> None:
        git(root, "commit", "-q", "--allow-empty", "-m", "tidy")
        git(root, "push", "-q")

    record: list[Entry] = []
    delta = await turn(SpawnedChildren, root, push, record)
    assert delta.changes == (Pushed(git(root, "branch", "--show-current")),)
    assert not asked.exists()
    assert [event.facts["forge"] for event in readings(record)] == ["unasked"]


@pytest.mark.outside
async def test_a_slow_forge_costs_the_turn_its_pull_request_and_never_its_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The narrator waits for the whole reading at once, so the forge is asked beside the tree and inside that wait."""
    root = published(tmp_path)
    slow_forge(tmp_path, monkeypatch, 10)

    def commit_and_push() -> None:
        git(root, "checkout", "-q", "-b", "fix")
        git(root, "commit", "-q", "--allow-empty", "-m", "tidy")
        git(root, "push", "-q", "-u", "origin", "fix")

    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Deltas, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    commit_and_push()
    await deltas.compare(SID, again=False)
    # The forge's budget is the narrator's patience less SPARE, spent here while gh is still being waited on.
    asked = PATIENCE - SPARE
    await clock.sleeping(asked)
    clock.advance(asked)
    delta = await deltas.taken(SID)
    assert [commit.subject for commit in delta.commits] == ["tidy"]
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    [read] = readings(record)
    assert (read.facts["forge"], read.facts["forge_seconds"]) == ("unanswered", asked)


@pytest.mark.outside
async def test_a_forge_that_refuses_is_told_apart_from_a_slow_one_and_nothing_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remote that is not GitHub, or a gh not signed in: gh says no at once, and that is not a failure of hands."""
    from loguru import logger

    root = published(tmp_path)
    bin = tmp_path / "bin"
    bin.mkdir()
    (bin / "gh").write_text("#!/bin/sh\necho 'none of the git remotes point to a known GitHub host' >&2\nexit 1\n")
    (bin / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    record: list[Entry] = []
    try:
        delta = await turn(
            SpawnedChildren,
            root,
            lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
            record,
        )
    finally:
        logger.remove(sink)
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    assert [event.facts["forge"] for event in readings(record)] == ["refused"]
    assert errors == []


@pytest.mark.outside
async def test_a_gh_that_could_not_be_started_is_told_apart_from_a_forge_that_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    bin = tmp_path / "bin"
    bin.mkdir()
    # Found on PATH, and no program the OS will run: its interpreter is not there.
    (bin / "gh").write_text("#!/nonexistent/hands-no-such-shell\n")
    (bin / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    record: list[Entry] = []
    delta = await turn(
        SpawnedChildren,
        root,
        lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
        record,
    )
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    assert [event.facts["forge"] for event in readings(record)] == ["unstarted"]
    # Said once, by the event of the gh that was tried, which the terminal shows.
    [unstarted] = [event for event in events(record, "child.run") if event.facts["program"] == str(bin / "gh")]
    assert unstarted.outcome == "failed"
    assert str(unstarted.error).startswith(f"{bin / 'gh'} could not be started: ")


@pytest.mark.outside
async def test_a_gh_ended_by_a_signal_gave_no_answer_and_is_not_a_forge_that_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    bin = tmp_path / "bin"
    bin.mkdir()
    (bin / "gh").write_text("#!/bin/sh\nkill -KILL $$\n")
    (bin / "gh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    record: list[Entry] = []
    delta = await turn(
        SpawnedChildren,
        root,
        lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
        record,
    )
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    assert [event.facts["forge"] for event in readings(record)] == ["unanswered"]
    [gh] = [
        entry
        for entry in record
        if isinstance(entry, WideEvent)
        and entry.event == "child.run"
        and Path(str(entry.facts["program"])).name == "gh"
    ]
    assert (gh.facts["ending"], gh.facts["signal"]) == ("signalled", "SIGKILL")


@pytest.mark.outside
async def test_a_machine_with_no_gh_has_no_forge_to_ask_and_nothing_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loguru import logger

    root = published(tmp_path)
    which = await asyncio.create_subprocess_exec("which", "git", stdout=asyncio.subprocess.PIPE)
    found, _ = await which.communicate()
    assert which.returncode == 0
    git_dir = Path(found.decode().strip()).parent
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "git").symlink_to(git_dir / "git")
    monkeypatch.setenv("PATH", str(bare))
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    record: list[Entry] = []
    try:
        delta = await turn(
            SpawnedChildren,
            root,
            lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
            record,
        )
    finally:
        logger.remove(sink)
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))
    assert [event.facts["forge"] for event in readings(record)] == ["absent"]
    assert errors == []


@pytest.mark.outside
async def test_a_pull_request_stamped_with_no_zone_is_not_told_and_costs_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, '[{"number": 7, "url": "https://x/7", "createdAt": "2099-01-01T00:00:00"}]')
    delta = await turn(
        SpawnedChildren,
        root,
        lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
    )
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))


@pytest.mark.outside
async def test_each_reading_is_one_audit_line_with_what_it_found_and_what_the_forge_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "[]")

    def open_one() -> None:
        git(root, "checkout", "-q", "-b", "fix")
        git(root, "commit", "-q", "--allow-empty", "-m", "tidy")
        git(root, "push", "-q", "-u", "origin", "fix")
        answering(tmp_path, f'[{{"number": 7, "url": "https://x/7", "createdAt": "{stamp(datetime.now(UTC))}"}}]')

    record: list[Entry] = []
    await turn(SpawnedChildren, root, open_one, record)
    [read] = readings(record)
    assert (read.outcome, read.counts) == ("ok", {"commits": 1, "files": 0, "git_unanswered": 0, "git_unrun": 0})
    assert (read.facts["session"], read.facts["reading"], read.facts["forge"]) == (SID, "read", "answered")
    assert read.facts["changes"] == (
        Branched("fix", "created branch"),
        Pushed("fix"),
        PullRequested(7, "https://x/7", "created"),
    )


async def test_a_turn_outside_a_repository_is_one_unbaselined_reading_that_counts_nothing_and_asks_no_forge(
    tmp_path: Path,
) -> None:
    record: list[Entry] = []
    # A gh asked is the test's mistake: the fake stands in for none.
    await turn(Programs({"git": OUTSIDE_A_REPOSITORY}), tmp_path, None, record)
    [read] = readings(record)
    assert (read.outcome, read.facts["reading"], read.counts) == (
        "ok",
        "unbaselined",
        {"commits": 0, "files": 0, "git_unanswered": 0, "git_unrun": 0},
    )
    assert "forge" not in read.facts
    assert "index" not in read.facts


@pytest.mark.outside
async def test_a_reading_says_which_index_its_snapshot_started_from_and_counts_zero_where_nothing_changed(
    tmp_path: Path,
) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    await turn(SpawnedChildren, root, None, record)
    [baseline] = [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]
    [read] = readings(record)
    assert (baseline.outcome, baseline.facts) == (
        "ok",
        {"session": SID, "index": "copied", "baselined": True, "captures_seconds": 0.0},
    )
    assert (read.outcome, read.counts) == ("ok", {"commits": 0, "files": 0, "git_unanswered": 0, "git_unrun": 0})
    assert read.facts == {
        "session": SID,
        "reading": "read",
        "index": "copied",
        "changes": (),
        "forge": "unasked",
        "forge_seconds": 0.0,
    }
    # Two units of work, neither opened inside the other: two traces.
    assert baseline.trace_id != read.trace_id


@pytest.mark.outside
async def test_a_repository_with_no_index_yet_is_snapshotted_from_an_empty_one_and_says_why(tmp_path: Path) -> None:
    root = tmp_path / "work"
    git(tmp_path, "init", "-q", str(root))
    (root / "a.py").write_text("x = 1\n")
    record: list[Entry] = []
    await turn(SpawnedChildren, root, lambda: (root / "b.py").write_text("y = 2\n"), record)
    [baseline] = [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]
    [read] = readings(record)
    assert baseline.facts["index"] == read.facts["index"] == "empty"
    assert "No such file" in str(baseline.facts["index_error"])
    assert read.counts == {"commits": 0, "files": 1, "git_unanswered": 0, "git_unrun": 0}


@pytest.mark.outside
async def test_a_session_whose_directory_is_gone_is_not_logged_as_git_failing_to_start(tmp_path: Path) -> None:
    from loguru import logger

    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    try:
        await turn(SpawnedChildren, tmp_path / "gone")
    finally:
        logger.remove(sink)
    assert errors == []


async def test_a_session_that_works_outside_a_repository_is_told_by_its_steps_alone(tmp_path: Path) -> None:
    """[LAW:no-silent-failure] not every session is in a repository, and that is not a failure to report."""
    plain = tmp_path / "plain"
    plain.mkdir()
    assert not await turn(
        Programs({"git": OUTSIDE_A_REPOSITORY}), plain, lambda: (plain / "a.txt").write_text("hello\n")
    )


async def test_a_directory_that_is_not_there_is_told_by_its_steps_alone(tmp_path: Path) -> None:
    assert not await turn(
        Programs({"git": exited(128, err=b"fatal: cannot change to 'never-existed': No such file or directory\n")}),
        tmp_path / "never-existed",
    )


async def test_a_turn_stopping_with_no_baseline_before_it_reads_nothing(tmp_path: Path) -> None:
    """The daemon started in the middle of a turn: there is no beginning to compare against, so there is no delta, and no
    git is asked: the fake stands in for none."""
    deltas = patient(Deltas, lambda _entry: None, Programs())
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)


@pytest.mark.outside
async def test_a_delta_is_told_once_and_never_twice(tmp_path: Path) -> None:
    """A delta told is a delta spent; the next turn's is the next turn's."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("x = 3\n")
    await deltas.compare(SID, again=False)
    assert await deltas.taken(SID)
    assert not await deltas.taken(SID)


@pytest.mark.outside
async def test_an_edit_that_keeps_a_files_size_and_second_is_still_told(tmp_path: Path) -> None:
    """Git trusts a file whose stat matches its index entry unless the file is as new as the index itself. Pinned
    here to the one second the commit, the index and the edit all share, which a fast turn lands in by chance."""
    root = repo(tmp_path)
    # The edit changes ctime, which a real turn inside the same second leaves in that second too.
    git(root, "config", "core.trustctime", "false")
    second = time.time() - 100
    os.utime(root / "a.py", (second, second))
    git(root, "update-index", "--refresh")
    os.utime(root / ".git" / "index", (second, second))
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("x = 3\n")
    os.utime(root / "a.py", (second, second))
    await deltas.compare(SID, again=False)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["a.py"]


@pytest.mark.outside
async def test_a_new_turn_reads_against_its_own_beginning_and_not_the_one_before(tmp_path: Path) -> None:
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("first turn\n")
    await deltas.compare(SID, again=False)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["a.py"]

    await deltas.snapshot(SID, root)
    (root / "b.py").write_text("second turn\n")
    await deltas.compare(SID, again=False)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["b.py"]


@pytest.mark.outside
async def test_a_turn_that_stops_again_tells_only_what_it_changed_after_its_first_stop(tmp_path: Path) -> None:
    """Another Stop hook blocked the first Stop and Claude went on, with no prompt to baseline from: the second part is read
    against where the first part's reading found the repository, so each change is told once."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("first part\n")
    await deltas.compare(SID, again=False)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["a.py"]

    (root / "b.py").write_text("second part\n")
    await deltas.compare(SID, again=True)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["b.py"]


@pytest.mark.outside
async def test_a_turn_no_prompt_baselined_is_not_read_against_where_the_turn_before_ended(tmp_path: Path) -> None:
    """Between the two, the user may have edited by hand or pulled for hours: none of it is this turn's."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("first turn\n")
    await deltas.compare(SID, again=False)
    assert await deltas.taken(SID)

    (root / "b.py").write_text("by hand, or another session's\n")
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)


@pytest.mark.outside
async def test_a_prompt_and_a_stop_through_the_daemon_read_what_the_turn_changed(tmp_path: Path) -> None:
    """End to end through the parts that decide it: the reducer emits, the registry performs, in that order.

    The turn here is what the ticket is for — a shell command changed a file and no step in the transcript
    says so — and the delta is ready before the turn is ever handed over to be summarised.
    """
    from hands.core.events import Joined, Prompted, Stopped
    from hands.core.session import Membership

    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    sessions = new_sessions(clock=SYSTEM, changes=deltas)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=root, transcript=tmp_path / "t.jsonl"), "startup"))

    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    sed = await asyncio.create_subprocess_exec("sed", "-i", "", "s/x = 1/x = 99/", str(root / "a.py"))
    assert await sed.wait() == 0
    await sessions.apply(
        Stopped(SID, "Done.", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
    )

    # The story is queued, and by the time anyone takes it the delta is already read and waiting.
    story = await sessions.story()
    assert story.session == SID
    delta = await deltas.taken(SID)
    assert [(file.path, file.added, file.removed) for file in delta.files] == [("a.py", 1, 1)]
    assert "x = 99" in delta.patch


@pytest.mark.outside
async def test_a_baseline_that_would_cost_more_than_the_hook_can_afford_is_not_taken(tmp_path: Path) -> None:
    """A baseline is taken as the turn it opens is already at work, so one past its budget holds that turn's own changes.
    A repository too slow to baseline has its turn told without."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren, baselining=0.0)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("changed\n")
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)


@pytest.mark.outside
async def test_a_stop_waits_for_none_of_the_reading_it_starts(tmp_path: Path) -> None:
    """The turn's telling is queued right after this, and a reading that is slow, that fails, or whose hook
    gives up must cost the turn its delta and never its telling."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("changed by something\n")
    start = time.perf_counter()
    await deltas.compare(SID, again=False)
    assert time.perf_counter() - start < 0.01, "the stop path waited for git"
    # And the reading still arrives, for whoever comes to take it.
    assert [file.path for file in (await deltas.taken(SID)).files] == ["a.py"]


# A loop that ends while a reading runs: asyncio.run cancels every task at once, the reading's included, wherever its
# git happens to be, from being spawned to being read. Run in a process of its own, since a loop that never closes
# would take the test run down with it.
SHUT_DOWN = """
import asyncio, os, sys, time
from pathlib import Path
from hands.clock import SYSTEM
from hands.sessions.child import SpawnedChildren
from hands.sessions.delta import Deltas

root = Path(sys.argv[1])

async def ends(after: float) -> None:
    deltas = Deltas(record=lambda _entry: None, inherited=os.environ, children=SpawnedChildren(SYSTEM, lambda _entry: None))
    await deltas.snapshot("s", root)
    (root / "a.py").write_text(f"x = {after}\\n")
    await deltas.compare("s", again=False)
    await asyncio.sleep(after)
    raise RuntimeError(time.monotonic())

slowest = 0.0
for step in range(30):
    try:
        asyncio.run(ends(step * 0.002))
    except RuntimeError as ended:
        slowest = max(slowest, time.monotonic() - ended.args[0])
    try:
        os.waitpid(-1, os.WNOHANG)
        sys.exit(f"a git was left unreaped when the loop ended {step * 2}ms into a reading")
    except ChildProcessError:
        pass
print(slowest)
"""


@pytest.mark.outside
def test_a_loop_ended_mid_reading_kills_and_reaps_its_git_and_closes(tmp_path: Path) -> None:
    """The daemon's shutdown cancels a reading wherever it is, and must not then wait for ever on a git it spawned.

    Python 3.12's asyncio subprocesses did: cancelled while starting, they waited for an exit nothing would deliver."""
    root = repo(tmp_path)
    try:
        ran = subprocess.run((sys.executable, "-c", SHUT_DOWN, str(root)), capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise AssertionError("a loop ended mid-reading never finished closing") from None
    assert ran.returncode == 0, ran.stderr[-2000:]
    assert float(ran.stdout) < 1.0, f"the slowest loop took {ran.stdout.strip()}s to close"


@pytest.mark.outside
async def test_two_turns_that_stop_before_either_is_told_keep_their_own_changes(tmp_path: Path) -> None:
    """The narrator summarises one turn at a time and takes seconds over each, so a session can stop twice
    before the first is told. Told the newer delta, the first turn would be given results it never had."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)

    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("turn one\n")
    await deltas.compare(SID, again=False)

    await deltas.snapshot(SID, root)
    (root / "second.py").write_text("turn two\n")
    await deltas.compare(SID, again=False)

    assert [file.path for file in (await deltas.taken(SID)).files] == ["first.py"]
    assert [file.path for file in (await deltas.taken(SID)).files] == ["second.py"]


@pytest.mark.outside
async def test_a_turn_that_stops_with_nothing_to_read_still_takes_its_place_in_the_order(tmp_path: Path) -> None:
    """One reading is made for every turn that stops, so every telling takes exactly one and the two stay in
    step. A stop that reads nothing must still leave something to take, or every later turn is told the one
    before's changes."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.compare(SID, again=False)  # no baseline: the daemon started in the middle of this turn

    await deltas.snapshot(SID, root)
    (root / "later.py").write_text("a later turn\n")
    await deltas.compare(SID, again=False)

    assert not await deltas.taken(SID)
    assert [file.path for file in (await deltas.taken(SID)).files] == ["later.py"]


async def test_a_reading_that_fails_outright_still_lets_the_turn_be_told(tmp_path: Path) -> None:
    """[LAW:no-silent-failure] the effect queued after the reading is the one that has the turn spoken at all.

    Without this the turn is never told and nothing says why: the user simply stops hearing about a session.
    """
    sessions = attached(tmp_path)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=tmp_path, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(
        Stopped(SID, "Done.", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
    )
    story = await asyncio.wait_for(sessions.story(), 2.0)
    assert isinstance(story, Summarise)
    assert story.session == SID


async def test_a_baseline_that_fails_outright_still_lets_the_prompt_through(tmp_path: Path) -> None:
    """The same promise on the other side of the turn: a baseline is taken while the user's prompt hook waits.

    Every way git itself can fail is already answered with None, but the reading needs a temporary file, and
    a TMPDIR that is full or read-only fails before git is ever run. Unguarded, that turns a best-effort read
    of a repository into an error on the prompt the user just typed [LAW:no-silent-failure].
    """
    sessions = attached(tmp_path)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=tmp_path, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    # The baseline is gone, the prompt is not: it went through, and the hook that said so was answered.
    assert [listing.session.turn for listing in sessions.live()] == [Opened(PromptId("p1"))]


@pytest.mark.outside
async def test_a_repository_with_no_commit_yet_still_says_what_the_turn_did(tmp_path: Path) -> None:
    """`git init` and a first prompt: there is no commit to be on, so there is no `HEAD` to compare against.

    The tree is still a tree, and the first commit a turn makes is still reachable from where it ended.
    """
    root = tmp_path / "fresh"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "Test")

    def first() -> None:
        (root / "first.py").write_text("hello\n")
        git(root, "add", "-A")
        git(root, "commit", "-qm", "the very first commit")

    delta = await turn(SpawnedChildren, root, first)
    assert [file.path for file in delta.files] == ["first.py"]
    assert [commit.subject for commit in delta.commits] == ["the very first commit"]


@pytest.mark.outside
async def test_a_detached_head_is_read_like_any_other(tmp_path: Path) -> None:
    """What a bisect or a checkout of a bare sha leaves behind, which is a working state and not a broken one."""
    root = repo(tmp_path)
    git(root, "checkout", "-q", "--detach")
    delta = await turn(SpawnedChildren, root, lambda: (root / "b.py").write_text("y = 2\n"))
    assert [file.path for file in delta.files] == ["b.py"]


@pytest.mark.outside
async def test_a_baseline_that_ran_out_of_time_reading_where_it_stands_is_no_baseline_at_all(tmp_path: Path) -> None:
    """Otherwise the history made before the turn is read as the history the turn made, and spoken that way.

    A repository with no commit yet and a repository git could not answer for both leave `rev-parse` saying
    nothing. A baseline that takes the second for the first compares against no commit at all, so every commit
    ever made in that repository is reachable from where the turn ended and not from where it began.
    """
    root = repo(tmp_path)
    for n in range(3):
        (root / f"c{n}.py").write_text(f"n = {n}\n")
        git(root, "add", "-A")
        git(root, "commit", "-qm", f"made long before this turn {n}")

    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    # A repository whose tree takes everything the baseline was given, which is what a slow one really does. The deadline is
    # the only thing separating a repository with no commit from one git could not answer for, so this spends the baseline's
    # whole deadline rather than hand one command a shorter one.
    standing = deltas.hold("standing")
    baselining = asyncio.create_task(deltas.snapshot(SID, root))
    await standing.reached.wait()
    clock.advance(BASELINING)
    standing.released.set()
    await baselining
    (root / "during.py").write_text("the turn's own work\n")
    await deltas.compare(SID, again=False)
    # No baseline, so no delta: the turn is told by its steps alone, which is the one honest answer here.
    assert await deltas.taken(SID) == Delta()
    # And the baseline's event says git went unanswered, which is not the same as a directory with no repository in it.
    [baseline] = [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]
    assert baseline.facts["baselined"] is False
    assert baseline.counts["git_unanswered"] + baseline.counts["git_unrun"] >= 1


async def test_a_git_there_was_no_time_left_to_run_is_counted_apart_on_its_units_event(tmp_path: Path) -> None:
    """No child ran, so no child's event says it: the baseline's own event counts it, apart from a git that ran and did
    not answer, and nothing stands for a run that never happened."""
    record: list[Entry] = []
    clock = RealWall()
    # A git asked is the test's mistake: there is no time left to run one.
    deltas = patient(Stalled, record.append, Programs(), clock)
    held = deltas.hold("baseline")
    baselining = asyncio.create_task(deltas.snapshot(SID, tmp_path))
    await held.reached.wait()
    clock.advance(BASELINING)
    held.released.set()
    await baselining
    [baseline] = events(record, "delta.baseline")
    assert (baseline.facts["baselined"], baseline.counts["git_unanswered"], baseline.counts["git_unrun"]) == (
        False,
        0,
        1,
    )
    assert [entry.event for entry in record if isinstance(entry, WideEvent)] == ["delta.baseline"]


class Unlocated(Deltas):
    """A repository whose git will not say where its index is."""

    @override
    async def _git(self, cwd: Path, *args: str, env: Mapping[str, str] | None = None, deadline: float) -> str | None:
        return (
            None
            if args[:2] == ("rev-parse", "--git-path")
            else await super()._git(cwd, *args, env=env, deadline=deadline)
        )


@pytest.mark.outside
async def test_a_snapshot_whose_index_git_would_not_locate_says_so_and_not_that_it_was_empty(tmp_path: Path) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Unlocated, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    [baseline] = [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]
    assert baseline.facts["index"] == "unlocated"
    assert "index_error" not in baseline.facts


def piled(root: Path, count: int) -> None:
    """A long history in one git invocation, because five hundred of them is half a minute of subprocesses."""
    branch = git(root, "symbolic-ref", "HEAD")
    stream = "".join(
        f"commit {branch}\ncommitter Test <t@example.com> {1700000000 + n} +0000\ndata {len(f'pulled {n}')}\npulled {n}\n"
        # The first of them says where the pile starts; each after it carries on from the one before.
        + (f"from {branch}^0\n" if n == 0 else "")
        for n in range(count)
    )
    subprocess.run(("git", "-C", str(root), "fast-import", "--quiet"), input=stream, text=True, check=True)


@pytest.mark.outside
async def test_a_turn_that_pulled_a_history_keeps_no_more_of_it_than_it_could_ever_say(tmp_path: Path) -> None:
    """A pull or a rebase brings commits by the hundred, and every one of them was held, whole, until told."""
    root = repo(tmp_path)
    delta = await turn(SpawnedChildren, root, lambda: piled(root, MOST_COMMITS + 5))
    assert len(delta.commits) == MOST_COMMITS


@pytest.mark.outside
async def test_more_turns_than_can_be_held_lose_the_newest_deltas_and_never_the_pairing(tmp_path: Path) -> None:
    """The bound drops readings; nothing drops the summaries they belong to, which queue unbounded beside them.

    Dropped from the front, every telling from the first on would be handed the delta of the turn after its
    own — a listener can do something about changes they did not hear, and nothing about changes attributed
    to the wrong turn. So the turns past the bound are the ones told without a delta, and every turn that is
    handed one is handed its own.
    """
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Deltas, record.append, SpawnedChildren)
    for n in range(HELD + 2):
        await deltas.snapshot(SID, root)
        (root / f"turn{n}.py").write_text(f"turn {n}\n")
        await deltas.compare(SID, again=False)

    told = [await deltas.taken(SID) for _ in range(HELD + 2)]
    assert [[file.path for file in delta.files] for delta in told[:HELD]] == [[f"turn{n}.py"] for n in range(HELD)]
    assert told[HELD:] == [Delta(), Delta()]
    assert sorted(str(event.facts["reading"]) for event in readings(record)) == ["dropped"] * 2 + ["read"] * HELD


class Exploding(Deltas):
    """A reading that raises, as a bug in it would."""

    @override
    async def _between(self, start: Baseline | Capture, capture: Capture, deadline: float, forging: float) -> NoReturn:
        raise RuntimeError("a bug")


class Unforged(Deltas):
    """A reading whose forge side raises while its tree is still being read, as a bug in it would."""

    @override
    async def _moved(
        self, baseline: Baseline, ended: object, deadline: float, forging: float
    ) -> tuple[tuple[Pushed | Branched | PullRequested, ...], Asked]:
        raise RuntimeError("the forge side broke")


class Endless(Deltas):
    """A reading that never finishes on its own, so the daemon's shutdown is what ends it."""

    @override
    async def _between(self, start: Baseline | Capture, capture: Capture, deadline: float, forging: float) -> NoReturn:
        await asyncio.Event().wait()
        raise AssertionError("never reached")


@pytest.mark.outside
async def test_a_reading_that_raises_is_one_failed_audit_line(tmp_path: Path) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Exploding, record.append, SpawnedChildren)
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        await deltas.snapshot(SID, root)
        await deltas.compare(SID, again=False)
        assert not await deltas.taken(SID)
    finally:
        logger.remove(sink)
    assert [event.outcome for event in readings(record)] == ["failed"]
    # The reading's exception ends where the turn goes on without it, so it is said there, once.
    [said] = errors
    assert said.startswith("what a turn changed could not be read: ")


@pytest.mark.outside
async def test_a_reading_whose_one_side_raises_ends_the_other_with_it_and_says_what_was_raised(tmp_path: Path) -> None:
    """The tree side would otherwise run on after the reading ended, and add what it found to an event already written."""
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Unforged, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "a.py").write_text("x = 2\n")
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)
    [read] = readings(record)
    assert read.outcome == "failed"
    assert "RuntimeError: the forge side broke" in read.stacktrace
    assert any("in _moved" in line for line in read.stacktrace)
    # Nothing is left running to write to it.
    assert asyncio.all_tasks() == {asyncio.current_task()}


class Halted(Deltas):
    """A reading whose forge side is cancelled on its own, as the loop's shutdown cancels every task at once."""

    @override
    async def _moved(
        self, baseline: Baseline, ended: object, deadline: float, forging: float
    ) -> tuple[tuple[Pushed | Branched | PullRequested, ...], Asked]:
        raise asyncio.CancelledError


@pytest.mark.outside
async def test_a_reading_whose_one_side_is_cancelled_is_a_cancelled_reading_and_not_a_failed_one(
    tmp_path: Path,
) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Halted, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    await deltas.compare(SID, again=False)
    [reading] = [task for task in asyncio.all_tasks() if task.get_name().startswith("what a turn of session")]
    with pytest.raises(asyncio.CancelledError):
        await reading
    assert [event.outcome for event in readings(record)] == ["cancelled"]


class Unmade(Deltas):
    """A reading that cannot tell whether the turn made its branch, raising while it reads whether the turn pushed it."""

    @override
    async def _made(
        self, root: Path, known: Mapping[str, str], branch: str, tracking: list[str], since: int, deadline: float
    ) -> bool:
        raise ValueError("a reflog line in a shape hands does not read")

    @override
    async def _pushed(self, root: Path, name: str, was: str | None, left: str, deadline: float) -> bool:
        # Slower than the branch side, so a reading that did not wait it out would end with it still running.
        await asyncio.sleep(0.2)
        return await super()._pushed(root, name, was, left, deadline)


@pytest.mark.outside
async def test_a_branch_reading_that_raises_waits_out_the_push_reading_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "[]")
    record: list[Entry] = []
    deltas = patient(Unmade, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    git(root, "checkout", "-q", "-b", "fix")
    git(root, "push", "-q", "-u", "origin", "fix")
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)
    [read] = readings(record)
    assert read.outcome == "failed"
    assert "ValueError: a reflog line in a shape hands does not read" in read.stacktrace
    assert asyncio.all_tasks() == {asyncio.current_task()}


@pytest.mark.outside
async def test_a_reading_cancelled_by_the_shutdown_is_one_cancelled_audit_line(tmp_path: Path) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Endless, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    await deltas.compare(SID, again=False)
    [reading] = [task for task in asyncio.all_tasks() if task.get_name().startswith("what a turn of session")]
    await asyncio.sleep(0)
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading
    assert [event.outcome for event in readings(record)] == ["cancelled"]


@pytest.mark.outside
async def test_a_reading_cancelled_before_it_ever_ran_leaves_no_capture_for_the_next_turn_to_wait_on(
    tmp_path: Path,
) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Deltas, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    await deltas.compare(SID, again=False)
    [reading] = [task for task in asyncio.all_tasks() if task.get_name().startswith("what a turn of session")]
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    await deltas.snapshot(SID, root)

    assert waits(record)[1] == (0, 0)
    assert baselines(record)[1].facts["captures_seconds"] == 0.0


class Torn(Deltas):
    """A repository whose HEAD cannot be read in the moment the baseline asks for it.

    A `git checkout` in the next terminal along, landing between two of the baseline's own commands. There is
    time left on the clock, so nothing about the deadline says anything about this one way or the other.
    """

    baselining = True

    @override
    async def _tree(self, root: Path, deadline: float) -> str | None:
        tree = await super()._tree(root, deadline)
        if self.baselining:
            self.baselining = False
            # A torn write, which is what a HEAD caught mid-rewrite is. A bogus-but-well-formed sha would
            # not do: `rev-parse --verify` answers a forty-character hex string without checking anything
            # is there. Only the baseline is torn — git calls a directory with an unreadable HEAD no repository
            # at all, so tearing the reading too would end in an empty delta for that reason and not this one.
            (root / ".git" / "HEAD").write_text("a HEAD caught halfway through being rewritten\n")
        return tree


@pytest.mark.outside
async def test_a_head_that_could_not_be_read_is_no_more_a_repository_with_no_commit_than_a_slow_one_is(
    tmp_path: Path,
) -> None:
    """Silence has several causes and only one of them means there is no commit, so unbornness is asked for.

    Inferred instead from a deadline with time left on it, a HEAD that merely could not be read is taken for
    a repository that has no commit to be on — and the whole history before the turn is told as the turn's.
    """
    root = repo(tmp_path)
    for n in range(3):
        git(root, "commit", "-q", "--allow-empty", "-m", f"made long before this turn {n}")
    stood = (root / ".git" / "HEAD").read_text()

    deltas = patient(Torn, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / ".git" / "HEAD").write_text(stood)  # the checkout finished, and the repository reads again
    (root / "during.py").write_text("the turn's own work\n")
    await deltas.compare(SID, again=False)
    assert await deltas.taken(SID) == Delta()


@pytest.mark.outside
async def test_a_turn_that_changed_more_lines_than_can_be_kept_is_told_by_its_files(tmp_path: Path) -> None:
    """git hands back a whole diff before a character of it is cut, and a generated file has no other bound."""
    root = repo(tmp_path)
    delta = await turn(SpawnedChildren, root, lambda: (root / "generated.csv").write_text("n,x\n" * (MOST_LINES + 10)))
    assert [file.path for file in delta.files] == ["generated.csv"]
    assert not delta.patch


class Blind(Deltas):
    """A repository whose tree can be baselined but not read again, which a slow enough `git add -A` does."""

    baselining = True

    @override
    async def _tree(self, root: Path, deadline: float) -> str | None:
        if not self.baselining:
            return None
        self.baselining = False
        return await super()._tree(root, deadline)


@pytest.mark.outside
async def test_a_commit_is_still_told_when_the_tree_it_left_behind_cannot_be_read(tmp_path: Path) -> None:
    """Two fast commands and one slow one, and the slow one held the fast ones' answer hostage.

    What a turn committed is the most narratable thing about it, and reading the tree is what runs out of a
    reading's deadline on a large repository — so the commits are read first and kept whatever the tree does.
    """
    root = repo(tmp_path)
    deltas = patient(Blind, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "b.py").write_text("y = 2\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the one thing worth saying about this turn")
    await deltas.compare(SID, again=False)
    delta = await deltas.taken(SID)
    assert [commit.subject for commit in delta.commits] == ["the one thing worth saying about this turn"]


class Uncounted(Deltas):
    """A repository that will say its trees differ but not by how much.

    What a numstat running past the reading's deadline does — on exactly the diff whose size was the reason
    to ask how big it was.
    """

    @override
    async def _git(self, cwd: Path, *args: str, env: Mapping[str, str] | None = None, deadline: float) -> str | None:
        if args[:2] == ("diff", "--numstat"):
            return None
        return await super()._git(cwd, *args, env=env, deadline=deadline)


@pytest.mark.outside
async def test_a_turn_whose_changes_could_not_be_counted_has_its_patch_left_unread(tmp_path: Path) -> None:
    """git saying nothing is not git saying nothing changed, and counted as the second the bound is not one.

    Every count is then zero, the guard that keeps a generated file out of the daemon's memory passes, and
    the whole diff is read after all. What the turn committed is known without counting anything, so that
    much is still told.
    """
    root = repo(tmp_path)
    deltas = patient(Uncounted, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "generated.csv").write_text("n,x\n" * (MOST_LINES + 10))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "wrote the generated file")
    await deltas.compare(SID, again=False)

    delta = await deltas.taken(SID)
    assert not delta.patch
    assert not delta.files
    assert [commit.subject for commit in delta.commits] == ["wrote the generated file"]


@pytest.mark.outside
async def test_a_turn_claude_code_said_is_over_keeps_its_own_changes_when_the_next_prompt_lands_first(
    tmp_path: Path,
) -> None:
    """The next prompt's hook landed before the record of p1's interrupt was read. p1 is compared there, before p2 is
    baselined, so p2 is told only what p2 changed."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    sessions = new_sessions(clock=SYSTEM, changes=deltas)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=root, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    await sessions.apply(Taken(SID, PromptId("p1"), None, 5.0))
    (root / "first.py").write_text("turn one\n")
    await sessions.apply(StatusReported(SID, Report(status.Idle(), Stamp(1)), at=4.0))
    await sessions.apply(Prompted(SID, at=5.0, mode=None, prompt=PromptId("p2"), text=""))
    (root / "second.py").write_text("turn two\n")
    await sessions.apply(
        Stopped(SID, "Done.", mode=None, prompt=PromptId("p2"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
    )

    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p1"), ToldByRecord(), ids=frozenset({PromptId("p1")})
    )
    assert [file.path for file in (await deltas.taken(SID)).files] == ["first.py"]
    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p2"), ToldByStop("Done."), ids=frozenset({PromptId("p2")})
    )
    assert [file.path for file in (await deltas.taken(SID)).files] == ["second.py"]


@pytest.mark.outside
async def test_a_message_queued_behind_a_turn_is_told_only_what_its_own_turn_changed(tmp_path: Path) -> None:
    """hands-status-bpp.44l: no prompt of its own baselines it, so p1's Stop does, while its hook holds Claude Code."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    sessions = new_sessions(clock=SYSTEM, changes=deltas)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=root, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(StatusReported(SID, Report(status.Idle(), Stamp(1)), at=0.5))
    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    await sessions.apply(Taken(SID, PromptId("p1"), Stamp(2), 1.5))
    await sessions.apply(Prompted(SID, at=2.0, mode=None, prompt=PromptId("p1"), text="Also this."))
    (root / "first.py").write_text("turn one\n")
    await sessions.apply(
        Stopped(SID, "One.", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
    )
    # The transcript read through the Stop's firing: the words still wait, so the turn they run as is baselined.
    await sessions.apply(Read(SID, STOP_HEARD))
    await sessions.apply(Unqueued(SID, Dequeued()))
    await sessions.apply(Taken(SID, PromptId("p2"), Stamp(4), 4.0))
    (root / "queued.py").write_text("the queued turn\n")
    await sessions.apply(
        Stopped(SID, "Two.", mode=None, prompt=PromptId("p2"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
    )

    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p1"), ToldByStop("One."), ("Also this.",), ids=frozenset({PromptId("p1")})
    )
    assert [file.path for file in (await deltas.taken(SID)).files] == ["first.py"]
    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p2"), ToldByStop("Two."), ids=frozenset({PromptId("p2")})
    )
    assert [file.path for file in (await deltas.taken(SID)).files] == ["queued.py"]


class Baselining:
    """A repository reader whose baselines after the first take as long as the test says."""

    def __init__(self) -> None:
        self.baselines, self.started, self.release = 0, asyncio.Event(), asyncio.Event()

    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        self.baselines += 1
        if self.baselines > 1:
            self.started.set()
            await self.release.wait()

    async def compare(self, session: SessionId, again: bool) -> None: ...

    async def taken(self, session: SessionId) -> Delta:
        return Delta()


async def test_a_stop_holds_claude_code_until_the_words_waiting_behind_its_turn_are_baselined(tmp_path: Path) -> None:
    """The Stop tells the turn, and baselines the turn the words waiting behind it run as, once the transcript is read
    through its firing; its hook is let go only once that baseline is taken: Claude Code runs the queued turn after it."""
    repository = Baselining()
    sessions = new_sessions(clock=SYSTEM, changes=repository)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=tmp_path, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text="Do it."))
    await sessions.apply(Prompted(SID, at=2.0, mode=None, prompt=PromptId("p1"), text="Also this."))

    stopping = asyncio.create_task(
        sessions.stop(
            Stopped(SID, "Done.", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
        )
    )
    done, _ = await asyncio.wait({stopping}, timeout=0.2)
    assert not done, "the Stop's hook was let go before the transcript was read through its firing"
    sessions.hear(Read(SID, STOP_HEARD))
    await asyncio.wait_for(repository.started.wait(), 2.0)
    done, _ = await asyncio.wait({stopping}, timeout=0.2)
    assert not done, "the Stop's hook was let go while the queued turn was still being baselined"
    repository.release.set()
    await asyncio.wait_for(stopping, 2.0)
    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p1"), ToldByStop("Done."), ("Also this.",), ids=frozenset({PromptId("p1")})
    )


class Reading:
    """A repository reader whose readings take as long as the test says."""

    def __init__(self) -> None:
        self.started, self.release = asyncio.Event(), asyncio.Event()

    async def snapshot(self, session: SessionId, cwd: Path) -> None: ...

    async def compare(self, session: SessionId, again: bool) -> None:
        self.started.set()
        await self.release.wait()

    async def taken(self, session: SessionId) -> Delta:
        return Delta()


async def test_a_session_is_told_gone_only_after_the_turn_it_finished_is_told(tmp_path: Path) -> None:
    repository = Reading()
    sessions = new_sessions(clock=SYSTEM, changes=repository)
    await sessions.apply(Joined(Membership(SID, pid=4242, cwd=tmp_path, transcript=tmp_path / "t.jsonl"), "startup"))
    await sessions.apply(Prompted(SID, at=1.0, mode=None, prompt=PromptId("p1"), text=""))
    stopping = asyncio.create_task(
        sessions.stop(
            Stopped(SID, "Done.", mode=None, prompt=PromptId("p1"), again=False, heard=STOP_HEARD, request=STOP_REQUEST)
        )
    )
    # The Stop is decided once the transcript is read through its firing.
    sessions.hear(Read(SID, STOP_HEARD))
    await asyncio.wait_for(repository.started.wait(), 2.0)
    sessions.hear(Ended(SID, "other"))
    repository.release.set()
    await asyncio.wait_for(stopping, 2.0)
    assert await asyncio.wait_for(sessions.story(), 2.0) == Summarise(
        SID, PromptId("p1"), ToldByStop("Done."), ids=frozenset({PromptId("p1")})
    )
    assert await asyncio.wait_for(sessions.story(), 2.0) == SessionGone(SID)


@pytest.mark.outside
async def test_a_narrator_out_of_patience_tells_the_turn_without_its_delta_and_leaves_the_reading_running(
    tmp_path: Path,
) -> None:
    """The narrator waits its patience and no longer, and the reading it stopped waiting on is not its to end."""
    root = repo(tmp_path)
    clock = RealWall()
    deltas = patient(Endless, lambda _entry: None, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    await deltas.compare(SID, again=False)
    taking = asyncio.create_task(deltas.taken(SID))
    await clock.sleeping(PATIENCE)
    clock.advance(PATIENCE)
    assert not await taking
    [reading] = [task for task in asyncio.all_tasks() if task.get_name().startswith("what a turn of session")]
    assert not reading.done()
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading


def baselines(record: list[Entry]) -> list[WideEvent]:
    """The event of each baseline in record, in the order they ended."""
    return [entry for entry in record if isinstance(entry, WideEvent) and entry.event == "delta.baseline"]


def waits(record: list[Entry]) -> list[tuple[int, int]]:
    """How many captures each baseline found under way, and how many of them it overtook."""
    return [
        (baseline.counts["captures_waited"], baseline.counts["captures_overtaken"]) for baseline in baselines(record)
    ]


def waited(baseline: WideEvent) -> float:
    """How long a baseline waited on the captures under way as it began."""
    seconds = baseline.facts["captures_seconds"]
    assert isinstance(seconds, float)
    return seconds


Stage = Literal["baseline", "standing", "tree", "moved"]


class Gate:
    """One read held where it begins until the test lets it go: `reached` once it is held there, on once `released`, and
    `over` once it has returned."""

    def __init__(self) -> None:
        self.reached, self.released, self.over = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @staticmethod
    def opened() -> "Gate":
        """A gate the test never held: the read goes straight through."""
        gate = Gate()
        gate.released.set()
        return gate


class Stalled(Deltas):
    """A repository whose next read of a stage waits at a gate the test holds, as a read waits on a loaded machine's
    scheduler. A capture is overtaken because its gate is held, never because a deadline was made short."""

    def __init__(
        self, record: Record, inherited: Mapping[str, str], baselining: float, patience: float, children: Children
    ) -> None:
        super().__init__(record, inherited, baselining=baselining, patience=patience, children=children)
        self._gates: dict[Stage, deque[Gate]] = {
            "baseline": deque(),
            "standing": deque(),
            "tree": deque(),
            "moved": deque(),
        }

    def hold(self, stage: Stage) -> Gate:
        """The next read of `stage`, held at a gate the test opens."""
        gate = Gate()
        self._gates[stage].append(gate)
        return gate

    async def _through[T](self, stage: Stage, read: Callable[[], Awaitable[T]]) -> T:
        """`read`, begun through the gate the test holds for the next read of `stage`, or through an open one."""
        gate = self._gates[stage].popleft() if self._gates[stage] else Gate.opened()
        gate.reached.set()
        await gate.released.wait()
        try:
            return await read()
        finally:
            gate.over.set()

    @override
    async def _baseline(self, cwd: Path, deadline: float) -> Baseline | None:
        return await self._through("baseline", partial(super()._baseline, cwd, deadline))

    @override
    async def _standing(self, root: Path, at: datetime, deadline: float) -> Standing | None:
        return await self._through("standing", partial(super()._standing, root, at, deadline))

    @override
    async def _tree(self, root: Path, deadline: float) -> str | None:
        return await self._through("tree", partial(super()._tree, root, deadline))

    @override
    async def _moved(
        self, baseline: Baseline, ended: Standing | None, deadline: float, forging: float
    ) -> tuple[tuple[Pushed | Branched | PullRequested, ...], Asked]:
        return await self._through("moved", partial(super()._moved, baseline, ended, deadline, forging))


# How long a start waits on the captures it lets go, on its clock: far inside its deadline.
WAITED = 0.25


async def baselined_releasing(deltas: Stalled, clock: RealWall, root: Path, *held: Gate) -> None:
    """The next turn's start, begun with the captures behind `held` under way and letting them go once it is baselining: it
    waits on each, and each is in WAITED after it began, long before the start's deadline."""
    baselining = deltas.hold("baseline")
    snapshot = asyncio.create_task(deltas.snapshot(SID, root))
    await baselining.reached.wait()
    clock.advance(WAITED)
    for gate in (*held, baselining):
        gate.released.set()
    await snapshot


async def overtaking(deltas: Stalled, clock: RealWall, root: Path, *finishing: Gate) -> None:
    """The next turn's start, begun with a capture held under way: its own baseline comes in, the reads behind `finishing` are
    let go and are over, then everything the start was given passes, so the capture still held is overtaken."""
    baselining = deltas.hold("baseline")
    baselining.released.set()
    deadline = clock.now() + BASELINING
    snapshot = asyncio.create_task(deltas.snapshot(SID, root))
    await baselining.over.wait()
    for gate in finishing:
        gate.released.set()
        await gate.over.wait()
    # The start's own wait on the capture still held is the one pause left at its deadline once its baseline is in.
    await clock.sleeping(deadline)
    clock.advance(deadline - clock.now())
    await snapshot


@pytest.mark.outside
async def test_the_next_prompt_waits_on_the_end_of_the_turn_before_it_so_each_turn_is_told_only_its_own_files(
    tmp_path: Path,
) -> None:
    """The turn before's end is still being read when the next prompt's hook arrives: the baseline waits beside it, and the
    hook lets Claude Code go on only once it is in, so nothing the next turn writes is read as the turn before's."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("turn one\n")
    ending = deltas.hold("standing")
    await deltas.compare(SID, again=False)
    await ending.reached.wait()
    await baselined_releasing(deltas, clock, root, ending)
    (root / "second.py").write_text("turn two\n")
    await deltas.compare(SID, again=False)

    assert [file.path for file in (await deltas.taken(SID)).files] == ["first.py"]
    assert [file.path for file in (await deltas.taken(SID)).files] == ["second.py"]
    assert waits(record) == [(0, 0), (1, 0)]
    assert waited(baselines(record)[-1]) == WAITED


@pytest.mark.outside
async def test_a_tree_still_being_read_when_the_next_turn_begins_is_not_told_and_the_turn_keeps_its_commit(
    tmp_path: Path,
) -> None:
    """Where the turn ended was read before the next turn began, so its commit is its own; its tree was read after, so
    the files in it may be the next turn's, and none is told. The event says which stage was lost."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("turn one\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "turn one's commit")
    tree = deltas.hold("tree")
    await deltas.compare(SID, again=False)
    await tree.reached.wait()
    await overtaking(deltas, clock, root)
    (root / "second.py").write_text("turn two\n")
    tree.released.set()

    told = await deltas.taken(SID)
    assert ([commit.subject for commit in told.commits], told.files, told.patch) == (["turn one's commit"], (), "")
    [read] = readings(record)
    assert read.facts["reading"] == "tree overtaken"
    assert baselines(record)[-1].facts["baselined"] is True
    assert waits(record) == [(0, 0), (1, 1)]
    assert waited(baselines(record)[-1]) == BASELINING


@pytest.mark.outside
async def test_a_turn_that_went_on_after_a_blocked_stop_is_waited_on_with_the_part_before_it(tmp_path: Path) -> None:
    """The first Stop has no words waiting behind it, so no baseline follows its capture. Another Stop hook blocks it, and the
    part going on stops with words queued: the baseline of the turn they run as waits on both parts' captures, each running
    its own git."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("the first part\n")
    first = deltas.hold("standing")
    await deltas.compare(SID, again=False)
    await first.reached.wait()
    going_on = deltas.hold("standing")
    await deltas.compare(SID, again=True)
    await going_on.reached.wait()
    await baselined_releasing(deltas, clock, root, first, going_on)

    assert waits(record) == [(0, 0), (2, 0)]
    assert [file.path for file in (await deltas.taken(SID)).files] == ["first.py"]
    assert await deltas.taken(SID) == Delta()
    assert [read.facts["reading"] for read in readings(record)] == ["read", "read"]


@pytest.mark.outside
async def test_a_turn_no_hook_opened_has_no_capture_for_the_next_prompt_to_wait_on(tmp_path: Path) -> None:
    """A `!` command runs as a turn no hook opens after p1's Stop, and p2's prompt lands on it: it is compared, then p2 is
    baselined. It has no baseline to read against, so nothing of it is read, and p2's baseline waits on p1's capture alone."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("turn one\n")
    ending = deltas.hold("standing")
    await deltas.compare(SID, again=False)
    await ending.reached.wait()
    await deltas.compare(SID, again=False)
    await baselined_releasing(deltas, clock, root, ending)

    assert waits(record) == [(0, 0), (1, 0)]
    assert await deltas.taken(SID)
    assert not await deltas.taken(SID)
    [unhooked] = [read for read in readings(record) if read.facts["reading"] == "unbaselined"]
    assert unhooked.facts == {"session": SID, "reading": "unbaselined"}


@pytest.mark.outside
async def test_a_turn_a_daemon_started_in_the_middle_of_has_no_capture_for_the_turn_behind_it_to_wait_on(
    tmp_path: Path,
) -> None:
    """Its Stop, with words waiting behind it: it is compared, then the turn the words run as is baselined."""
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Deltas, record.append, SpawnedChildren)
    await deltas.compare(SID, again=False)
    await deltas.snapshot(SID, root)

    assert [read.facts["reading"] for read in readings(record)] == ["unbaselined"]
    assert waits(record) == [(0, 0)]


@pytest.mark.outside
async def test_a_dropped_reading_has_no_capture_and_no_part_going_on_is_read_against_it(tmp_path: Path) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Deltas, record.append, SpawnedChildren)
    for n in range(HELD + 1):
        await deltas.snapshot(SID, root)
        (root / f"turn{n}.py").write_text(f"turn {n}\n")
        await deltas.compare(SID, again=False)
    # The last of them was dropped, and words wait behind it: the turn they run as is baselined.
    await deltas.snapshot(SID, root)
    assert waits(record)[-1] == (0, 0)

    # The narrator tells one, so there is room again, and another Stop hook blocked the dropped turn's Stop.
    await deltas.taken(SID)
    (root / "after.py").write_text("the part going on\n")
    await deltas.compare(SID, again=True)
    told = [await deltas.taken(SID) for _ in range(HELD + 1)]
    assert told[-2:] == [Delta(), Delta()]
    assert sorted(str(read.facts["reading"]) for read in readings(record)) == ["dropped"] + ["read"] * HELD + [
        "unbaselined"
    ]


@pytest.mark.outside
async def test_a_dropped_turn_spends_its_baseline_so_a_turn_after_it_no_prompt_baselined_reads_nothing(
    tmp_path: Path,
) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Deltas, record.append, SpawnedChildren)
    for n in range(HELD + 1):
        await deltas.snapshot(SID, root)
        (root / f"turn{n}.py").write_text(f"turn {n}\n")
        await deltas.compare(SID, again=False)
    await deltas.taken(SID)
    (root / "by-hand.py").write_text("no prompt baselined this\n")
    await deltas.compare(SID, again=False)

    told = [await deltas.taken(SID) for _ in range(HELD + 1)]
    assert told[-1] == Delta()
    assert sorted(str(read.facts["reading"]) for read in readings(record)) == ["dropped"] + ["read"] * HELD + [
        "unbaselined"
    ]


@pytest.mark.outside
async def test_a_turn_no_prompt_baselined_takes_its_own_place_between_the_turns_beside_it(tmp_path: Path) -> None:
    """A telling takes the oldest place in the order, and that is all that pairs it with its turn: the turn with nothing
    to read takes one too, or it is handed the next turn's files."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("turn one\n")
    await deltas.compare(SID, again=False)
    await deltas.compare(SID, again=False)
    await deltas.snapshot(SID, root)
    (root / "second.py").write_text("turn two\n")
    await deltas.compare(SID, again=False)

    told = [await deltas.taken(SID) for _ in range(3)]
    assert [[file.path for file in delta.files] for delta in told] == [["first.py"], [], ["second.py"]]


@pytest.mark.outside
async def test_dropped_turns_are_told_without_a_delta_and_the_turn_after_them_with_its_own(tmp_path: Path) -> None:
    """The narrator tells one turn, which makes room, before the two dropped turns are told: each dropped turn still has
    its place, so the turn after them is not told as either."""
    root = repo(tmp_path)
    deltas = patient(Deltas, lambda _entry: None, SpawnedChildren)
    for n in range(HELD + 2):
        await deltas.snapshot(SID, root)
        (root / f"turn{n}.py").write_text(f"turn {n}\n")
        await deltas.compare(SID, again=False)
    first = await deltas.taken(SID)
    await deltas.snapshot(SID, root)
    (root / "later.py").write_text("a later turn\n")
    await deltas.compare(SID, again=False)

    told = [first, *[await deltas.taken(SID) for _ in range(HELD + 2)]]
    assert [[file.path for file in delta.files] for delta in told] == [[f"turn{n}.py"] for n in range(HELD)] + [
        [],
        [],
        ["later.py"],
    ]


async def test_a_daemon_no_narrator_takes_from_holds_no_more_places_however_many_turns_stop(tmp_path: Path) -> None:
    """A daemon whose voice never loaded has no narrator, so no turn is ever taken: turns outside a repository, each
    unbaselined, take no more room for it than one does."""
    deltas = patient(Deltas, lambda _entry: None, Programs({"git": OUTSIDE_A_REPOSITORY}))
    before = unread_places()
    for _ in range(100):
        await deltas.snapshot(SID, tmp_path)
        await deltas.compare(SID, again=False)

    assert unread_places() - before == 1


def unread_places() -> int:
    """The places in any order, now, that hold no reading."""
    gc.collect()
    return sum(isinstance(place, Unread) for place in gc.get_objects())


@pytest.mark.outside
async def test_the_next_turns_push_made_while_this_turns_reading_still_runs_is_not_this_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This turn fetched a branch someone else had pushed to, and the next turn committed and pushed to it before this
    turn's reading got to the ref's log: the log holds both, and only the fetch, which is no push, is this turn's."""
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "[]")
    git(root, "checkout", "-q", "-b", "fix")
    git(root, "push", "-q", "-u", "origin", "fix")
    other = clone(tmp_path, "other")
    git(other, "checkout", "-q", "fix")
    git(other, "commit", "-q", "--allow-empty", "-m", "someone else's")
    git(other, "push", "-q")
    clock = RealWall()
    deltas = patient(Stalled, lambda _entry: None, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    git(root, "fetch", "-q")
    moving = deltas.hold("moved")
    await deltas.compare(SID, again=False)
    await moving.reached.wait()
    await deltas.snapshot(SID, root)
    git(root, "merge", "-q", "--ff-only", "origin/fix")
    git(root, "commit", "-q", "--allow-empty", "-m", "the next turn's")
    git(root, "push", "-q")
    moving.released.set()

    told = await deltas.taken(SID)
    assert (told.commits, told.changes) == ((), ())
    await deltas.compare(SID, again=False)
    assert Pushed("fix") in (await deltas.taken(SID)).changes


@pytest.mark.outside
async def test_a_pull_request_opened_as_the_turn_ended_is_the_turns_on_a_forge_whose_clock_runs_ahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = published(tmp_path)
    forge(tmp_path, monkeypatch, "[]")

    def open_one() -> None:
        git(root, "checkout", "-q", "-b", "fix")
        git(root, "push", "-q", "-u", "origin", "fix")
        # Stamped a second ahead of this machine as the turn ends, which is inside SKEW.
        answering(
            tmp_path,
            f'[{{"number": 7, "url": "https://x/7", "createdAt": "{stamp(datetime.now(UTC) + timedelta(seconds=1))}"}}]',
        )

    delta = await turn(SpawnedChildren, root, open_one)
    assert PullRequested(7, "https://x/7", "created") in delta.changes


@pytest.mark.outside
async def test_a_pull_request_opened_after_the_turn_ended_is_not_the_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forge is asked once the reading gets to it, by which time the next turn may have opened one from the same branch."""
    root = published(tmp_path)
    asked = forge(
        tmp_path,
        monkeypatch,
        f'[{{"number": 8, "url": "https://x/8", "createdAt": "{stamp(datetime.now(UTC) + timedelta(minutes=5))}"}}]',
    )
    delta = await turn(
        SpawnedChildren,
        root,
        lambda: (git(root, "checkout", "-q", "-b", "fix"), git(root, "push", "-q", "-u", "origin", "fix")),
    )
    assert asked.exists()
    assert delta.changes == (Branched("fix", "created branch"), Pushed("fix"))


class Fallen(Deltas):
    """A repository whose capture raises reading where it stands, as a bug in it would, once it is told to."""

    falls = False

    @override
    async def _standing(self, root: Path, at: datetime, deadline: float) -> Standing | None:
        if self.falls:
            self.falls = False
            raise RuntimeError("a bug")
        return await super()._standing(root, at, deadline)


@pytest.mark.outside
async def test_a_capture_that_raised_is_waited_on_by_no_turn_after_it(tmp_path: Path) -> None:
    root = repo(tmp_path)
    record: list[Entry] = []
    deltas = patient(Fallen, record.append, SpawnedChildren)
    await deltas.snapshot(SID, root)
    deltas.falls = True
    await deltas.compare(SID, again=False)
    assert not await deltas.taken(SID)
    await deltas.snapshot(SID, root)

    assert [read.outcome for read in readings(record)] == ["failed"]
    assert waits(record) == [(0, 0), (0, 0)]


@pytest.mark.outside
async def test_a_part_going_on_from_an_end_the_next_turn_overtook_is_read_against_nothing_and_says_so(
    tmp_path: Path,
) -> None:
    """Words wait behind the first Stop, so the turn they run as is baselined, and the first part's tree is still being read
    when that baseline returns. Another Stop hook blocks the Stop and the turn goes on: the end it would go on from was read
    inside the next turn, so the part going on has no start, and its event says that and nothing of the first part's."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("the first part\n")
    tree = deltas.hold("tree")
    await deltas.compare(SID, again=False)
    await tree.reached.wait()
    await overtaking(deltas, clock, root)
    tree.released.set()
    (root / "after.py").write_text("the part going on\n")
    await deltas.compare(SID, again=True)

    assert await deltas.taken(SID) == Delta()
    assert await deltas.taken(SID) == Delta()
    assert sorted(str(read.facts["reading"]) for read in readings(record)) == ["start overtaken", "tree overtaken"]
    [going_on] = [read for read in readings(record) if read.facts["reading"] == "start overtaken"]
    assert (going_on.outcome, going_on.counts, going_on.facts["changes"]) == (
        "ok",
        {"commits": 0, "files": 0, "git_unanswered": 0, "git_unrun": 0},
        (),
    )


@pytest.mark.outside
async def test_a_part_going_on_that_began_reading_before_the_next_turn_overtook_its_start_is_read_against_nothing(
    tmp_path: Path,
) -> None:
    """The first part's tree is still being read when another Stop hook blocks its Stop and the part going on stops, and
    that part's reading is already waiting on the first's capture as its start when the next turn's baseline overtakes it.
    The start was read inside the next turn, so the part going on is told nothing of it, never the next turn's files."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("the first part\n")
    tree = deltas.hold("tree")
    await deltas.compare(SID, again=False)
    await tree.reached.wait()
    (root / "after.py").write_text("the part going on\n")
    going_on = deltas.hold("tree")
    await deltas.compare(SID, again=True)
    await going_on.reached.wait()
    # The part going on's own capture is in before the start's deadline; only the first part's, still held, is overtaken.
    await overtaking(deltas, clock, root, going_on)
    (root / "next.py").write_text("the next turn\n")
    tree.released.set()

    assert await deltas.taken(SID) == Delta()
    assert await deltas.taken(SID) == Delta()
    assert sorted(str(read.facts["reading"]) for read in readings(record)) == ["start overtaken", "tree overtaken"]
    assert waits(record) == [(0, 0), (2, 1)]


@pytest.mark.outside
async def test_a_capture_the_next_turn_overtook_is_not_waited_on_again(tmp_path: Path) -> None:
    """Nothing can be ordered before a turn that has already begun, so the start after it does not wait on it either."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    ending = deltas.hold("standing")
    await deltas.compare(SID, again=False)
    await ending.reached.wait()
    await overtaking(deltas, clock, root)
    await deltas.snapshot(SID, root)
    ending.released.set()

    assert await deltas.taken(SID) == Delta()
    assert [read.facts["reading"] for read in readings(record)] == ["end overtaken"]
    assert waits(record) == [(0, 0), (1, 1), (0, 0)]


@pytest.mark.outside
async def test_a_part_going_on_after_a_blocked_stop_captures_its_end_while_the_part_before_is_still_being_read(
    tmp_path: Path,
) -> None:
    """The first part's capture is overtaken, and still held when the part going on stops with words still waiting: that
    part's capture runs its own git at once, and the next baseline waits on it alone and is answered with the first still held."""
    root = repo(tmp_path)
    record: list[Entry] = []
    clock = RealWall()
    deltas = patient(Stalled, record.append, SpawnedChildren, clock)
    await deltas.snapshot(SID, root)
    (root / "first.py").write_text("the first part\n")
    tree = deltas.hold("tree")
    await deltas.compare(SID, again=False)
    await tree.reached.wait()
    await overtaking(deltas, clock, root)
    (root / "after.py").write_text("the part going on\n")
    await deltas.compare(SID, again=True)
    await deltas.snapshot(SID, root)

    assert waits(record) == [(0, 0), (1, 1), (1, 0)]
    tree.released.set()
    assert await deltas.taken(SID) == Delta()
    assert await deltas.taken(SID) == Delta()
    assert sorted(str(read.facts["reading"]) for read in readings(record)) == ["start overtaken", "tree overtaken"]
