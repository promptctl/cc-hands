"""What a turn changed in the repository a session works in, read from git without disturbing it.

Every command here reads: nothing moves a ref, stages anything, or touches the working tree. The one baseline it
leaves is in the object database, where writing a tree costs one unreferenced object per content git has not
stored already, and git's own housekeeping collects them. Content is what git names an object by, so a file
that does not change costs its size once however many turns read it: measured at 1.6 MB the first time two
hundred untracked files were seen, and nothing at all on the two readings after. That is the same price
`git stash create` charges, and the reason this does not use it is that a stash holds no untracked file, and
the new file a code generator wrote is exactly what a turn must be able to name [LAW:effects-at-boundaries].
"""

import asyncio
import json
import os
import shutil
import tempfile
from collections import deque
from collections.abc import Awaitable, Collection, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import dropwhile
from pathlib import Path
from typing import Literal, Protocol, cast

from loguru import logger

from hands.clock import wait_all
from hands.core.delta import Branched, Changed, Commit, Delta, PullRequested, Pushed
from hands.core.session import SessionId
from hands.sessions import child, wide
from hands.sessions.audit import Record, said
from hands.sessions.child import Children
from hands.sessions.hookconfig import POST_TIMEOUT_SECONDS
from hands.sessions.wide import annotate, begun, count, unit
from hands.tasks import settled

# What a baseline may spend, all its git commands together. It is taken while a prompt's hook waits on the daemon,
# and the shim gives up after POST_TIMEOUT_SECONDS and prints that it cannot reach the daemon — so a baseline that
# costs more than the hook can afford is worse than no baseline at all, and the half second is the rest of the
# round trip [LAW:carrying-cost]. A repository too slow for this has its turn told by its steps alone.
BASELINING = POST_TIMEOUT_SECONDS - 0.5

# What reading a delta may spend. Nothing holds a hook open for this: it runs on its own once the turn has
# stopped, and the only thing waiting is a narrator about to spend seconds on a model.
READING = 20.0

# How long the narrator waits for a reading still going before it tells the turn without it.
PATIENCE = 3.0

# Readings held for a narrator that has not taken them. One per turn; a daemon whose voice never loaded has
# no narrator at all, and must not grow a patch per turn for one that is never coming.
HELD = 8

# The most of a patch kept in memory until it is told. The summariser's budget cuts it again and much smaller;
# this only stops a formatter's rewrite of a whole repository from sitting here until someone asks.
MOST = 40_000

# The most changed lines a turn can have and still have its patch read. Counted from the numstat, which is
# one line a file, before the diff itself is ever asked for.
MOST_LINES = 20_000

# How far the forge's clock may run ahead of this machine's and a pull request opened as a turn ended still be that
# turn's. Nothing of the next turn's is opened that soon after the end was captured: its prompt is held until then.
SKEW = timedelta(seconds=2)

# How long before the narrator stops waiting the forge must have answered: what is left of the reading once it
# has is parsing its answer. The narrator waits PATIENCE from no earlier than the reading began, and the forge is
# a network away where git is a disk away, so a slow forge costs the turn its pull request and never its commit.
SPARE = 0.5

# What git writes in a remote-tracking ref's log when a push moved it, where a fetch writes `fetch` or `pull`.
_PUSHED = "update by push"

# The most commits kept from one turn. A turn that makes them one at a time makes a handful; past this it
# pulled or rebased a history, and how many there were is the story where which ones they were is not.
MOST_COMMITS = 500


@dataclass(frozen=True)
class Refs:
    """Each local branch and remote-tracking ref and the commit it names, the branch each remote's HEAD follows, and the
    branch this worktree's HEAD is on."""

    named: Mapping[str, str]
    # Where git knows it: a clone does, a repository that added its remote may not.
    defaults: frozenset[str]
    # None where HEAD is detached, or on a branch no commit is on yet.
    branch: str | None


@dataclass(frozen=True)
class Baseline:
    """Where a repository stood: the commit it was on, and a tree of everything in it git would keep."""

    root: Path
    # None only where a repository has no commit to be on, never where git could not say. A baseline that cannot
    # tell those two apart has every commit in the repository read as the work of one turn: see _baseline.
    head: str | None
    tree: str
    # Every local branch and remote-tracking ref, and the commit each names. None where git would not list them,
    # never empty for it: read as a repository with no branches, every branch it has is one the turn made.
    refs: Refs | None
    # When the baseline was taken, on the wall clock a forge stamps a pull request with.
    at: datetime


@dataclass(frozen=True)
class Standing:
    """Where a repository stands: the commit it is on and its refs, and when that was read. A baseline is this and a tree."""

    # None only where the repository has no commit to be on: a HEAD git could not read is no Standing at all.
    head: str | None
    # None where git would not list them, as in Baseline.
    refs: Refs | None
    # When the read of it began, on the wall clock a forge stamps a pull request with.
    at: datetime


# Whether the forge was asked about the pull requests of the branch a turn pushed, and what came of it: not asked
# where the turn pushed nothing or pushed its remote's default branch, which no pull request is opened from; absent
# where there is no gh to ask; unstarted where the OS started no gh; unanswered where gh gave no answer, too slow most
# often; and refused where gh would not list or answered in a shape hands does not read.
Forge = Literal["unasked", "absent", "unstarted", "answered", "unanswered", "refused"]

# Why a reading has no baseline to read against: none was taken (no repository, one that could not be read, or a turn no prompt
# baselined), or the start it was to be read against is a capture the next turn's start overtook.
Unbaselined = Literal["unbaselined", "start overtaken"]

# The stage a capture had not finished when the next turn's start returned: where the repository stands, or its tree.
Overtaken = Literal["end overtaken", "tree overtaken"]

# How a turn's reading went: no baseline to read against, too many readings already waiting to be told, read, or read only
# as far as the next turn's start let it be. One fact per reading, and each value means one thing.
Reading = Literal[Unbaselined, "dropped", "read", Overtaken]

# Which index a snapshot started from: the repository's own; none, because the copy failed, as it does before a first
# commit; or none, because git would not say where the index is.
Index = Literal["copied", "empty", "unlocated"]

# [LAW:nothing-unseen] the git commands that did not answer, on the baseline's event and the reading's alike: a git that timed
# out or would not start leaves the same empty answer as a repository with nothing in it, and this tells them apart.
_GIT_COUNTS = ("git_unanswered",)
# The counts a baseline's event always carries: the captures under way when it began, and those of them it overtook.
_BASELINE_COUNTS = ("captures_waited", "captures_overtaken", *_GIT_COUNTS)
# The counts a reading's event always carries, 0 where it found none or never got as far as looking.
_READ_COUNTS = ("commits", "files", *_GIT_COUNTS)


@dataclass(frozen=True)
class Asked:
    """Whether the forge was asked about a pushed branch's pull requests, and how long it took to answer or not."""

    forge: Forge
    seconds: float


UNASKED = Asked("unasked", 0.0)


@dataclass(frozen=True)
class Held:
    """A turn's place in the order, holding the reading its telling takes: its delta, being read or read."""

    reading: asyncio.Future[Delta]


@dataclass(frozen=True)
class Unread:
    """The places in the order of `turns` turns in a row whose readings were dropped or had no baseline to read against: their
    summaries take no delta. One place for the run of them, so the order holds at most one run more than the readings in
    it, however many turns stop with no narrator to take them."""

    turns: int


class Capture:
    """A turn's end being read, in two stages: where the repository stands, then its tree.

    [LAW:one-source-of-truth] each stage's future is written by the capture alone, the tree's last and on every path, so
    the tree's being answered is the capture being over. Whether the next turn's start overtook it is written by that
    start alone, through `overtake`. Nothing else answers, cancels or ends a capture: a stage the next turn's start
    overtook runs on to the reading's deadline like any other, and is never told.
    """

    def __init__(self, root: Path) -> None:
        loop = asyncio.get_running_loop()
        # The repository the chain's first baseline found, passed on from the start the reading is read against: known as soon
        # as that start is, never only once its end is, so no capture waits on another to begin.
        self.root = root
        self.standing: asyncio.Future[Standing | None] = loop.create_future()
        self.tree: asyncio.Future[str | None] = loop.create_future()
        self._overtaken: Overtaken | None = None

    @property
    def overtaken(self) -> Overtaken | None:
        return self._overtaken

    def ended(self) -> None:
        """[LAW:no-silent-failure] every stage not answered yet answered None, the tree last, since its answer is the
        capture's: called however the capture ends, a reading cancelled before it ever ran included, so neither a snapshot
        nor the part going on waits on it for ever."""
        for stage in (self.standing, self.tree):
            if not stage.done():
                stage.set_result(None)

    def overtake(self) -> None:
        """The next turn began with this capture under way: the stage it had not finished was read inside that turn."""
        self._overtaken = "tree overtaken" if self.standing.done() else "end overtaken"

    async def start(self) -> Baseline | Unbaselined:
        """The baseline this capture's end makes, once it is over: where the part going on after a blocked Stop starts from."""
        # Over before whether it was overtaken is read: a start overtakes only a capture still under way, so once the tree
        # is in the record is final, and one read before it could miss an overtaking made while it waited.
        standing, tree = await self.standing, await self.tree
        match (self._overtaken, standing, tree):
            case (None, Standing() as standing, str() as tree):
                return Baseline(self.root, standing.head, tree, standing.refs, standing.at)
            case (None, _, _):
                # A stage git could not read: no start, as a baseline with no tree or no HEAD is none.
                return "unbaselined"
            case _:
                return "start overtaken"


class Changes(Protocol):
    """What the registry and the narrator need of a repository reader, so either can be given one that reads none."""

    async def snapshot(self, session: SessionId, cwd: Path) -> None: ...

    async def compare(self, session: SessionId, again: bool) -> None: ...

    async def taken(self, session: SessionId) -> Delta: ...


class NoChanges:
    """Reads no repository, so every turn is told by its steps alone. What a daemon with no git gets."""

    async def snapshot(self, session: SessionId, cwd: Path) -> None: ...

    async def compare(self, session: SessionId, again: bool) -> None: ...

    async def taken(self, session: SessionId) -> Delta:
        return Delta()


class Deltas:
    """Where each session's repository stood when its turn began, so what the turn changed can be read at its end."""

    def __init__(
        self,
        record: Record,
        inherited: Mapping[str, str],
        children: Children,
        baselining: float = BASELINING,
        reading: float = READING,
        patience: float = PATIENCE,
    ) -> None:
        self._record = record
        # The daemon's environment, which git and gh are found and run in: its PATH, and whatever the user set their own variables to.
        self._inherited = inherited
        self._baselining = baselining
        self._reading = reading
        self._patience = patience
        # [LAW:effects-at-boundaries] what runs git and gh, and the one clock every budget here is read off and waited out
        # on, theirs too.
        self._children = children
        self._clock = children.clock
        # The baseline each session's last snapshot took, None where it took none, until a reading spends it. The registry
        # performs a session's Snapshot before any Compare decided after it, so a compare finds the baseline already in
        # [LAW:no-ambient-temporal-coupling]. Bounded by the sessions the registry itself keeps, which holds every session it has heard of.
        self._baselines: dict[SessionId, Baseline | None] = {}
        # The capture of each session's last reading: the start of a turn going on after another Stop hook blocked its Stop,
        # which no prompt baselined. Kept apart from _baselines, so no other turn is read against it, and spent by the next reading.
        # Bounded as _baselines is.
        self._reached: dict[SessionId, Capture] = {}
        # One place per turn that stopped, oldest first, so a session that stops twice while the narrator is busy has each
        # turn told with its own delta rather than the newer one told as both.
        self._readings: dict[SessionId, deque[Held | Unread]] = {}
        # Each session's captures under way, which the next turn's start waits on: each leaves once it is over, however it
        # ends, or once a start overtakes it.
        self._capturing: dict[SessionId, set[Capture]] = {}
        self._running: set[asyncio.Task[None]] = set()

    async def snapshot(self, session: SessionId, cwd: Path) -> None:
        """Take the baseline of where the repository stands, before the turn has had the chance to change anything in it.

        Awaited while the prompt's hook waits, which is what makes it a baseline of the turn's beginning rather
        than of some moment inside it — and why all of it together is given less than that hook can afford.

        A capture under way is the end of a turn before this one still being read, and this turn is about to begin
        changing the repository it reads. So the baseline waits beside every capture under way, under its one deadline,
        never after them; whatever stage of one is not in by then is read after this turn began, and is recorded as
        overtaken, never to be told as the turn before's [LAW:no-ambient-temporal-coupling].
        """
        deadline = self._clock.now() + self._baselining
        # A start not spent is no start of this turn's: spent here as this turn begins, whatever becomes of its baseline.
        self._baselines.pop(session, None)
        capturing = self._capturing.setdefault(session, set())
        under_way = [capture for capture in capturing if not capture.tree.done()]
        with unit("delta.baseline", self._record, begun(self._clock), _BASELINE_COUNTS):
            annotate(session=session)
            count(captures_waited=len(under_way))
            try:
                baseline, waited = await settled(self._baseline(cwd, deadline), self._waited(under_way, deadline))
            finally:
                # However the baseline ended, a hook that gave up included: the turn has begun either way, so nothing still
                # being read can be ordered before it, and nothing waits on such a capture again.
                overtaken = [capture for capture in under_way if not capture.tree.done()]
                for capture in overtaken:
                    capture.overtake()
                    capturing.discard(capture)
                count(captures_overtaken=len(overtaken))
            # Not baselined: not a repository, or one that cannot be read, so the turn is told by its steps, which is most of it.
            # [LAW:nothing-unseen] how long the hook waited on the turns before it, apart from what the baseline itself cost.
            annotate(baselined=baseline is not None, captures_seconds=waited)
            self._baselines[session] = baseline

    async def compare(self, session: SessionId, again: bool) -> None:
        """Take the turn's place in the order and start reading what it changed. Waits for none of it.

        Started when the turn stops, not when its summary is made: summaries are made one at a time and take
        seconds, by which time the session may have begun another turn and changed more, and the delta would
        then hold two turns' work and be told as one [LAW:no-ambient-temporal-coupling].

        Nothing is awaited here, and that is the point: this runs while a Stop hook waits on the daemon, and
        the effect queued after it is the one that has the turn spoken at all. A reading that is slow, that
        fails, or whose hook gives up and has its handler cancelled must cost the turn its delta and never
        its telling [LAW:no-silent-failure].
        """
        held = self._readings.setdefault(session, deque())
        # [LAW:one-source-of-truth] spent on every path, before anything else is decided, so no start outlives the turn it
        # belonged to: a dropped turn's baseline is not the start of a turn after it that no prompt baselined.
        reached = self._reached.pop(session, None)
        start = reached if again else self._baselines.pop(session, None)
        # [LAW:no-ambient-temporal-coupling] a telling takes the oldest place in the order, and its place is the only thing
        # pairing it with its turn, so every turn that stops takes exactly one, read or not. The bound counts the readings
        # held, finished or not, since each holds a patch until its telling takes it; a place with no reading holds none.
        if sum(isinstance(place, Held) for place in held) >= HELD:
            self._unread(session, held, "dropped")
            return
        if start is None:
            # A turn nothing baselined, which a daemon started mid-turn has, or a part going on after a reading with no capture.
            self._unread(session, held, "unbaselined")
            return
        capture = Capture(start.root)
        capturing = self._capturing.setdefault(session, set())
        # Joined before anything here can suspend, so a snapshot performed next in this session's chain waits on it.
        capturing.add(capture)
        capture.tree.add_done_callback(lambda _: capturing.discard(capture))
        # [LAW:no-ambient-temporal-coupling] where this capture finds the repository is where the turn goes on from if
        # another Stop hook blocked its Stop: the part going on is read against it, so a file changed after the first
        # Stop is told with the second.
        self._reached[session] = capture
        pending: asyncio.Future[Delta] = asyncio.get_running_loop().create_future()
        held.append(Held(pending))
        task = asyncio.create_task(
            self._read(session, pending, start, capture), name=f"what a turn of session {session} changed"
        )
        # Held, because the loop keeps only a weak reference and would collect a task nobody is awaiting.
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        # A task cancelled before its first step, as the loop's shutdown cancels every task at once, never runs the capture.
        task.add_done_callback(lambda _: capture.ended())

    async def taken(self, session: SessionId) -> Delta:
        """What the turn that stopped changed, waited for while its reading is still going. Taken once.

        Spent whatever becomes of the turn it belongs to, including a summary that fails. One place is taken
        for every turn that stops and one telling is made for every turn that stops, so each telling takes
        exactly one, and that is the whole of what keeps the two in step. Held back for a turn whose summary
        failed, this reading would be taken by the next turn's telling and that turn would be told the turn
        before's changes — and a listener can do something about changes they did not hear, and nothing about
        changes attributed to the wrong turn [LAW:no-ambient-temporal-coupling].
        """
        held = self._readings.get(session)
        if not held:
            return Delta()
        match held.popleft():
            case Unread(turns=turns):
                if turns > 1:
                    held.appendleft(Unread(turns - 1))
                return Delta()
            case Held(reading=reading):
                await wait_all(self._clock, (reading,), self._patience)
                if reading.done():
                    return reading.result()
                logger.info(
                    f"what a turn of session {session} changed is still being read, so the turn is told without it"
                )
                return Delta()

    def _unread(
        self, session: SessionId, held: deque[Held | Unread], reading: Literal["dropped", "unbaselined"]
    ) -> None:
        """A turn's place in the order with no reading in it, and the event of the reading it did not have."""
        match held[-1] if held else None:
            case Unread(turns=turns):
                held[-1] = Unread(turns + 1)
            case _:
                held.append(Unread(1))
        with self._event(session):
            self._told(reading)

    async def _read(
        self, session: SessionId, pending: asyncio.Future[Delta], start: Baseline | Capture, capture: Capture
    ) -> None:
        """[LAW:no-silent-failure] whatever happens here, whoever is waiting is answered rather than left."""
        began = self._clock.now()
        delta = Delta()
        try:
            with self._event(session):
                # [LAW:single-enforcer] the capture is one of the reading's parts, run and waited out with the rest, so
                # nothing it reads lands on the reading's event after it has ended.
                _, (reading, delta, asked) = await settled(
                    self._captured(capture, began + self._reading),
                    self._between(start, capture, began + self._reading, began + self._patience - SPARE),
                )
                self._told(reading)
                annotate(changes=delta.changes, forge=asked.forge, forge_seconds=asked.seconds)
                count(commits=len(delta.commits), files=len(delta.files))
        except Exception as error:
            # A reading that raised is a failed event, which says what it raised; the turn is told without its delta.
            # [LAW:no-silent-failure] the exception ends here, so it is said here.
            said(f"what a turn changed could not be read: {type(error).__name__}: {error}")
        if not pending.done():
            pending.set_result(delta)

    @contextmanager
    def _event(self, session: SessionId) -> Generator[None]:
        """[LAW:nothing-unseen] one event for every reading however it ended, so a turn told without its delta can be told
        apart from one that changed nothing, and a slow forge from a slow repository: whose it is, from its start, so one
        that raised still says so."""
        with unit("delta.read", self._record, begun(self._clock), _READ_COUNTS):
            annotate(session=session)
            yield

    @staticmethod
    def _told(reading: Reading) -> None:
        """[LAW:types-are-the-program] how every reading went, in one place, whichever way it went."""
        annotate(reading=reading)

    async def _captured(self, capture: Capture, deadline: float) -> None:
        """Where the repository stands and then its tree, each answered on the capture as it is in.

        Where it stands first, because it is two fast commands where the tree is the slow one: a turn whose commit is the
        one thing worth saying about it should not lose that because `git add -A` ran past the next turn's start.
        """
        try:
            capture.standing.set_result(await self._standing(capture.root, self._clock.wall(), deadline))
            capture.tree.set_result(await self._tree(capture.root, deadline))
        finally:
            # A capture that raised or was cancelled mid-read, which the reading's other parts are waiting on.
            capture.ended()

    async def _baseline(self, cwd: Path, deadline: float) -> Baseline | None:
        at = self._clock.wall()
        root = await self._git(cwd, "rev-parse", "--show-toplevel", deadline=deadline)
        if not root:
            return None
        tree = await self._tree(Path(root), deadline)
        if tree is None:
            return None
        standing = await self._standing(Path(root), at, deadline)
        return None if standing is None else Baseline(Path(root), standing.head, tree, standing.refs, standing.at)

    async def _standing(self, root: Path, at: datetime, deadline: float) -> Standing | None:
        """Where the repository stands, its HEAD and its refs read side by side, as of `at`, when the read of it began: None
        where git would not say where HEAD is."""
        head, refs = await settled(
            self._git(root, "rev-parse", "--verify", "--quiet", "HEAD", deadline=deadline), self._refs(root, deadline)
        )
        if head is None and not await self._unborn(root, deadline):
            # [LAW:parse-dont-validate] read as a repository with no commit, a place that is really one git could not
            # answer for compares against no commit at all: every commit ever made in it is then reachable from where
            # the turn ended and not from where it began, and the turn is spoken as having made all of them. What is not
            # known is refused where it is read, so no reading downstream can be handed one that does not know where it stands.
            logger.warning(f"where {root} stands could not be read, so nothing that needs it is told")
            return None
        return Standing(head, refs, at)

    async def _unborn(self, root: Path, deadline: float) -> bool:
        """Whether a repository that would not say where it stands has nowhere to stand yet.

        HEAD naming a branch that no commit is on is what every repository looks like between `git init` and
        its first commit, and asking for it is a positive answer where the absence of one is not: a HEAD
        being rewritten by a checkout in the next terminal along, a ref that cannot be read, and a deadline
        with nothing left on it all leave the same silence, and none of them means there is no commit.
        """
        return await self._git(root, "symbolic-ref", "--quiet", "HEAD", deadline=deadline) is not None

    async def _between(
        self, start: Baseline | Capture, capture: Capture, deadline: float, forging: float
    ) -> tuple[Reading, Delta, Asked]:
        """What changed from the start to where the capture found the repository, told as far as the next turn's start let
        it be, and what the forge was asked.

        [LAW:no-ambient-temporal-coupling] nothing here reads where the repository stands now: every part reads what
        cannot move once the stage of the capture it needs is in, and starts as soon as that stage is. The commits, the
        branch and the push are bounded by where the capture found HEAD and the refs, the pull requests by when it found
        them, and they run beside the tree; only the diff waits for it.
        """
        # The part going on after a blocked Stop starts from the end of the part before, once that capture is over.
        baseline = start if isinstance(start, Baseline) else await start.start()
        if not isinstance(baseline, Baseline):
            return baseline, Delta(), UNASKED
        ended = await capture.standing
        # The forge beside the tree and not after it: it is a network away where git is a disk away, and the narrator gives
        # up on the whole reading at once, so a forge read after the tree spends the commit's time on a pull request.
        commits, (files, patch), (changes, asked) = await settled(
            self._commits(baseline, ended, deadline),
            self._worked(baseline, capture.tree, deadline),
            self._moved(baseline, ended, deadline, forging),
        )
        # Read once every part is in, when the capture is over and no start can overtake it any more.
        match capture.overtaken:
            case None:
                return "read", Delta(files, commits, changes, patch), asked
            case "tree overtaken":
                # Where it stands was in before the next turn began, so all it bounds is this turn's; its tree was not.
                return "tree overtaken", Delta((), commits, changes), asked
            case "end overtaken":
                return "end overtaken", Delta(), asked

    async def _worked(
        self, baseline: Baseline, captured: Awaitable[str | None], deadline: float
    ) -> tuple[tuple[Changed, ...], str]:
        """The files the turn left different and the patch between, from the baseline's tree to the one the capture read."""
        tree = await captured
        if tree is None or tree == baseline.tree:
            # Unreadable, or the working tree came back to where it started — which a commit and nothing else does.
            return (), ""
        numstat = await self._git(baseline.root, "diff", "--numstat", baseline.tree, tree, deadline=deadline)
        if numstat is None:
            # [LAW:no-silent-failure] git not answering is not git saying nothing changed. Counted as the
            # second, the numbers that decide whether the patch can be kept are all zero and the bound they
            # are here to enforce is not enforced at all — on the diff most likely to have been what stopped
            # the counting. What the turn committed is known either way, so that much is still told.
            logger.info(f"what a turn changed in {baseline.root} could not be counted, so its patch is not read")
            return (), ""
        files = _files(numstat)
        counted = sum((file.added or 0) + (file.removed or 0) for file in files)
        if counted > MOST_LINES:
            # git hands back a whole diff before a character of it is cut, so a turn that wrote a million-line
            # file inside the repository would have all of it here at once. The counts cost one line a file and
            # are already in hand, so they are what says no — and what is left, the files and their counts, is
            # all of a diff that size that would have survived the summariser's budget anyway.
            logger.info(
                f"a turn changed {counted} lines in {baseline.root}, too many to keep the patch of, so its files are told instead"
            )
            return files, ""
        patch = await self._git(baseline.root, "diff", baseline.tree, tree, deadline=deadline)
        return files, "" if patch is None else patch[:MOST]

    async def _commits(self, baseline: Baseline, ended: Standing | None, deadline: float) -> tuple[Commit, ...]:
        head = None if ended is None else ended.head
        if head is None or head == baseline.head:
            # Where the turn ended is unknown, has no commit, or is where it began.
            return ()
        # What is reachable from where the turn ended and not from where it began, which is what the turn
        # added however it got there — a merge, a rebase, or an amend that rewrote the commit before it.
        listed = await self._git(
            baseline.root,
            "log",
            f"--max-count={MOST_COMMITS}",
            "--format=%h%x1f%s",
            f"{baseline.head}..{head}" if baseline.head else head,
            deadline=deadline,
        )
        return (
            ()
            if not listed
            else tuple(Commit(*line.split("\x1f", 1)) for line in listed.splitlines() if "\x1f" in line)
        )

    async def _refs(self, root: Path, deadline: float) -> Refs | None:
        """Each local branch and remote-tracking ref and the commit it names. A symbolic ref names a ref, not a
        commit — `origin/HEAD` follows the remote's default branch — so none of them is one: it names a default.
        The branch HEAD is on is the one `%(HEAD)` marks, for the worktree git runs in, so it is read in the same command."""
        listed = await self._git(
            root,
            "for-each-ref",
            "--format=%(refname)%00%(objectname)%00%(symref)%00%(if)%(HEAD)%(then)*%(end)",
            "refs/heads",
            "refs/remotes",
            deadline=deadline,
        )
        if listed is None:
            return None
        lines = [line.split("\0") for line in listed.splitlines()]
        return Refs(
            {name: sha for name, sha, symbolic, _ in lines if not symbolic},
            frozenset(symbolic.split("/", 3)[3] for _, _, symbolic, _ in lines if symbolic.startswith("refs/remotes/")),
            next((name.removeprefix("refs/heads/") for name, _, _, head in lines if head == "*"), None),
        )

    async def _moved(
        self, baseline: Baseline, ended: Standing | None, deadline: float, forging: float
    ) -> tuple[tuple[Pushed | Branched | PullRequested, ...], Asked]:
        """Whether the turn made the branch this worktree was on where it ended, whether it pushed it, and the pull requests
        opened from it.

        That branch alone. Every worktree of a repository, and the terminal beside it, share refs/heads and refs/remotes
        and their logs, so a branch made or pushed anywhere else is another session's work — and the branch checked
        out here is checked out nowhere else. Each is read from git's own log of how the ref moved and when, so a
        branch checked out or renamed is not one the turn made, and a push the turn followed with a pull is still a push.
        Where the turn ended bounds each, as the baseline bounds where it began: what the next turn does after is not this turn's.
        """
        if baseline.refs is None or ended is None or ended.refs is None:
            return (), UNASKED
        refs, branch = ended.refs, ended.refs.branch
        if branch is None:
            # A detached HEAD is on no branch for the turn to have made or pushed, and an unborn one on none that is there yet.
            return (), UNASKED
        since = int(baseline.at.timestamp())
        # `refs/remotes/<remote>/<branch>`, and a branch may hold slashes where a remote does not.
        tracking = [
            name for name in refs.named if name.startswith("refs/remotes/") and name.split("/", 3)[3:] == [branch]
        ]
        # A ref the turn left where it found it was pushed nothing, whatever its log says.
        moved = [name for name in tracking if baseline.refs.named.get(name) != refs.named[name]]
        made, *pushes = await settled(
            self._made(baseline.root, baseline.refs.named, branch, tracking, since, deadline),
            *(
                self._pushed(baseline.root, name, baseline.refs.named.get(name), refs.named[name], deadline)
                for name in moved
            ),
        )
        pushed = any(pushes)
        # [LAW:carrying-cost] no pull request is opened from a remote's default branch, and most pushes are to it: asking
        # the forge after each would spend a request a turn on an answer that is always no.
        opened, asked = (
            await self._opened(baseline, branch, ended.at, min(deadline, forging))
            if pushed and branch not in refs.defaults
            else ((), UNASKED)
        )
        return (
            *([Branched(branch, "created branch")] if made else []),
            *([Pushed(branch)] if pushed else []),
            *opened,
        ), asked

    async def _made(
        self, root: Path, known: Mapping[str, str], branch: str, tracking: list[str], since: int, deadline: float
    ) -> bool:
        """Whether git logged `branch` created since the baseline, and from anything but the remote branch of its own name,
        which is a checkout of a branch that already was. A rename carries the log of the branch it renamed with it."""
        if f"refs/heads/{branch}" in known:
            return False
        logged = await self._git(
            root, "reflog", "show", "--date=unix", "--format=%gd%x1f%gs", f"refs/heads/{branch}", deadline=deadline
        )
        if not logged:
            return False
        when, said = _entry(logged.splitlines()[-1])
        source = said.removeprefix("branch: Created from ")
        return (
            when >= since
            and source != said
            and source.removeprefix("refs/remotes/") not in {name.removeprefix("refs/remotes/") for name in tracking}
        )

    async def _pushed(self, root: Path, name: str, was: str | None, left: str, deadline: float) -> bool:
        """Whether git logged a push to the remote-tracking ref `name` between naming `was`, where the baseline found it, and
        naming `left`, where the turn left it.

        Walked back from the entry that left the ref where the turn left it to the one that left it where the baseline found
        it, and not by time: git logs to the second, and a push in the second before the baseline is not the turn's, nor is
        a push the next turn made after this one ended. A fetch moves the same ref and logs `fetch`, and a push the turn
        followed with a pull is still in the walk.
        """
        logged = await self._git(root, "reflog", "show", "--format=%H%x1f%gs", name, deadline=deadline)
        if logged is None:
            return False
        for sha, _, entry_said in dropwhile(
            lambda entry: entry[0] != left, (line.partition("\x1f") for line in logged.splitlines())
        ):
            if sha == was:
                return False
            if entry_said == _PUSHED:
                return True
        return False

    async def _opened(
        self, baseline: Baseline, branch: str, until: datetime, deadline: float
    ) -> tuple[tuple[PullRequested, ...], Asked]:
        """The pull requests the forge says this user opened from `branch` between the baseline and `until`, when the turn's end
        was captured. Nothing on this machine records one.

        This user's alone: a fork's pull request from a branch of the same name is someone else's. A forge that is slow
        or refuses is what a forge a network away is some days, so neither is a failure here: the reading's audit line
        says which it was, and the turn is told without its pull request.
        """
        gh = shutil.which("gh", path=self._inherited.get("PATH", ""))
        if gh is None:
            # A machine with no gh has no forge to ask, which is how it is set up and not something that went wrong.
            return (), Asked("absent", 0.0)
        began = self._clock.now()
        if deadline <= began:
            return (), Asked("unanswered", 0.0)
        ran = await self._children.run(
            gh,
            "pr",
            "list",
            "--head",
            branch,
            "--author",
            "@me",
            "--state",
            "all",
            "--json",
            "number,url,createdAt",
            limit=deadline - began,
            cwd=baseline.root,
            env=self._inherited,
        )
        took = round(self._clock.now() - began, 3)
        match ran:
            case child.Ran(ending=child.Exited(code=0), out=out):
                pass
            case child.NeverStarted():
                # The OS gave no gh to ask, so nothing of the forge is known: the error is the OS's, said as the warning.
                logger.warning(
                    f"gh {child.said(ran)}, so the pull requests of {branch} in {baseline.root} were not asked for"
                )
                return (), Asked("unstarted", took)
            case child.Ran(ending=child.Exited()):
                # Not a GitHub remote, not signed in, no default repository: gh says which.
                logger.info(f"gh would not list the pull requests of {branch} in {baseline.root}: gh {child.said(ran)}")
                return (), Asked("refused", took)
            case child.Ran() | child.Unreaped() | child.Lost():
                # Killed at its limit or by a signal, or its answer lost: gh's own event says which.
                return (), Asked("unanswered", took)
        # The forge stamps to the second, so a pull request opened in the second the baseline was taken is still since it; and
        # on its own clock, so one opened as the turn ended is still before its end on a forge's clock SKEW ahead.
        since = baseline.at.replace(microsecond=0)
        until += SKEW
        try:
            listed: object = json.loads(out.data)
        except ValueError as error:
            logger.warning(
                f"gh said something about the pull requests of {branch} that is not JSON, so none is told: {error}"
            )
            return (), Asked("refused", took)
        entries = cast(list[object], listed) if isinstance(listed, list) else [listed]
        return tuple(request for entry in entries if (request := _request(entry, since, until)) is not None), Asked(
            "answered", took
        )

    async def _tree(self, root: Path, deadline: float) -> str | None:
        """Everything git would keep, as one tree object, through an index of this daemon's own.

        The repository's own index is copied rather than started from nothing, and only copied: it carries what
        git already knows about every file, so a snapshot re-reads what changed instead of every file there is.
        Measured on a repository of 20,000 files: 0.105 s copied against 1.409 s from nothing, and this is
        taken while a prompt's hook waits on it.
        """
        with tempfile.TemporaryDirectory(prefix="hands-index-") as scratch:
            index = Path(scratch) / "index"
            known = await self._git(root, "rev-parse", "--git-path", "index", deadline=deadline)
            started: Index = "unlocated"
            if known is not None:
                try:
                    # With its mtime: git re-reads a file whose stat matches its entry only when the file is as new
                    # as the index, and a copy stamped now hides a same-size edit made in the second of the commit.
                    # Both come from one open file, so an index renamed into place mid-copy cannot lend the old
                    # entries its newer mtime; and only the mtime, which is the one fact git reads off the file.
                    with (Path(known) if Path(known).is_absolute() else root / known).open("rb") as real:
                        index.write_bytes(real.read())
                        written = os.fstat(real.fileno()).st_mtime_ns
                    os.utime(index, ns=(written, written))
                    started = "copied"
                except OSError as error:
                    # Missing before a first commit, or being rewritten as this read it: start from nothing.
                    started = "empty"
                    annotate(index_error=str(error))
            # [LAW:nothing-unseen] which index the snapshot started from: the repository's own, or none, which reads every file.
            annotate(index=started)
            env = {"GIT_INDEX_FILE": str(index)}
            if await self._git(root, "add", "-A", env=env, deadline=deadline) is None:
                return None
            return await self._git(root, "write-tree", env=env, deadline=deadline)

    async def _git(self, cwd: Path, *args: str, env: Mapping[str, str] | None = None, deadline: float) -> str | None:
        """What one git command said, or None where git could not answer inside what is left of the deadline.

        [LAW:no-silent-failure] a repository that cannot be read leaves the turn told without its delta, rather
        than failing the summary of a turn that mostly happened elsewhere, and says why on the event of the unit
        reading it: a git that ran and did not answer in the `child.run` event its child writes as a part of that
        unit's, and one there was no time left to run as a part of it, failed. The deadline is the whole
        reading's, not this command's: five commands that each take a second are as late as one that takes
        five, and it is the total a hook or a listener is waiting through.
        """
        left = deadline - self._clock.now()
        if left <= 0:
            count(git_unanswered=1)
            # [LAW:nothing-unseen] no child ran, so none writes an event: the command is the unit's part that failed.
            wide.child(
                f"git.{args[0]}",
                wide.within(self._clock, wide.here()),
                self._clock.wall(),
                0.0,
                "failed",
                "no time was left to run it",
                cwd=cwd,
            )
            return None
        ran = await self._children.run(
            "git",
            "--no-optional-locks",
            "-C",
            str(cwd),
            *args,
            limit=left,
            env={**self._inherited, "GIT_OPTIONAL_LOCKS": "0", **(env or {})},
        )
        match ran:
            case child.Ran(ending=child.Exited(code=0), out=out):
                return out.text().strip()
            case child.Ran(ending=child.Exited()):
                logger.debug(f"git {args[0]} in {cwd} {child.said(ran)}")
                return None
            case child.Ran() | child.NeverStarted() | child.Unreaped() | child.Lost():
                # [LAW:one-source-of-truth] the child's own `child.run` event says how it ended, its command and where.
                count(git_unanswered=1)
                return None

    async def _waited(self, captures: Collection[Capture], deadline: float) -> float:
        """How long a turn's start waited on the captures under way as it began: until every one was over, or the deadline.

        Waited on and never ended: past the deadline the captures still under way run on, and only their record says the
        turn's start overtook them.
        """
        if not captures:
            # No capture under way is no wait, where timing one would time the asking.
            return 0.0
        began = self._clock.now()
        await wait_all(self._clock, [capture.tree for capture in captures], max(0.0, deadline - began))
        return round(self._clock.now() - began, 3)


def _request(entry: object, since: datetime, until: datetime) -> PullRequested | None:
    """One pull request as `gh pr list --json number,url,createdAt` writes it, where it was opened between `since` and `until`."""
    match entry:
        case {"number": int() as number, "url": str() as url, "createdAt": str() as created} if (
            opened := _instant(created)
        ) is not None:
            return PullRequested(number, url, "created") if since <= opened <= until else None
        case _:
            pass
    logger.warning(f"gh named a pull request in a shape hands does not read, so it is not told: {entry!r}")
    return None


def _instant(stamp: str) -> datetime | None:
    """A time the forge wrote, where it says which zone it is in: one that does not cannot be set against the baseline."""
    try:
        instant = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return instant if instant.tzinfo is not None else None


def _entry(line: str) -> tuple[int, str]:
    """One line of `git reflog show --date=unix --format=%gd%x1f%gs`: when the ref moved, and what git said moved it."""
    selector, _, said = line.partition("\x1f")
    return int(selector[selector.rindex("@{") + 2 : -1]), said


def _files(numstat: str) -> tuple[Changed, ...]:
    """`git diff --numstat`: added, removed and path, tab separated, with a dash for each count of a binary file.

    Takes what git said and not whether git spoke: a command that could not answer is the caller's to answer
    for, and a helper that quietly turned one into an empty list is what let "nothing changed" be read off a
    reading that never happened [LAW:no-defensive-null-guards].
    """
    if not numstat:
        return ()
    counted: list[Changed] = []
    for line in numstat.splitlines():
        match line.split("\t"):
            case [added, removed, path]:
                counted.append(Changed(path, _number(added), _number(removed)))
            case _:
                logger.debug(f"a line of git's own numstat was not three fields, so it names no file: {line!r}")
    return tuple(counted)


def _number(count: str) -> int | None:
    return int(count) if count.isdigit() else None
