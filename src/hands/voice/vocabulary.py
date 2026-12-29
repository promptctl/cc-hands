"""Whisper's vocabulary for a clip: the words the user is likely to say that no dictionary holds, read as the clip is
transcribed, so a focus moved a moment ago prompts the next thing said [LAW:one-source-of-truth].

Whisper takes text as its initial prompt, read as what was said before the audio, and spells what it hears the way
that text does, keeping only the last 223 tokens of it, so the words are fitted to that before they are sent. Ten sentences spoken by `say`, each naming one of hands' own identifiers, came back from
large-v3-turbo with none of the ten spelled as named unprompted, and six prompted with the ten; "auth middleware", said in
ten sentences, came back as authMiddleware eight times prompted with what this module read from a repository holding
authMiddleware.ts among thirty files, and never unprompted (2026-10-03). The words are the files most recently changed in
the focused session's repository and its branch, which the user says while working in it, then the projects and names
of the running sessions, which they say to move between them.
"""

import asyncio
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from mlx_whisper.tokenizer import get_encoding

from hands.core.session import Session
from hands.sessions import child, waitstatus
from hands.sessions.audit import Prompted, Record
from hands.sessions.child import Children
from hands.sessions.codex import Chat
from hands.sessions.focus import Unreadable, focused
from hands.sessions.home import Home
from hands.sessions.registry import Listing, Sessions
from hands.tasks import settled
from hands.voice.readback import identifier

# The most words Whisper is prompted with. The same ten sentences, their ten identifiers placed among the names of the
# files hands changed most recently, came back with six spelled as named among 40 words, three among 70 and four among
# 130: past a few dozen, the words the user said are drowned by the ones they did not.
WORDS = 40

# The most prompt tokens Whisper keeps, half its text context less one (448 // 2 - 1): it drops the oldest past that.
TOKENS = 223

# The commits whose files are read, newest first: as far back as the work a session is in is likely to reach.
COMMITS = 30

# What reading the vocabulary may spend, the sessions' names and the repository's commands together. Whisper waits on it
# before it transcribes, so it is time added to every turn; where git is still running past it, Whisper is prompted with
# the sessions' names alone.
READING = 1.0


class Vocabulary:
    """Reads Whisper's vocabulary as each clip is transcribed, and records what it read."""

    def __init__(
        self, sessions: Sessions, children: Children, home: Home, environment: Mapping[str, str], record: Record
    ) -> None:
        self._sessions = sessions
        # What runs git, on the clock the reading is timed on.
        self._children = children
        self._home = home
        # The daemon's environment, which git is found and run in.
        self._environment = environment
        self._record = record

    async def __call__(self) -> str | None:
        clock = self._children.clock
        began = clock.now()
        # Read off the loop: a name is read from its session's transcript.
        listings = await asyncio.to_thread(self._sessions.live)
        # Both sources are oldest first, so the recent names survive Whisper's prompt budget.
        chats = [item.chat for item in reversed(tuple(self._sessions.chats.values()))]
        prompted = await vocabulary(self._children, [*chats, *listings], self._focus(), self._environment, began)
        self._record(prompted)
        # [LAW:dataflow-not-control-flow] no words is no prompt, which is Whisper unprompted.
        return prompt(prompted.words) or None

    def _focus(self) -> Session | Chat | Unreadable | None:
        match focused(self._home):
            case Unreadable() | None as unfocused:
                return unfocused
            case session:
                # A focused session that has ended prompts nothing of its own, as one never focused does not.
                if item := self._sessions.chats.get(session):
                    return item.chat
                return self._sessions.live_session(session)


async def vocabulary(
    children: Children,
    listings: Sequence[Listing[Session] | Chat],
    focus: Session | Chat | Unreadable | None,
    environment: Mapping[str, str],
    began: float,
) -> Prompted:
    """The repository words of the focused session, then every running session's project and name, oldest first, the
    oldest dropped until the rest fit the prompt tokens Whisper keeps. `began` is when reading the vocabulary started,
    `listings` among it, on `clock`."""
    match focus:
        case Session() as session:
            repository, failed = await _repository(children, session.membership.cwd, environment, began + READING)
            focus_id = session.membership.id
        case Chat(project=cwd, id=focus_id):
            repository, failed = await _repository(children, cwd, environment, began + READING)
        case Unreadable(reason=reason):
            repository, failed, focus_id = (), f"the focus: {reason}", None
        case None:
            repository, failed, focus_id = (), None, None
    # [LAW:one-source-of-truth] each session as it is spoken and addressed.
    sessions = tuple(item.label if isinstance(item, Chat) else identifier(item) for item in listings)
    words = _unique([word for word in (*repository, *sessions) if not _SPECIAL.search(word)])[-WORDS:]
    while (tokens := _tokens(words)) > TOKENS:
        words = words[1:]
    return Prompted(focus_id, words, tokens, failed, children.clock.now() - began)


def prompt(words: Sequence[str]) -> str:
    """The prompt `words` are sent as: space-joined, so no punctuation of the prompt's own is read back into what was heard."""
    return " ".join(words)


def _tokens(words: Sequence[str]) -> int:
    """The prompt tokens Whisper counts for the prompt of `words`: as it encodes an initial prompt, with the leading space
    a spoken word carries, in its multilingual BPE; none for none."""
    return len(_WHISPER_BPE.encode_ordinary("".join(f" {word}" for word in words)))


# The encoding Whisper itself prompts with, read as the module is imported, with Pipecat while hands starts, so no clip
# waits the ~50 ms reading it takes.
_WHISPER_BPE = get_encoding("multilingual")
# A special token's text, which MLX Whisper refuses in a prompt: a file named <|endoftext|> would fail every clip.
_SPECIAL = re.compile("|".join(map(re.escape, _WHISPER_BPE.special_tokens_set)))


async def _repository(
    children: Children, cwd: Path, environment: Mapping[str, str], deadline: float
) -> tuple[tuple[str, ...], str | None]:
    """The names of the files most recently changed in the repository `cwd` is in, oldest first, then its branch; or
    none, and why, where git could not say. A directory in no repository has none, and that is no failure."""
    try:
        # Every git waited out, each ended by the deadline at the latest, so none outlives the reading.
        logged, changed, branch = await settled(
            # A branch with no commits yet has no history to read, where git log would refuse its unborn HEAD.
            _git(
                children,
                cwd,
                environment,
                deadline,
                "log",
                "--ignore-missing",
                "HEAD",
                "--name-only",
                "--format=",
                "-z",
                f"-n{COMMITS}",
            ),
            _git(children, cwd, environment, deadline, "status", "--porcelain=v1", "-z"),
            _git(children, cwd, environment, deadline, "branch", "--show-current"),
        )
    except BaseExceptionGroup as group:
        failures = [error for error in group.exceptions if isinstance(error, GitFailed)]
        if len(failures) < len(group.exceptions):
            raise
        # A directory in no repository is no failure, whichever git said so first.
        if any(isinstance(error, NotARepository) for error in failures):
            return (), None
        return (), "; ".join(map(str, failures))
    # git log lists the newest commit first, and git status what is not committed yet, which is newer still.
    files = (*reversed(logged.split("\0")), *_status_paths(changed))
    return (*(Path(path).stem for path in files if path), *branch.split()), None


def _status_paths(status: str) -> list[str]:
    """The paths `git status --porcelain=v1 -z` names, without the source of a rename or copy."""
    entries = iter(status.split("\0"))
    paths: list[str] = []
    for entry in entries:
        if entry:
            paths.append(entry[3:])
            if "R" in entry[:2] or "C" in entry[:2]:
                # The source follows its destination as an entry of its own, and was not changed in this work.
                next(entries)
    return paths


class GitFailed(Exception):
    """git could not say what the repository holds."""


class NotARepository(GitFailed):
    """The directory is in no git repository."""


async def _git(children: Children, cwd: Path, environment: Mapping[str, str], deadline: float, *args: str) -> str:
    left = deadline - children.clock.now()
    if left <= 0:
        raise GitFailed(
            f"reading the sessions' names spent the vocabulary's {READING:.1f}s before git {args[0]} in {cwd} could run"
        )
    # git says why it failed in the C locale's words, which are the ones read below.
    ran = await children.run(
        "git", "--no-optional-locks", "-C", str(cwd), *args, limit=left, env={**environment, "LC_ALL": "C"}
    )
    match ran:
        case child.Ran(ending=waitstatus.Exited(code=0), out=out):
            return out.text()
        # [LAW:domain-language] git's own words for a directory outside every repository, and the exit code it gives them.
        case child.Ran(ending=waitstatus.Exited(code=128), err=err) if "not a git repository" in err.text():
            raise NotARepository(err.text().strip())
        case child.Ran(ending=child.Killed(kill=child.Kill(why=child.Limit()))):
            raise GitFailed(
                f"git {args[0]} in {cwd} was still running when reading the vocabulary had spent its {READING:.1f}s"
            )
        case child.Ran() | child.NeverStarted() | child.Unreaped() | child.Lost():
            raise GitFailed(f"git {args[0]} in {cwd} {child.said(ran)}")


def _unique(words: Sequence[str]) -> tuple[str, ...]:
    """Each word once, where it was last: the newest mention of a file is the one that says how recent it is."""
    return tuple(reversed(dict.fromkeys(reversed(words))))
