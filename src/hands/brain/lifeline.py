"""The lifeline of the brain's tmux session: a shell on a terminal of hands' own, which it is the controlling process of,
that does nothing but end the session at hands' end, a crash among them.

hands' terminal closes as hands ends, however it ends, or as hands stops reading it (hands.sessions.pseudoterminal). The
lifeline's read then ends, and it takes the brain's workspace's claim in its own name, as `pane.claim` takes it, so a
pane tmux makes after never starts fritter, and ends the session by its name. A stray hangup, which it ignores, ends
nothing. hands' own stop of the brain ends the session itself, and stops the lifeline last. A lifeline killed while hands
runs leaves the brain to run on, which hands' end would then leave running. However a lifeline ends, unless by hands'
stop, hands says it (`Lifeline.lost`).
"""

import asyncio
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from loguru import logger

from hands.brain import pane
from hands.brain.configdir import Unstartable
from hands.clock import Clock, wait_first
from hands.kqueue import written_to
from hands.sessions.child import Ending, Killed, Lost, NeverStarted, Stopped, Unreaped, said, tail
from hands.sessions.files import Unread, replace_whole
from hands.sessions.pseudoterminal import ClaudeCode, Pseudoterminals

# What the lifeline runs, written into the brain's workspace.
SCRIPT = "lifeline.sh"
# What the lifeline writes into the brain's workspace once its trap is set, which its start waits for.
ARMED = "armed"
# What the lifeline of the brain's last session wrote to its stderr, kept in the brain's home, where the next start reads
# it of a session that lifeline left (`left`).
ERR = "lifeline.err"
# How long the lifeline has to say its trap is set: one that has not is wedged.
ARM_SECONDS = 5.0


class Lifeline:
    """The lifeline of the brain's session, armed (`started`)."""

    def __init__(self, held: ClaudeCode) -> None:
        self._held = held
        # How it ended, said, once it has otherwise than by hands' stop; never done for one hands stopped.
        self.lost: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        held.exit.add_done_callback(self._ended)

    def _ended(self, exit: asyncio.Future[Ending | Lost]) -> None:
        match exit.result():
            case Stopped() | Killed():
                pass
            case ended:
                self.lost.set_result(said(ended))

    async def stop(self) -> str | None:
        """End the lifeline, as hands' stop of the brain does once it has ended the session itself: None once it has
        ended, by this stop or before it, or why it may run on."""
        match await self._held.stop():
            case Unreaped() | Lost() as unstopped:
                return said(unstopped)
            case _:
                return None

    async def let_go(self) -> None:
        """Stop the lifeline of a start that fails, which fails all the same: what may run on is said here."""
        if (unstopped := await self.stop()) is not None:
            # [LAW:no-silent-failure] said as the start fails, which has no running brain to say it.
            logger.warning(f"the lifeline of the brain's failed start may run on: {unstopped}")


async def started(
    clock: Clock,
    pseudoterminals: Pseudoterminals,
    workspace: Path,
    err: Path,
    ends: Sequence[str],
    cwd: Path,
    environment: Mapping[str, str],
) -> Lifeline:
    """The lifeline of the brain's session, which `ends` ends, its stderr written to `err`, started on a terminal of
    hands' own and returned once it has said its trap is set.

    [LAW:no-ambient-temporal-coupling] the session is made only once its lifeline is armed: a hangup of hands' end that
    came before would end the lifeline unsaid, and leave the session it never ends. Unstartable where it could not be
    started, or ended or said nothing within ARM_SECONDS first; a lifeline that fails its start is stopped."""
    no_follow = "-sT" if sys.platform == "linux" else "-sh"
    armed = workspace / ARMED
    armed.touch(mode=pane.PRIVATE)
    script = workspace / SCRIPT
    replace_whole(
        script,
        "trap '' HUP\n"
        f"exec 2>{shlex.quote(str(err))}\n"
        f"echo armed >>{shlex.quote(str(armed))}\n"
        # Read to hands' end, its terminal's: a line typed on it is not.
        "while read -r _; do :; done\n"
        # Its failure said with the rest: a claim already there is the pane's, which went on to start fritter, or hands'.
        # [LAW:single-enforcer] exception: pane.claim's rule, in the shell the lifeline is, as pane.claim is hands' Python,
        # which the lifeline would start a program of its own to run at hands' end. Held to it by test_brain.py's tests of
        # a hands that dies: a claim free is taken, and one the pane holds left its. Never one followed (-h), so a claim is
        # only ever taken whole or refused, as pane.claim takes it.
        f"{shlex.join(('ln', no_follow, pane.Taker.LIFELINE, str(workspace / pane.Told.CLAIMED)))}\n"
        f"{shlex.join(ends)} </dev/null >/dev/null\n",
        pane.PRIVATE,
    )
    try:
        # Watched before the lifeline starts, so its word is never missed.
        word = written_to(armed)
    except OSError as error:
        raise Unstartable(f"hands could not watch for the lifeline of the brain's session to arm: {error}") from error
    try:
        match await pseudoterminals.start(["/bin/sh", str(script)], cwd, environment):
            case NeverStarted(error=error):
                raise Unstartable(f"the lifeline of the brain's session could not be started: {error}")
            case held:
                lifeline = Lifeline(held)
        try:
            await _armed(clock, armed, word, lifeline)
        except BaseException:
            await lifeline.let_go()
            raise
    finally:
        _ = word.cancel()
    return lifeline


async def _armed(clock: Clock, armed: Path, word: asyncio.Future[None], lifeline: Lifeline) -> None:
    """Returns once the lifeline has written its word into `armed`, its trap set, as `word` wakes the start to read;
    Unstartable where it ended first, or wrote none within ARM_SECONDS."""
    await wait_first(clock, (word, lifeline.lost), ARM_SECONDS)
    # [LAW:one-source-of-truth] the file says it, whether or not its watch has been read yet: a lifeline that wrote its
    # word and ended after is armed, and its end is the running brain's to say.
    if (await asyncio.to_thread(armed.stat)).st_size:
        return
    if lifeline.lost.done():
        raise Unstartable(
            f"the lifeline of the brain's session {lifeline.lost.result()} before it said its trap was set"
        )
    raise Unstartable(f"the lifeline of the brain's session had not said its trap was set after {ARM_SECONDS:g}s")


def left(written: str | Unread | None) -> str:
    """What the lifeline of a session it left running wrote to its stderr (ERR), as hands read it, said."""
    match written:
        case None:
            return "its lifeline left no stderr"
        case Unread(reason=reason):
            return f"its lifeline's stderr could not be read: {reason}"
        case "":
            return "its lifeline wrote nothing to its stderr"
        case str():
            return f"its lifeline's stderr: {tail(written)}"
