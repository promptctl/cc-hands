"""`hands smoke`: three spoken turns through the hands that is running, each part of the pipeline shown to have done its
share, and the first part that did not named.

The test calls hands as the phone's page does, so no microphone, push-to-talk, or keyboard event of the machine's is touched, and
says its turns in a voice macOS synthesizes. Its working session is a `claude` started as a person at a terminal starts
one, from whatever `claude` is first on the PATH, in a folder of the home's own that holds one file, named for a word
picked at random. The user asks hands to have that session say the file's name, sends the draft hands reads back, and
asks what the session said: the word comes back aloud only if every part did its share, since nothing but the session
could have read it.

Each stage is read off what the pipeline itself leaves: the membership the session's hooks write, the audit lines the
daemon writes as it hears a clip, types into a session, and takes a session's Stop, and the speech the call carries
back, transcribed by the Whisper hands transcribes with. What hands said is judged from that speech alone, whichever
backend said it and whether in its own words or a tool's readback: it is what the user would have heard.
"""

import asyncio
import contextlib
import json
import os
import shutil
import ssl
import tempfile
import wave
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import aiohttp
import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCDataChannel, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler

from hands.client.call import DataChannel
from hands.client.controller import Audio, Controller, Play
from hands.clock import Clock
from hands.core.bearer import bearer
from hands.core.session import Membership, SessionId
from hands.daemon.exits import Exit, Failed
from hands.sessions import audit, child, heartbeat, waitstatus
from hands.sessions.autoupdater import UPDATER_OFF
from hands.sessions.child import Children, NeverStarted
from hands.sessions.claudestate import FirstScreen, first_screen, held_at, read, state_file, unreadable, untold
from hands.sessions.files import Unread
from hands.sessions.home import HOME_VARIABLE, Home
from hands.sessions.liveness import live
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Processes
from hands.sessions.pseudoterminal import ClaudeCode, Pseudoterminals
from hands.sessions.startsession import as_from_a_terminal, joined
from hands.sessions.wide import annotate
from hands.threads import off_loop
from hands.voice import clips, mlxthread, transcription
from hands.voice.callprotocol import FRAME_SECS, silence_message
from hands.voice.phoneaddress import phone_token

# Each stage of the pipeline, in the order the turns reach it: hands running; a session started from the `claude` on
# PATH joined to hands under fritter; the call up; the user's words heard as text; hands answering aloud about the
# session; the draft typed into the session; the session's turn finished; and what the session said told back aloud.
Stage = Literal["up", "joined", "called", "heard", "answered", "typed", "finished", "told"]
# The stages read off the audit log, one record each; hands telling the user of the session's turn is part of telling
# back what the session said.
Logged = Literal["heard", "typed", "finished", "told"]

# What the user says, in order: the request, the go-ahead for the draft hands reads back, and the question whose answer
# carries the word. The session is named by its project, the folder it runs in, as hands names every session.
FOLDER = "smoke"
SAID = (
    f"Tell the {FOLDER} session to reply with only the name of the one file in its folder.",
    "Send it.",
    f"What did the {FOLDER} session say?",
)
# Words a recogniser and a synthesized voice agree on, each with one spelling (a recogniser wrote "harbor" as "Harbour"),
# none of them a word anyone says to hands unprompted.
WORDS = ("marigold", "lantern", "falcon", "violin", "glacier", "pepper", "walrus", "saffron")

# How long each stage has. A working session's turn is a model's turn and a tool call; every other stage is hands' own.
JOIN_SECONDS = 60.0
CALL_SECONDS = 15.0
TURN_SECONDS = 60.0
FINISH_SECONDS = 180.0
# How often the records are read again while a stage is waited on.
POLL_SECONDS = 0.2

# The call's audio, both ways: 16-bit mono at the rate `say` is asked for and Whisper hears at, in the page's 20 ms frames.
RATE = clips.RATE
FRAME_BYTES = round(RATE * FRAME_SECS) * 2
# A frame of hands' speech is voiced above this RMS; the silence it sends between utterances is all zeros.
VOICED_RMS = 100.0
# hands has finished saying something once the call has carried nothing voiced for this long: longer than the pause
# between two of its sentences.
IDLE_TIMEOUT_SECONDS = 2.5


class NotReached(Exception):
    """A stage the pipeline did not reach, and what was seen instead."""

    def __init__(self, stage: Stage, why: str) -> None:
        super().__init__(f"{stage}: {why}")
        self.stage: Stage = stage
        self.why = why


type Line = Mapping[str, object]


def parsed(lines: Sequence[str]) -> list[Line]:
    """The audit lines as JSON; a torn line, which the log can hold after a write failed partway, is no evidence of anything."""
    kept: list[Line] = []
    for line in lines:
        try:
            value: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            kept.append(value)  # (a JSON object's keys are strings)
    return kept


def proof(stage: Logged, lines: Sequence[Line], session: SessionId) -> str | None:
    """What in the audit lines of one turn shows `stage` reached, or None while nothing does; raises NotReached where a
    line shows it never will be."""
    # [LAW:dataflow-not-control-flow] one reading per stage, of the records the daemon writes as it reaches it, in order.
    # A send was typed once a line says it was, never on no line saying it was not, so an end of a send read nowhere here
    # proves nothing. A finished turn's utterance event is written once its fate is settled: held until asked, or told
    # to its end or cut off, as read off the output transport.
    for line in lines:
        match stage, line:
            case "heard", {"type": "ClipHeard", "said": str(said)}:
                return f"heard {said!r}"
            case "heard", {"type": "ClipHeard", "said": None, "dropped": list(dropped)}:  # (counted, never read)
                raise NotReached("heard", f"Whisper took no words from the clip; it dropped {len(dropped)} segment(s)")
            case "typed", {
                "type": "TypingConfirmed",
                "effect": {"session": str(typed), "input": {"prompt": str(prompt)}},
            } if typed == session:
                return f"typed {prompt!r} into session {session}"
            case "typed", {"type": "TypingFailed", "effect": {"session": str(typed)}, "reason": str(reason)} if (
                typed == session
            ):
                raise NotReached("typed", f"hands could not type into session {session}: {reason}")
            case "typed", {"type": "TypingUnconfirmed", "effect": {"session": str(typed)}, "reason": str(reason)} if (
                typed == session
            ):
                raise NotReached(
                    "typed", f"hands was never told whether what it typed into session {session} arrived: {reason}"
                )
            case "finished", {
                "type": "WideEvent",
                "event": "hook",
                "facts": {"hook": "Stop", "session": str(stopped)},
            } if stopped == session:
                return f"session {session} finished its turn"
            case "finished", {
                "type": "WideEvent",
                "event": "hook",
                "facts": {"hook": "PermissionRequest", "session": str(asking)},
            } if asking == session:
                raise NotReached(
                    "finished",
                    f"session {session} asked permission to use a tool, which nothing in the test answers; allow it in the user's Claude Code settings",
                )
            case "told", {
                "type": "WideEvent",
                "event": "utterance",
                "outcome": "failed",
                "error": str(error),
                "facts": {"session": str(told), "heard": {"type": "Summarise"}},
            } if told == session:
                raise NotReached("told", f"hands could not tell session {session}'s turn: {error}")
            case "told", {
                "type": "WideEvent",
                "event": "utterance",
                "facts": {"session": str(told), "heard": {"type": "Summarise"}, "fate": "barged_in"},
            } if told == session:
                raise NotReached(
                    "told", f"hands' telling of session {session}'s turn was cut off before the question was asked"
                )
            case "told", {
                "type": "WideEvent",
                "event": "utterance",
                "facts": {"session": str(told), "heard": {"type": "Summarise"}, "fate": str(fate)},
            } if told == session:
                return f"hands' telling of session {session}'s turn: {fate}"
            case _:
                pass
    return None


def errors(lines: Sequence[Line]) -> list[str]:
    """Every line of the run the log marks as an error, as its type and what it says: what the daemon said went wrong."""
    return [
        f"{line.get('type')}: {line.get('message') or line.get('error') or line.get('reason') or line.get('event')}"
        for line in lines
        if line.get("level") == "error"
    ]


@dataclass
class Ear:
    """The audio hands sends the call, as it arrives: each frame at RATE, mono, with when it came and whether it is voiced."""

    frames: list[tuple[float, bytes]] = field(default_factory=list[tuple[float, bytes]])
    last_voiced: float | None = None

    def heard(self, audio: bytes, at: float) -> None:
        self.frames.append((at, audio))
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float64)
        if samples.size and float(np.sqrt(np.mean(samples**2))) > VOICED_RMS:
            self.last_voiced = at

    def since(self, at: float) -> bytes:
        return b"".join(audio for came, audio in self.frames if came >= at)

    def finished_speaking(self, since: float, now: float) -> float | None:
        """When hands last spoke, once it has spoken since `since` and stopped speaking; None while it has not, or still speaks."""
        last = self.last_voiced
        return last if last is not None and last >= since and now - last >= IDLE_TIMEOUT_SECONDS else None


@dataclass
class Caller:
    """The test's end of a call to hands: what it says and presses, in order, at the page's pace, and what it hears."""

    peer: RTCPeerConnection
    channel: RTCDataChannel
    clock: Clock
    ear: Ear = field(default_factory=Ear)
    # [LAW:no-ambient-temporal-coupling] the button and the audio go out over one ordered channel, from one queue, so a
    # release follows every frame said before it, as the page's does.
    pending: deque[bytes | str] = field(default_factory=deque[bytes | str])
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    # Its voice and its ear, each running for as long as the call is up.
    tasks: list[asyncio.Task[None]] = field(default_factory=list[asyncio.Task[None]])

    def readbacks(self) -> Controller:
        # [LAW:one-source-of-truth] The native client assembles the samples
        # and acknowledges them only once this call's own ear has taken them.
        async def record(audio: Audio) -> float:
            samples = np.frombuffer(audio.pcm, dtype=np.int16)
            frame = AudioFrame.from_ndarray(samples[None, :], format="s16", layout="mono")
            frame.sample_rate = audio.rate
            resampler = AudioResampler(format="s16", layout="mono", rate=RATE)
            for out in (*resampler.resample(frame), *resampler.resample(None)):
                self.ear.heard(out.to_ndarray().astype(np.int16).tobytes(), self.clock.now())
            return len(samples) / audio.rate

        play: Play = record
        return Controller(self.clock, self.channel.send, None, None, play, lambda _: None, arms=False)

    def up(self, stage: Stage) -> None:
        """Raises NotReached at `stage` once the call's voice or ear has stopped: the call dropped, or broke."""
        # [LAW:no-silent-failure] what stopped either one is why `stage`, which needs the call, was not reached.
        for task in self.tasks:
            if task.done():
                stopped = None if task.cancelled() else task.exception()
                raise NotReached(
                    stage,
                    f"{task.get_name()} stopped: {stopped!r}"
                    if stopped
                    else f"{task.get_name()} stopped: the call dropped",
                )

    async def keep_sending(self) -> None:
        """A message every FRAME_SECS for as long as the call is up, a `silence` where no turn is open, as the page sends one:
        hands hangs up a call that goes idle, as it does a page that is closed."""
        start, sent = self.clock.now(), 0
        held_back = silence_message(FRAME_BYTES // 2)
        while True:
            said = self.pending.popleft() if self.pending else held_back
            self.channel.send(said)
            if not self.pending:
                self.drained.set()
            match said:
                case "press" | "release":
                    # A press or a release goes out with the message after it, as the page's button does.
                    pass
                case bytes() | str():
                    # Paced by the count sent against the clock at the first, as hands paces what it sends the page.
                    sent += 1
                    await self.clock.sleep(max(0.0, start + sent * FRAME_SECS - self.clock.now()))

    async def say(self, stage: Stage, audio: bytes) -> float:
        """Hold the button, say `audio`, and let go once it has all gone; when it was let go of, by the call's clock.
        Raises NotReached at `stage` where the call stops before it has."""
        self.drained.clear()
        self.pending.extend(
            ["press", *(audio[at : at + FRAME_BYTES] for at in range(0, len(audio), FRAME_BYTES)), "release"]
        )
        drained = asyncio.create_task(self.drained.wait())
        try:
            await asyncio.wait([drained, *self.tasks], return_when=asyncio.FIRST_COMPLETED)
        finally:
            drained.cancel()
        self.up(stage)
        return self.clock.now()

    async def keep_hearing(self, track: MediaStreamTrack) -> None:
        resampler = AudioResampler(format="s16", layout="mono", rate=RATE)
        while True:
            try:
                frame = await track.recv()  # (typed for every kind of track at once)
            except MediaStreamError:
                return
            if not isinstance(frame, AudioFrame):
                raise TypeError("hands' audio track carried something that is not audio")
            for out in resampler.resample(frame):
                self.ear.heard(out.to_ndarray().astype(np.int16).tobytes(), self.clock.now())


@dataclass
class Run:
    """A smoke run as it goes: the audit lines it has read, and when it began."""

    home: Home
    word: str
    offset: int
    children: Children
    pseudoterminals: Pseudoterminals
    processes: Processes
    lines: list[Line] = field(default_factory=list[Line])
    began: float = field(init=False)

    def __post_init__(self) -> None:
        self.began = self.clock.now()

    @property
    def clock(self) -> Clock:
        return self.children.clock

    def read(self) -> None:
        """The audit lines the daemon has written since the last read."""
        fresh, self.offset = audit.past(self.home.audit, self.offset)
        self.lines.extend(parsed(fresh))

    def mark(self) -> int:
        """Where the lines of a turn about to begin start: past every line written before it."""
        self.read()
        return len(self.lines)

    def reached(self, stage: Stage, shown: str) -> None:
        # [LAW:nothing-unseen] when each stage was reached, from the start of the run, and what showed it, on the command's event.
        annotate(**{f"{stage}_ms": round((self.clock.now() - self.began) * 1000), stage: shown, "reached": stage})
        print(f"ok {stage}: {shown}", flush=True)


async def until[T](
    clock: Clock, stage: Stage, seconds: float, found: Callable[[], Awaitable[T | None]], why: Callable[[], str]
) -> T:
    """What `found` finds, once it finds it within `seconds`; raises NotReached with `why` when it does not."""
    deadline = clock.now() + seconds
    while (seen := await found()) is None:
        if clock.now() > deadline:
            raise NotReached(stage, why())
        await clock.sleep(POLL_SECONDS)
    return seen


async def smoke(
    children: Children,
    pseudoterminals: Pseudoterminals,
    processes: Processes,
    home: Home,
    environment: Mapping[str, str],
) -> Exit:
    """Run the test, printing each stage as it is reached; 0 once every stage is, and the first that is not, failed."""
    # Picked by the clock's randomness, so a run on a seeded clock picks the same word every time.
    word = WORDS[int(children.clock.token(4), 16) % len(WORDS)]
    folder = (home.root / FOLDER).resolve()
    annotate(word=word, folder=folder)
    _, offset = audit.tail(home.audit, 0)
    smoked = Run(home, word, offset, children, pseudoterminals, processes)
    try:
        await _stages(smoked, folder, environment)
    except NotReached as missed:
        smoked.read()
        said = errors(smoked.lines)
        annotate(failed_at=missed.stage, daemon_errors=tuple(said))
        # [LAW:one-source-of-truth] what the run printed is what its event says it failed with.
        failed = f"{missed.stage}: {missed.why}"
        print(f"FAILED {failed}", flush=True)
        for error in said:
            print(f"  hands logged: {error}", flush=True)
        return Failed(1, failed)
    print("passed: every part of the pipeline did its share.", flush=True)
    return 0


async def _stages(smoked: Run, folder: Path, environment: Mapping[str, str]) -> None:
    home = smoked.home
    verdict = heartbeat.look(smoked.processes, home.status, smoked.clock.wall())
    match verdict:
        # The run alone: a host's agent hears and says nothing.
        case heartbeat.Up(status=heartbeat.Status(writer=heartbeat.Run())):
            smoked.reached("up", heartbeat.describe(verdict, smoked.clock.wall()))
        case _:
            raise NotReached(
                "up",
                f"{heartbeat.describe(verdict, smoked.clock.wall())}; the smoke test needs `hands run` up on this home",
            )
    # The test's own ear, no part of hands, loaded before the session joins: its failure is the test's, raised, never named
    # as a stage, and no stage's time goes on the load.
    annotate(model=transcription.MODEL, revision=transcription.REVISION)
    weights = await off_loop(transcription.weights, "fetching the smoke test's Whisper")
    await mlxthread.settles(lambda on: transcription.load(on, weights))
    claude = shutil.which("claude", path=environment.get("PATH"))
    if claude is None:
        raise NotReached("joined", "there is no `claude` on PATH")
    said = [await _synthesized(smoked.children, text) for text in SAID]
    # hands speaks of a session by its folder's name, so a live session in any folder of the smoke folder's name is one the
    # brain may take for the session the test starts; the run refuses, just before it empties the smoke folder or starts its own.
    # [LAW:single-enforcer] running as the daemon's sweep judges it.
    running, _ = live(smoked.processes, home)
    if others := [other for other in running if other.cwd.name.casefold() == folder.name.casefold()]:
        named = "; ".join(
            f"session {other.id} (pid {other.pid}) in {other.cwd}, which hands calls {other.cwd.name!r}"
            for other in others
        )
        pids = " ".join(str(other.pid) for other in others)
        raise NotReached(
            "joined",
            f"already open: {named}; the brain could take one for the session the test starts, which hands calls {folder.name!r}: close each, or end them with `kill {pids}`, then run `hands smoke` again",
        )
    # The folder holds the one file, named for this run's word, and nothing else.
    # The first run on this home: there is no folder to empty.
    with contextlib.suppress(FileNotFoundError):
        shutil.rmtree(folder)
    await asyncio.to_thread(folder.mkdir, parents=True)
    (folder / f"{smoked.word}.txt").write_text("")
    # The claude on PATH, the shim or not, is started as hands starts every claude: its auto-updater off.
    started_with = {**as_from_a_terminal(environment), **UPDATER_OFF, HOME_VARIABLE: str(home.root)}
    match await smoked.pseudoterminals.start([claude], folder, started_with):
        case NeverStarted(error=error):
            raise NotReached("joined", f"{claude} could not be started: {error}")
        case session:
            pass
    failed: BaseException | None = None
    try:
        member = await _joined(smoked, folder, claude, session, started_with)
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        caller = Caller(peer, peer.createDataChannel("talk", ordered=True), smoked.clock)
        readbacks = caller.readbacks()

        def message(frame: object) -> None:
            if isinstance(frame, str):
                readbacks.message(Payload.parse(frame.encode()).fields)

        channel: DataChannel = caller.channel
        _ = channel.on("message", message)
        try:
            await _called(home, caller)
            smoked.reached("called", f"hands answered a call at https://127.0.0.1:{home.phone_port}")
            await _turns(smoked, caller, member.id, said, weights)
        finally:
            for task in caller.tasks:
                task.cancel()
            await readbacks.close()
            await peer.close()
    except BaseException as error:
        # Held until the session is stopped, which every way the run ends does first, a cancel among them.
        failed = error
    # [LAW:single-enforcer] the session is stopped once, however the run ends, and an end hands could not reap or lost
    # is said on the session's own event as well.
    stopped = await session.stop()
    match failed:
        case NotReached() as missed:
            # [LAW:nothing-unseen] how the session ended is part of why a stage it took part in was not reached: as it
            # ended of itself, as the stop ended it, still running, or as the stop could not.
            raise NotReached(missed.stage, f"{missed.why}; the smoke session {child.said(stopped)}") from missed
        case _ if isinstance(stopped, child.Unreaped | child.Lost):
            # [LAW:no-silent-failure] a session hands could not reap, or whose end it lost, fails a run no stage failed,
            # what else failed it kept as the cause; a stage not reached says it in its why.
            raise RuntimeError(f"the smoke test's Claude Code {child.said(stopped)}") from failed
        case None:
            pass
        case _:
            raise failed


async def _joined(
    smoked: Run, folder: Path, claude: str, session: ClaudeCode, started_with: Mapping[str, str]
) -> Membership:
    """The membership the smoke session, started with `started_with`, joins hands as, once it has; NotReached where it
    ends first, or has not joined by JOIN_SECONDS, saying the first screen Claude Code holds it at where its state says
    that is the cause."""
    home = smoked.home

    async def found() -> Membership | None:
        # Read beside the daemon, as its sweep reads them, not from its registry; a file being written is read again
        # at the next poll.
        running, _ = live(smoked.processes, home)
        if (member := joined(running, session.pid, smoked.processes.table())) is not None:
            return member
        # [LAW:no-silent-failure] a session that ended unjoined never joins: said at once, how it ended with the stage's
        # failure (`smoke`).
        if session.exit.done():
            raise NotReached("joined", f"`{claude}` started in {folder} ended before it joined hands")
        return None

    def unjoined() -> str:
        waited = f"`{claude}` started in {folder} never joined hands in {JOIN_SECONDS:.0f}s"
        unwritten = f"{waited}: hands kept no membership for it in {home.memberships} from what its hooks spooled in {home.spool}"
        # Read as the deadline passes: what Claude Code's state says then, the state the session was started on, never
        # what its terminal shows.
        match state_file(started_with, folder):
            case Unread(reason=reason):
                return f"{unwritten}; {untold(reason)}"
            case state:
                pass
        match first_screen(read(state, folder)):
            case FirstScreen() as screen:
                return f"{waited}: {held_at(screen, folder, state)}, which nobody at the smoke test's terminal answers: answer it in a `claude` of your own in {folder}"
            case None:
                return unwritten
            case Unread() as unread:
                return f"{unwritten}; {untold(unreadable(state, unread))}"

    member = await until(smoked.clock, "joined", JOIN_SECONDS, found, unjoined)
    annotate(session=member.id)
    if member.fritter is None:
        raise NotReached(
            "joined",
            f"session {member.id} joined hands, but not under fritter, so hands cannot type into it: `{claude}` is not hands' shim; put {home.bin} first on PATH",
        )
    smoked.reached("joined", f"session {member.id}, under fritter, from `{claude}`")
    return member


async def _called(home: Home, caller: Caller) -> None:
    """The call up, as the page puts it up: its offer answered with the phone's token, and its channel open."""
    opened = asyncio.Event()
    caller.channel.on("open", opened.set)
    caller.peer.addTransceiver("audio", direction="recvonly")

    @caller.peer.on("track")
    def heard(track: MediaStreamTrack) -> None:
        caller.tasks.append(asyncio.create_task(caller.keep_hearing(track), name="the smoke test's ear"))

    await caller.peer.setLocalDescription(await caller.peer.createOffer())
    try:
        # hands' own certificate, which names 127.0.0.1, is the one authority this call trusts.
        trusted = ssl.create_default_context(cafile=home.phone / "own.crt")
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=CALL_SECONDS)) as client,
            client.post(
                f"https://127.0.0.1:{home.phone_port}/offer",
                json={
                    "sdp": caller.peer.localDescription.sdp,
                    "type": "offer",
                    "rate": RATE,
                    "page": "the smoke test",
                    "readback": "pcm",
                    "claim": "take",
                },
                headers={"Authorization": bearer(phone_token(caller.clock, home))},
                ssl=trusted,
            ) as answered,
        ):
            if answered.status != 200:
                raise NotReached("called", f"hands refused the call ({answered.status}): {await answered.text()}")
            answer: object = await answered.json()
    except (OSError, Rejected, aiohttp.ClientError, json.JSONDecodeError) as error:
        raise NotReached("called", f"hands' phone page at port {home.phone_port} could not be called: {error}") from error
    match answer:
        case {"sdp": str(sdp), "type": "answer"}:
            await caller.peer.setRemoteDescription(RTCSessionDescription(sdp, "answer"))
        case other:
            raise NotReached("called", f"hands answered the offer with {other!r}, which is no answer")
    try:
        async with caller.clock.timeout(CALL_SECONDS):
            await opened.wait()
    except TimeoutError:
        raise NotReached(
            "called",
            f"the call's channel did not open within {CALL_SECONDS:.0f}s; the connection is {caller.peer.connectionState}",
        ) from None
    caller.tasks.append(asyncio.create_task(caller.keep_sending(), name="the smoke test's voice"))


async def _turns(smoked: Run, caller: Caller, session: SessionId, said: Sequence[bytes], weights: Path) -> None:
    asking, sending, questioning = said

    def logged(stage: Logged, since: int, what: str) -> Callable[[], Awaitable[str]]:
        async def found() -> str | None:
            caller.up(stage)
            smoked.read()
            return proof(stage, smoked.lines[since:], session)

        return lambda: until(
            smoked.clock,
            stage,
            FINISH_SECONDS if stage == "finished" else TURN_SECONDS,
            found,
            lambda: f"no {what} in the audit log in the time allowed",
        )

    async def told_back(stage: Stage, released: float, holds: str) -> str:
        """What hands said back after `released`, transcribed, once it holds the word `holds`."""
        heard: list[str] = []
        transcribed_to: list[float] = []

        async def found() -> str | None:
            caller.up(stage)
            last = caller.ear.finished_speaking(released, smoked.clock.now())
            if last is None or last in transcribed_to:
                return None
            transcribed_to.append(last)
            heard[:] = [await _transcribed(weights, caller.ear.since(released))]
            return f"hands said {heard[0]!r}" if holds in heard[0].casefold() else None

        return await until(
            smoked.clock,
            stage,
            TURN_SECONDS,
            found,
            lambda: (
                f"what hands said back never named {holds!r}: it said {heard[0]!r}"
                if heard
                else "hands said nothing back on the call"
            ),
        )

    # The request: heard, and hands answering aloud about the session.
    since = smoked.mark()
    released = await caller.say("heard", asking)
    smoked.reached("heard", await logged("heard", since, "transcription of the clip (ClipHeard)")())
    smoked.reached("answered", await told_back("answered", released, FOLDER))

    # The go-ahead: the draft typed into the session, and the session's turn run to its end.
    since = smoked.mark()
    released = await caller.say("typed", sending)
    smoked.reached("typed", await logged("typed", since, f"send to session {session} (Typing)")())
    smoked.reached("finished", await logged("finished", since, f"Stop hook from session {session}")())

    async def idle() -> bool | None:
        return (
            True
            if caller.ear.last_voiced is None or smoked.clock.now() - caller.ear.last_voiced >= IDLE_TIMEOUT_SECONDS
            else None
        )

    # [LAW:no-ambient-temporal-coupling] hands may tell the user of the session's finished turn unasked; the question waits
    # for that telling's fate to be settled, held or played to its end, then for the call to go quiet, so the question
    # cuts nothing off and is what is answered.
    telling = await logged("told", since, f"settled telling of session {session}'s turn (utterance)")()
    annotate(telling=telling)
    print(f"   {telling}", flush=True)
    await until(
        smoked.clock,
        "told",
        TURN_SECONDS,
        idle,
        lambda: "hands never stopped speaking after telling of the session's turn",
    )

    # The question: what the session said, told back aloud.
    released = await caller.say("told", questioning)
    smoked.reached("told", await told_back("told", released, smoked.word))


async def _transcribed(weights: Path, audio: bytes) -> str:
    """`audio`, as the Whisper hands transcribes with hears it, unprompted."""
    heard = await mlxthread.settles(lambda on: transcription.segments(on, weights, clips.decoded(audio), None))
    return " ".join(segment.text for segment in heard).strip()


async def _synthesized(children: Children, text: str) -> bytes:
    """`text` in macOS's own voice, as 16-bit mono at RATE."""
    with tempfile.TemporaryDirectory(prefix="hands-smoke-") as directory:
        spoken = Path(directory) / "said.wav"
        # The test's own voice, no part of hands: its failure is the test's, raised, never named as a stage of the pipeline.
        ran = await children.run("say", "-o", str(spoken), f"--data-format=LEI16@{RATE}", text, limit=30.0)
        match ran:
            case child.Ran(ending=waitstatus.Exited(code=0)):
                pass
            case child.Ran() | child.NeverStarted() | child.Unreaped() | child.Lost():
                raise RuntimeError(f"`say` could not synthesize what the test says: `say` {child.said(ran)}")
        with wave.open(str(spoken), "rb") as read:
            return read.readframes(read.getnframes())


def run_smoke(children: Children, pseudoterminals: Pseudoterminals, processes: Processes, home: Home) -> Exit:
    """`hands smoke`, as the CLI runs it."""
    return asyncio.run(smoke(children, pseudoterminals, processes, home, os.environ))
