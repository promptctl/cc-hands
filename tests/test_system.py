"""The system channel: what hands says about itself, and where it goes when speech or the model is what failed."""

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import pytest
from conftest import patiently, running
from fakechildren import FakeChildren
from fakeprocesses import Running, processes
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.errors import ErrorCategory

from hands.clock import SYSTEM
from hands.core.place import ClientCall
from hands.core.runningon import LaunchedOn, RunningOn
from hands.core.spoken import spoken
from hands.core.stopfailure import LoginExpired
from hands.daemon import notify
from hands.daemon.cli import crashed_before
from hands.daemon.notify import notification_command, post_notification
from hands.sessions import child, heartbeat
from hands.sessions.audit import Announced, Entry
from hands.sessions.home import Home
from hands.virtualclock import VirtualClock
from hands.voice.clipowner import ClipOwner
from hands.voice.clips import Clip, Sound
from hands.voice.devicechoice import Instead, Missing, Off
from hands.voice.floorcontrol import Gate, GateWritten, Move
from hands.voice.microphone import Devices
from hands.voice.player import LineFrame, Lines, Player
from hands.voice.system import (
    THROTTLE_SECONDS,
    AudioMoved,
    MicrophoneOff,
    ModelActedUntold,
    ModelFailed,
    ModelFault,
    ModelReplyEmpty,
    ModelUnanswered,
    ModelUnreachable,
    NoMicrophone,
    Post,
    Say,
    Started,
    StopFailed,
    SystemChannel,
    SystemFact,
    TranscriptionFailed,
    TurnTimedOut,
    Unrouted,
    UsageLimitReached,
    alarm,
    system_text,
    told,
)
from hands.voice.turnstop import TurnFailed, TurnResolved, Words

BUILT_IN = Devices(input="MacBook Pro Microphone", output="MacBook Pro Speakers")
DEAF = Devices(input=None, output="Mac mini Speakers")
# The devices config.toml names are missing, so each side is on the default instead.
STAND_INS = Devices(
    input=Instead("MacBook Pro Microphone", "AirPods"), output=Instead("MacBook Pro Speakers", "AirPods")
)
OPUS = RunningOn("claude-opus-5-5", 45_231)


@pytest.mark.parametrize(
    ("fact", "said"),
    [
        (
            Started(after_crash=False, running_on=OPUS, devices=BUILT_IN),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used.",
        ),
        (
            Started(after_crash=True, running_on=OPUS, devices=BUILT_IN),
            "hands is back on claude-opus-5-5 after a crash, with 45231 tokens of context used.",
        ),
        # A count of zero is said as one, and of one as one.
        (
            Started(after_crash=False, running_on=RunningOn("claude-opus-5-5", 0), devices=BUILT_IN),
            "hands is up on claude-opus-5-5, with no tokens of context used.",
        ),
        (
            Started(after_crash=False, running_on=RunningOn("claude-opus-5-5", 1), devices=BUILT_IN),
            "hands is up on claude-opus-5-5, with one token of context used.",
        ),
        # Where Claude Code reported no count, none is said.
        (
            Started(after_crash=False, running_on=RunningOn("claude-sonnet-5-5", None), devices=BUILT_IN),
            "hands is up on claude-sonnet-5-5, its context used not known.",
        ),
        (
            Started(after_crash=False, running_on=RunningOn("claude-sonnet-5-5", None), devices=DEAF),
            "hands is up on claude-sonnet-5-5, its context used not known, but there is no microphone, so it cannot hear you.",
        ),
        (
            Started(after_crash=False, running_on=LaunchedOn("claude-sonnet-5-5", "late"), devices=BUILT_IN),
            "hands is up, launched on claude-sonnet-5-5, though Claude Code had not said what it runs on as hands started.",
        ),
        (
            Started(after_crash=False, running_on=LaunchedOn("claude-sonnet-5-5", "unparsed"), devices=BUILT_IN),
            "hands is up, launched on claude-sonnet-5-5, though what Claude Code said it runs on could not be read.",
        ),
        (
            Started(after_crash=True, running_on=LaunchedOn("claude-sonnet-5-5", "late"), devices=DEAF),
            "hands is back after a crash, launched on claude-sonnet-5-5, though Claude Code had not said what it runs on as hands started, but there is no microphone, so it cannot hear you.",
        ),
        (
            Started(after_crash=False, running_on=OPUS, devices=DEAF),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, but there is no microphone, so it cannot hear you.",
        ),
        (
            Started(after_crash=True, running_on=OPUS, devices=DEAF),
            "hands is back on claude-opus-5-5 after a crash, with 45231 tokens of context used, but there is no microphone, so it cannot hear you.",
        ),
        (AudioMoved(DEAF), "No microphone: hands cannot hear you. Speaking on Mac mini Speakers."),
        (
            Started(after_crash=False, running_on=OPUS, devices=STAND_INS),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, listening on AirPods in place of the missing MacBook Pro Microphone, speaking on AirPods in place of the missing MacBook Pro Speakers.",
        ),
        (
            Started(
                after_crash=False,
                running_on=OPUS,
                devices=Devices(input="MacBook Pro Microphone", output=Instead("MacBook Pro Speakers", "AirPods")),
            ),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, speaking on AirPods in place of the missing MacBook Pro Speakers.",
        ),
        (
            Started(
                after_crash=False,
                running_on=OPUS,
                devices=Devices(input=Missing("MacBook Pro Microphone"), output="Mac mini Speakers"),
            ),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, but MacBook Pro Microphone is missing and there is no other microphone, so it cannot hear you.",
        ),
        (
            AudioMoved(Devices(input="MacBook Pro Microphone", output=Instead("MacBook Pro Speakers", "AirPods"))),
            "Audio moved: listening on MacBook Pro Microphone, speaking on AirPods in place of the missing MacBook Pro Speakers.",
        ),
        (
            AudioMoved(Devices(input=Missing("MacBook Pro Microphone"), output="Mac mini Speakers")),
            "No microphone: MacBook Pro Microphone is missing, so hands cannot hear you. Speaking on Mac mini Speakers.",
        ),
        (NoMicrophone(), "There is no microphone, so hands cannot hear you."),
        (MicrophoneOff(), "The microphone is off in config.toml, so hands cannot hear you."),
        (
            Started(after_crash=False, running_on=OPUS, devices=Devices(input=Off(), output="Mac mini Speakers")),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, but the microphone is off in config.toml, so it cannot hear you.",
        ),
        (
            Started(after_crash=False, running_on=OPUS, devices=Devices(input="MacBook Pro Microphone", output=Off())),
            "hands is up on claude-opus-5-5, with 45231 tokens of context used, the speaker is off in config.toml.",
        ),
        (
            AudioMoved(Devices(input=Off(), output="Mac mini Speakers")),
            "The microphone is off in config.toml, so hands cannot hear you. Speaking on Mac mini Speakers.",
        ),
        (
            AudioMoved(Devices(input=None, output=Off())),
            "No microphone: hands cannot hear you. The speaker is off in config.toml.",
        ),
        (
            AudioMoved(Devices(input="MacBook Pro Microphone", output=Off())),
            "Audio moved: listening on MacBook Pro Microphone, the speaker is off in config.toml.",
        ),
        (ModelUnreachable(), "The language model is unreachable."),
        (ModelFailed(ErrorCategory.RATE_LIMIT), "The language model failed: rate limit."),
        # In hands' words and with hands' fix, never Claude Code's, which names its own /login.
        (
            LoginExpired(StopFailed("invalid_request", "Login expired · Run /login to sign in again")),
            "The brain's login has expired, so every turn fails: `hands login`, then `hands restart`.",
        ),
        (StopFailed("invalid_request", "Prompt is too long"), "The brain failed: Prompt is too long."),
        (
            StopFailed("server_error", "API Error: Request timed out."),
            "The brain failed: API Error: Request timed out.",
        ),
        (StopFailed("authentication_failed", None), "The brain failed: authentication failed."),
        (StopFailed(None, None), "The brain failed, and Claude Code did not say why."),
        (ModelReplyEmpty(), "The language model sent back nothing."),
        (ModelUnanswered(), "The language model gave no answer to that turn."),
        (ModelActedUntold(), "The language model did not say how that went."),
        (UsageLimitReached(None), "The language model's usage limit is reached."),
        (TranscriptionFailed(), "Speech recognition failed for that turn."),
        (TurnTimedOut(), "That turn ran 5 minutes, so hands sent it and stopped recording."),
    ],
)
def test_each_fact_is_said_from_its_template(fact: SystemFact, said: str) -> None:
    assert system_text(fact) == said


@pytest.mark.parametrize(
    ("move", "devices", "said"),
    [
        ("start", DEAF, (NoMicrophone(),)),
        ("listen", DEAF, (NoMicrophone(),)),
        ("listen", BUILT_IN, ()),
        ("stop", DEAF, ()),
        ("drop", DEAF, ()),
        ("start", BUILT_IN, ()),
        ("timeout", BUILT_IN, (TurnTimedOut(),)),
        ("timeout", DEAF, ()),
        ("start", Devices(input=Missing("MacBook Pro Microphone"), output="Mac mini Speakers"), (NoMicrophone(),)),
        ("start", Devices(input=Off(), output="Mac mini Speakers"), (MicrophoneOff(),)),
        ("listen", Devices(input=Off(), output=Off()), (MicrophoneOff(),)),
        ("timeout", Devices(input=Off(), output="Mac mini Speakers"), ()),
        ("start", STAND_INS, ()),
    ],
)
def test_a_move_the_tone_alone_would_leave_unexplained_is_said(
    move: Move, devices: Devices, said: tuple[SystemFact, ...]
) -> None:
    assert told(move, devices) == said


class Services:
    def __init__(self) -> None:
        self.stt, self.llm, self.tts, self.transport = (
            FrameProcessor(),
            FrameProcessor(),
            FrameProcessor(),
            FrameProcessor(),
        )

    def alarm(self, error: ErrorFrame) -> object:
        return alarm(error, stt=self.stt, llm=self.llm, tts=self.tts)


RETURNS = datetime(2026, 10, 1, tzinfo=UTC).timestamp()


@pytest.mark.parametrize(
    ("exception", "category", "fact"),
    [
        # The brain's stage has read the fact off the wire already, and it is said as read.
        (ModelFault(UsageLimitReached(RETURNS)), ErrorCategory.UNKNOWN, UsageLimitReached(RETURNS)),
        (ModelFault(ModelUnreachable()), ErrorCategory.UNKNOWN, ModelUnreachable()),
        (ModelFault(ModelReplyEmpty()), ErrorCategory.UNKNOWN, ModelReplyEmpty()),
        # Anything else keeps its category, and none of its own text is said: it can carry ids, counts and URLs.
        (RuntimeError("boom"), ErrorCategory.UNKNOWN, ModelFailed(ErrorCategory.UNKNOWN)),
        (RuntimeError("overloaded"), ErrorCategory.SERVER, ModelFailed(ErrorCategory.SERVER)),
    ],
)
def test_a_fault_the_brains_stage_read_is_said_as_itself_and_any_other_failure_by_its_category(
    exception: Exception, category: ErrorCategory, fact: SystemFact
) -> None:
    services = Services()
    error = ErrorFrame(
        f"Unknown error occurred: {exception}", exception=exception, processor=services.llm, category=category
    )
    assert services.alarm(error) == Say(fact)


def test_the_limit_is_said_to_lift_in_the_listeners_own_time() -> None:
    # The zone is the process's, so it is put back exactly as found, and re-read, before any other test runs.
    before = os.environ.get("TZ")
    os.environ["TZ"] = "America/Denver"
    time.tzset()
    try:
        assert (
            system_text(UsageLimitReached(RETURNS))
            == "The language model's usage limit is reached, until September 30 at 6:00 PM."
        )
    finally:
        if before is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = before
        time.tzset()


def test_an_error_is_told_by_the_processor_that_raised_it() -> None:
    services = Services()
    assert services.alarm(ErrorFrame("bad key", processor=services.llm, category=ErrorCategory.AUTHENTICATION)) == Say(
        ModelFailed(ErrorCategory.AUTHENTICATION)
    )
    assert services.alarm(ErrorFrame("boom", processor=services.stt)) == Say(TranscriptionFailed())
    assert services.alarm(ErrorFrame("no voice", processor=services.tts)) == Post("no voice")
    # An error that names no processor is not the model's.
    assert services.alarm(ErrorFrame("lost")) == Unrouted("no processor", "lost")
    assert services.alarm(ErrorFrame("device gone", processor=services.transport)) == Unrouted(
        str(services.transport), "device gone"
    )


async def test_a_turn_failure_is_only_announced_to_its_originating_call() -> None:
    services, speaker = Services(), Recorder()
    posted: list[str] = []

    async def notify(text: str) -> bool:
        posted.append(text)
        return True

    post: Callable[[str], Awaitable[bool]] = notify
    channel = SystemChannel(speaker, speaker, post, lambda _: None, VirtualClock())
    calls = [ClientCall("A", "one"), ClientCall("B", "two")]
    for call in calls:
        problem = TurnFailed(error="failed to transcribe", processor=services.stt, reply_to=call)
        await channel.sound(alarm(problem, stt=services.stt, llm=services.llm, tts=services.tts))
    assert [f.reply_to for f in speaker.frames if isinstance(f, LineFrame)] == calls
    await speaker.set_usable(False)
    await channel.sound(Say(ModelUnreachable(), calls[0], "turn"))
    assert posted == []


class Recorder(Lines):
    """The TTS service and the lines ahead of it at once: what is queued on it, and whether it is usable."""

    def __init__(self) -> None:
        super().__init__(Player(lambda _: None))
        self.frames: list[Frame] = []

    @override
    async def queue_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM, callback: object = None
    ) -> None:
        await asyncio.sleep(0)  # a real processor's queue is awaited, and the channel must hold across it
        self.frames.append(frame)


async def test_a_fact_goes_to_speech_while_it_works_and_to_the_screen_when_it_does_not() -> None:
    tts, posted = Recorder(), list[str]()

    async def notify(text: str) -> bool:
        posted.append(text)
        return True

    recorded: list[Entry] = []
    channel = SystemChannel(tts, tts, notify, recorded.append, SYSTEM)
    await channel.say(ModelUnreachable())
    # Kept out of the model's context: there it would read as the model's own reply.
    assert [
        (type(frame), getattr(frame, "text", None), getattr(frame, "append_to_context", None)) for frame in tts.frames
    ] == [(LineFrame, "The language model is unreachable.", False)]
    await tts.set_usable(False)
    await channel.say(TranscriptionFailed())
    await channel.sound(Post("no voice"))
    assert len(tts.frames) == 1
    assert posted == [
        "hands cannot speak, so: Speech recognition failed for that turn.",
        "hands cannot speak: no voice",
    ]
    assert recorded == [
        Announced("The language model is unreachable.", "speech"),
        Announced("Speech recognition failed for that turn.", "screen"),
        Announced("hands cannot speak: no voice", "screen"),
    ]


async def test_a_hub_without_a_desk_speaks_a_fault_only_to_the_call_that_asked() -> None:
    tts = Recorder()
    recorded: list[Entry] = []
    channel = SystemChannel(tts, tts, None, recorded.append, VirtualClock())
    await channel.say(TranscriptionFailed())
    await channel.sound(Post("no voice"))
    assert not tts.frames
    assert not recorded

    call = ClientCall("browser", "first")
    await channel.say(TranscriptionFailed(), call, "turn-one")
    assert len(tts.frames) == 1
    line = tts.frames[0]
    assert isinstance(line, LineFrame)
    assert (line.reply_to, line.turn_id) == (call, "turn-one")
    assert recorded == [Announced("Speech recognition failed for that turn.", "speech")]


def speaking(clock: VirtualClock) -> tuple[Recorder, list[Entry], SystemChannel]:
    """A channel whose speech works, so nothing it says should reach the screen."""
    tts, recorded = Recorder(), list[Entry]()

    async def notify(_text: str) -> bool:
        raise AssertionError("speech works, so nothing goes to the screen")

    return tts, recorded, SystemChannel(tts, tts, notify, recorded.append, clock)


def said(tts: Recorder) -> list[str | None]:
    return [getattr(frame, "text", None) for frame in tts.frames]


async def test_a_fact_repeated_through_one_burst_is_said_once() -> None:
    """Push-to-talk held down on 2026-09-22 queued hundreds of empty turns, and this channel reported each one every 0.43 s
    for as long as they drained. A fault that recurs recurs in bursts, and a burst that fills the only channel the
    daemon has is not a loud failure but a jammed one."""
    clock = VirtualClock()
    tts, recorded, channel = speaking(clock)
    for _ in range(200):
        await channel.say(TranscriptionFailed())
        clock.advance(0.43)
    assert said(tts) == ["Speech recognition failed for that turn."] * 9  # 200 turns over 86 s, not 200 sentences
    # The audit says a thing was announced only where it was: what a burst costs is the saying, not the knowing.
    assert recorded == [Announced("Speech recognition failed for that turn.", "speech")] * 9


async def test_a_brain_failing_one_way_through_one_burst_is_said_once_however_its_words_differ() -> None:
    """What Claude Code shows for a failure can name a request id or a time, so it differs every time the same failure
    happens; the burst is the failure's kind, and a different kind is news."""
    clock = VirtualClock()
    tts, _, channel = speaking(clock)
    await channel.say(StopFailed("server_error", "API Error: Connection lost mid-response. req_1"))
    await channel.say(StopFailed("server_error", "API Error: Connection lost mid-response. req_2"))
    await channel.say(StopFailed("invalid_request", "Prompt is too long"))
    assert said(tts) == [
        "The brain failed: API Error: Connection lost mid-response. req_1.",
        "The brain failed: Prompt is too long.",
    ]


async def test_an_expired_login_is_said_once_through_its_burst_in_either_wording_and_again_once_it_has_passed() -> None:
    """Every turn fails while the login is expired, each saying so: the burst is the expiry, whichever wording Claude
    Code ended a turn with."""
    clock = VirtualClock()
    tts, _, channel = speaking(clock)
    for stop in (
        StopFailed(
            "invalid_request", "Login expired · Run /login to sign in again, or re-authenticate your Anthropic profile"
        ),
        StopFailed("authentication_failed", "Login expired · Please run /login"),
    ) * 3:
        await channel.say(LoginExpired(stop))
        clock.advance(0.43)
    assert said(tts) == ["The brain's login has expired, so every turn fails: `hands login`, then `hands restart`."]
    clock.advance(THROTTLE_SECONDS)
    await channel.say(LoginExpired(StopFailed("authentication_failed", "Login expired · Please run /login")))
    assert said(tts) == ["The brain's login has expired, so every turn fails: `hands login`, then `hands restart`."] * 2
    # Heard as the code spans' words, naming hands' commands and none of Claude Code's.
    assert (
        spoken(str(said(tts)[0])).text
        == "The brain's login has expired, so every turn fails: hands login, then hands restart."
    )


async def test_a_fault_that_is_still_happening_is_said_again_once_its_burst_has_passed() -> None:
    """Nothing else is ever said while a model is down, so only time can end the burst. Suppressing until
    something else was said would leave a user pressing a key at a daemon that has gone permanently silent."""
    clock = VirtualClock()
    tts, _, channel = speaking(clock)
    await channel.say(TranscriptionFailed())
    clock.advance(THROTTLE_SECONDS - 0.01)
    await channel.say(TranscriptionFailed())
    assert said(tts) == ["Speech recognition failed for that turn."]
    clock.advance(0.01)
    await channel.say(TranscriptionFailed())
    assert said(tts) == ["Speech recognition failed for that turn."] * 2


async def test_two_faults_taking_turns_do_not_between_them_defeat_the_burst() -> None:
    """Two faults can interleave, as a turn that fails and a press with no microphone. Were the window one slot
    wide, each would be news to the other and the pair would speak at the full jammed cadence."""
    clock = VirtualClock()
    tts, _, channel = speaking(clock)
    for fact in (TranscriptionFailed(), NoMicrophone()) * 20:
        await channel.say(fact)
        clock.advance(0.43)
    assert said(tts) == [
        "Speech recognition failed for that turn.",
        "There is no microphone, so hands cannot hear you.",
        "Speech recognition failed for that turn.",
        "There is no microphone, so hands cannot hear you.",
    ]


async def test_two_model_failures_of_different_kinds_are_both_heard() -> None:
    """The facts carry what differs, so sameness is the type's answer and not a comparison of sentences."""
    clock = VirtualClock()
    tts, _, channel = speaking(clock)
    for fact in (
        ModelFailed(ErrorCategory.CONNECTIVITY),
        ModelFailed(ErrorCategory.CONNECTIVITY),
        ModelFailed(ErrorCategory.RATE_LIMIT),
    ):
        await channel.say(fact)
    assert len(tts.frames) == 2
    for fact in (UsageLimitReached(RETURNS), UsageLimitReached(RETURNS)):
        await channel.say(fact)
    assert len(tts.frames) == 3


async def test_the_screen_is_not_filled_by_a_burst_either() -> None:
    """A TTS that fails raises one error frame per frame it was handed, and the screen jams exactly as the ear
    did — the same window, taken from the other path. Pipecat's text for a silent utterance carries a fresh
    context id each time, so a window taken on the sentence rather than on the fault would never once close."""
    clock, posted = VirtualClock(), list[str]()

    async def notify(text: str) -> bool:
        posted.append(text)
        return True

    channel = SystemChannel(Recorder(), Recorder(), notify, lambda _: None, clock)
    for turn in range(200):
        await channel.sound(Post(f"TTS context 0000-{turn:04d} completed with no audio"))
        clock.advance(0.43)
    assert len(posted) == 9  # 200 turns over 86 s, not 200 notifications
    assert posted[0] == "hands cannot speak: TTS context 0000-0000 completed with no audio"


async def test_a_post_the_screen_refused_is_not_taken_for_one_the_user_saw() -> None:
    """A run started over ssh may have no GUI session to post into, so osascript refuses every time. The refusal is no
    announcement and goes on no audit — and it still costs one attempt, because a screen that always says no is
    the one case where recording only what landed would hammer it at the jammed cadence forever."""
    clock, recorded, attempts = VirtualClock(), list[Entry](), list[str]()

    async def notify(text: str) -> bool:
        attempts.append(text)
        return False

    tts = Recorder()
    await tts.set_usable(False)
    channel = SystemChannel(tts, tts, notify, recorded.append, clock)
    for _ in range(200):
        await channel.say(TranscriptionFailed())
        clock.advance(0.43)
    assert attempts == ["hands cannot speak, so: Speech recognition failed for that turn."] * 9
    assert recorded == []


async def test_a_burst_that_arrives_all_at_once_is_still_said_once() -> None:
    """Pipecat registers `on_pipeline_error` async (`sync: bool = False`), so it dispatches each error on its own
    task and a dead TTS puts one of these in flight per queued frame. A window taken after the delivery rather
    than at the decision is a window that none of them would have seen, and the jam comes straight back."""
    posted, tts = list[str](), Recorder()

    async def notify(text: str) -> bool:
        await asyncio.sleep(0)  # the await they are all in flight across
        posted.append(text)
        return True

    channel = SystemChannel(tts, tts, notify, lambda _: None, VirtualClock())
    await asyncio.gather(
        *(channel.sound(Post(f"TTS context 0000-{turn:04d} completed with no audio")) for turn in range(200))
    )
    assert posted == ["hands cannot speak: TTS context 0000-0000 completed with no audio"]
    await asyncio.gather(*(channel.say(TranscriptionFailed()) for _ in range(200)))
    assert said(tts) == ["Speech recognition failed for that turn."]


class Said:
    """A transcriber that says, for each clip in turn, the words given, nothing, or fails."""

    def __init__(self, *said: str | Exception | None) -> None:
        self.said = list(said)

    async def transcribed(self, clip: Clip, sound: Sound) -> str | None:
        match self.said.pop(0):
            case Exception() as error:
                raise error
            case text:
                return text


class Told(FrameProcessor):
    """What comes out of the clip owner for the turn: each clip's frames from its words, if any, to its resolution."""

    def __init__(self) -> None:
        super().__init__()  # (untyped in Pipecat)
        self.clips: list[list[type[Frame]]] = [[]]

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case Words() | TurnResolved():
                self.clips[-1].append(type(frame))
                if isinstance(frame, TurnResolved):
                    self.clips.append([])
            case _:
                pass
        await self.push_frame(frame, direction)


async def test_the_clip_owner_is_done_with_every_clip_and_says_nothing_of_one_it_heard_nothing_in() -> None:
    owner, told = (
        ClipOwner(SYSTEM, Said(None, "what time is it", RuntimeError("model failed")), (), lambda _: None),
        Told(),
    )
    async with running([owner, told]) as run:
        # Three turns sent, one for each transcription.
        gate = Gate()
        for _ in range(3):
            options = (
                gate.after("start", "push-to-talk"),
                gate.after("start", "push-to-talk").after("stop", "push-to-talk"),
            )
            for gate in options:
                await run.worker.queue_frames(
                    [GateWritten(gate=gate), gate.framed(b"\x00\x00", b"\x00\x00", None, 16000, 1)]
                )
        async with asyncio.timeout(10):
            await patiently(lambda: len(told.clips) >= 4, lambda: len(told.clips))
        # Every transcription ends with the owner done with its clip, and one it heard nothing in yields nothing else: no
        # frame that could reach the speaker; one that failed is said aloud as an error from the owner.
        assert told.clips[:3] == [[TurnResolved], [Words, TurnResolved], [TurnResolved]]
        [failed] = run.errors
        assert failed.processor is owner
        assert failed.error == "Clip 3 could not be transcribed: RuntimeError: model failed"
        assert failed.category is not None
        assert not failed.category.is_permanent
        assert owner.is_usable


def test_the_notification_text_is_an_argument_not_part_of_the_script() -> None:
    command = notification_command('-say "hi" \\ now')
    assert command[-2:] == ["--", '-say "hi" \\ now']
    assert all('"hi"' not in part for part in command[:-1])


async def test_a_notification_osascript_never_posts_is_refused_and_said() -> None:
    stuck = child.Ran(
        child.Killed(child.Kill(child.Limit(notify.POST_TIMEOUT_SECONDS))), child.Captured(b""), child.Captured(b"")
    )
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(message.record["message"]), level="ERROR")
    try:
        assert await post_notification("hello", FakeChildren(VirtualClock(), {"osascript": stuck})) is False
    finally:
        logger.remove(sink)
    assert errors == [
        f"osascript did not post 'hello': osascript was killed with SIGKILL, because it ran past {notify.POST_TIMEOUT_SECONDS:.1f}s"
    ]


# A run's pid, which a process started long before its heartbeat holds, and one no process holds.
RUNS, GONE = 4242, 4343


@pytest.mark.parametrize(
    ("pipeline", "pid", "written_ago", "crashed"),
    [
        (None, GONE, 0, False),  # never ran
        ("stopped", GONE, 0, False),
        ("running", GONE, 0, True),
        ("starting", GONE, 0, True),
        ("running", RUNS, 0, False),  # up: this is not a restart
        ("running", RUNS, 60, True),  # hung, and something now holds its pid
    ],
)
def test_a_run_crashed_when_its_last_heartbeat_was_not_a_stop_and_it_is_not_beating(
    pipeline: heartbeat.Lifecycle | None, pid: int, written_ago: int, crashed: bool, tmp_path: Path
) -> None:
    home = Home(tmp_path)
    now = datetime.now(UTC)
    if pipeline is not None:
        heartbeat.write(
            home.status,
            heartbeat.Status(
                pid,
                now,
                now - timedelta(seconds=written_ago),
                heartbeat.HEARTBEAT,
                pipeline,
                0,
                None,
                heartbeat.Run(None, False, ()),
            ),
        )
    assert crashed_before(SYSTEM, processes(Running(RUNS)), home) is crashed


def test_a_heartbeat_whose_pid_a_later_process_took_is_a_crash(tmp_path: Path) -> None:
    home = Home(tmp_path)
    day_ago = datetime.now(UTC) - timedelta(days=1)
    # A process holds the pid, but it started long after the run that wrote the heartbeat.
    heartbeat.write(
        home.status,
        heartbeat.Status(
            RUNS, day_ago, day_ago, heartbeat.HEARTBEAT, "running", 0, None, heartbeat.Run(None, False, ())
        ),
    )
    assert crashed_before(SYSTEM, processes(Running(RUNS, start=datetime.now(UTC).timestamp())), home) is True


def test_a_heartbeat_that_does_not_parse_is_not_taken_for_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = Home(tmp_path)
    home.status.write_text("{")
    assert crashed_before(SYSTEM, processes(), home) is False
    assert "not counted as a crash" in capsys.readouterr().err
