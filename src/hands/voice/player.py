"""The player: what is on the speaker, read off the frames the TTS service and the output transport push, and what is
said again on request.

The pipeline breaks model text into sentences before synthesis. Lines queues those sentences and scripted
lines together. TTS hands each on as LineText before its audio, or emits SkippedLine if it filtered it out.
A queued sentence belongs to the answer even if an interruption stops TTS before it reaches that sentence.

The output sends the same LineText ahead of the audio and a TTSTextFrame behind it. The device receipt
can arrive between them. A barge-in takes the audible position at that instant, even if the trailing frame
is still queued. The observer sees the output's pushes in order, before a downstream processor could
prioritize an interruption over the sentence end.

[LAW:single-enforcer] the one holder of `Playback`: its observer reports to it, `lines` queues to it, and the playback
tools act on it.
"""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import override

from pipecat.frames.frames import (
    AggregatedTextFrame,
    DataFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from hands.core import playback
from hands.core.place import ClientCall, LineDelivery, PlaybackReceipt, ReplyTo
from hands.core.playback import (
    Bookmark,
    InterruptedReadings,
    Labelled,
    LastOne,
    Line,
    NothingBargedIn,
    NothingSaid,
    Own,
    Playback,
    Played,
    Replay,
    hands_says,
)
from hands.sessions.audit import BargeIn, Record
from hands.voice.clips import Clip, ReplyAddress
from hands.voice.conversation import ReplyStarted
from hands.voice.spoken import FenceAggregator

Act = Callable[[Playback], tuple[Playback, Played]]


@dataclass
class LineFrame(TTSSpeakFrame):
    """A line for the speaker, and whose it is: the one way anything of hands' reaches it, queued as it passes `lines`."""

    line: Line = field(kw_only=True)
    reply_to: ReplyTo | None = field(default=None, kw_only=True)
    turn_id: str | None = field(default=None, kw_only=True)
    receipt: PlaybackReceipt | None = field(default=None, kw_only=True)
    clip: Clip | None = field(default=None, kw_only=True)

    @property
    def sample_voice(self) -> str | None:
        return self.line.sample_voice if isinstance(self.line, Labelled) else None


def line_frame(
    line: Line,
    *,
    append_to_context: bool = True,
    reply_to: ReplyTo | None = None,
    turn_id: str | None = None,
    clip: Clip | None = None,
) -> LineFrame:
    """The frame that says `line`. [LAW:one-source-of-truth] its text is the line's."""
    receipt = line.receipt if isinstance(line, Labelled) else None
    return LineFrame(
        line.text,
        append_to_context=append_to_context,
        line=line,
        reply_to=reply_to,
        turn_id=turn_id,
        clip=clip,
        receipt=receipt if receipt is not None and not receipt.played else None,
    )


@dataclass(kw_only=True)
class RoutedText(AggregatedTextFrame):
    """The sentence put on the speaker's queue, including the destination it belongs to."""

    reply_to: ReplyTo | None = None
    receipt: PlaybackReceipt | None = None


@dataclass
class LineText(RoutedText):
    """A line of hands' as the speaker hands it on to be said: the sentence Pipecat makes of a `LineFrame`, still whose it is."""

    line: Line = field(kw_only=True)


@dataclass
class SkippedLine(DataFrame):
    """The speaker took up `line` and says it as nothing, so will never hand it on."""

    line: Line
    reply_to: ReplyTo | None = None


@dataclass
class _Reading:
    playback: Playback = field(default_factory=Playback)
    last_line: int = 0
    missed: bool = False


def _as_heard(histories: tuple[_Reading, ...]) -> Playback:
    """One listener's playback in order, whether the words were private or shared."""
    current = max(histories, key=lambda history: history.last_line).playback
    earlier = [
        (mark, history.last_line)
        for history in histories
        for mark in history.playback.bookmarks
        if mark is not current.stopped
    ]
    earlier.sort(key=lambda entry: (entry[0].cut, entry[1]))
    return replace(current, interrupted=tuple(mark for mark, _ in earlier[-playback.BOOKMARKS :]))


@dataclass
class _Hearing:
    """One asked-for line and the cut, if any, that passed it on its way to the speaker."""

    receipt: PlaybackReceipt
    result: asyncio.Future[LineDelivery]
    cut: InterruptionFrame | None = None

    def settle(self, without_audio: LineDelivery) -> None:
        # [LAW:one-source-of-truth] Both a completion marker and a cut read the same destination receipt.
        if not self.result.done():
            self.result.set_result("played" if self.receipt.played_now() else without_audio)


class Player:
    """Where playback is, and the lines to say again, which `lines` hands the TTS service the moment they are asked for.

    The lines go straight to the speaker rather than through the model's stage: the call that asked for them is the
    whole reply, and a barge-in drops them from the pipeline like any sentence not yet played, while their reading holds
    them to go back to.
    """

    def __init__(
        self,
        record: Record,
        address: Callable[[], ReplyAddress] = ReplyAddress,
        when_gone: Callable[[ClientCall], asyncio.Future[None]] | None = None,
        *,
        replaying: Callable[[ReplyTo | None], None] = lambda _: None,
    ) -> None:
        self._record = record
        self._address = address
        self._when_gone = when_gone
        self._replaying = replaying
        self._shared = _Reading()
        self._listeners: dict[ReplyTo, tuple[_Reading, _Reading]] = {}
        self._position = 0
        self._reply_to: ReplyTo | None = None
        self._continuing = False
        self._on_output: ReplyTo | None = None
        self._receipt: PlaybackReceipt | None = None
        self.lines = Lines(self)
        # The output settles each asked-for line at its marker or the cut that passed it upstream.
        self._hearing: dict[int, _Hearing] = {}
        # [LAW:no-shared-mutable-globals] each `next_barge_in` waiting on the next barge-in to reach the output, which settles it.
        self._barge_ins_waiting: set[asyncio.Future[InterruptedReadings]] = set()

    @property
    def waiting(self) -> int:
        """How many readings cut off wait to be gone back to."""
        return len(_as_heard(self._histories(self._address().destination)).bookmarks)

    def _histories(self, destination: ReplyTo | None) -> tuple[_Reading, ...]:
        if destination is None:
            return (self._shared,)
        if isinstance(destination, ClientCall) and self._when_gone is not None:
            gone = self._when_gone(destination)
            if gone.done():
                return (_Reading(),)
            if destination not in self._listeners:
                gone.add_done_callback(lambda _: self._listeners.pop(destination, None))
        if destination not in self._listeners:
            # New listeners start with the room's history. Consuming it affects only their copy.
            self._listeners[destination] = (_Reading(), replace(self._shared))
        return self._listeners[destination]

    def _audience(self, destination: ReplyTo | None) -> tuple[_Reading, ...]:
        if destination is None:
            return (self._shared, *(room for _, room in self._listeners.values()))
        return (self._histories(destination)[0],)

    def _writing(self, destination: ReplyTo | None) -> tuple[_Reading, ...]:
        readings = self._audience(destination)
        self._position += 1
        for reading in readings:
            reading.last_line = self._position
        return readings

    def watching(self, speaker: FrameProcessor, output: FrameProcessor) -> BaseObserver:
        """The observer reading the speaker off what `speaker`, the TTS service, and `output`, the output transport, push."""
        return _Watch(self, speaker, output)

    def handed(self, frame: Frame) -> None:
        match frame:
            case TTSTextFrame():
                # A sentence's audio made, which is a kind of AggregatedTextFrame too: it has played only once the
                # output transport pushes it.
                pass
            case LineText(line=line) if frame.will_be_spoken:
                for reading in self._writing(frame.reply_to):
                    reading.playback = playback.handed(reading.playback, line)
            case SkippedLine(line=line):
                for reading in self._audience(frame.reply_to):
                    reading.playback = playback.skipped(reading.playback, line)
            case AggregatedTextFrame(text=text) if frame.will_be_spoken:
                for reading in self._writing(frame.reply_to if isinstance(frame, RoutedText) else None):
                    reading.playback = playback.streamed(reading.playback, text)
            case _:
                pass

    def _finished(self) -> None:
        for reading in self._audience(self._on_output):
            # A bookmark names a continuous prefix. Resume from the first undelivered sentence.
            reading.missed |= self._receipt is not None and not self._receipt.played_now()
            if not reading.missed:
                reading.playback = playback.finished(reading.playback)
        self._on_output, self._receipt = None, None

    def played(self, frame: Frame) -> None:
        match frame:
            case TTSTextFrame() if frame.will_be_spoken:
                self._finished()
            case AggregatedTextFrame() if frame.will_be_spoken:
                self._on_output = frame.reply_to if isinstance(frame, RoutedText) else None
                self._receipt = frame.receipt if isinstance(frame, RoutedText) else None
            case Marker():
                # [LAW:no-ambient-temporal-coupling] read off the output's push, in order with its barge-ins: a marker
                # waiting in Markers' queue is one a barge-in empties out, though its line played to the end.
                if (hearing := self._hearing.get(frame.id)) is not None:
                    hearing.settle("undelivered")
            case InterruptionFrame():
                # [LAW:no-ambient-temporal-coupling] The device may have finished just before the cut,
                # while the output's trailing TTSTextFrame is still in the queue.
                if self._receipt is not None and self._receipt.played_now():
                    self._finished()
                for hearing in self._hearing.values():
                    if hearing.cut is frame:
                        hearing.settle("interrupted")
                waiting, self._barge_ins_waiting = self._barge_ins_waiting, set()
                if waiting:
                    # The output knows what was cut, even after the originating brain turn has finished.
                    originals = {None: self._shared, **{who: own for who, (own, _) in self._listeners.items()}}
                    cuts: InterruptedReadings = {
                        owner: Bookmark((*reading.playback.reading, *reading.playback.coming), reading.playback.played)
                        for owner, reading in originals.items()
                    }
                    for barge_in in waiting:
                        if not barge_in.done():
                            barge_in.set_result(cuts)
                # The pipeline drops every unfinished sentence on interruption. Each bookmark stays with its reader.
                readings = (self._shared, *(reading for pair in self._listeners.values() for reading in pair))
                latest = max(readings, key=lambda reading: reading.last_line)
                was = latest.playback
                self._position += 1
                for reading in readings:
                    reading.playback = playback.barge_in(reading.playback, self._position)
                    reading.missed = False
                self._on_output, self._receipt = None, None
                self._record(
                    BargeIn(
                        None if was.over else (*was.reading, *was.coming)[was.played].text,
                        len(latest.playback.bookmarks),
                    )
                )
            case _:
                pass

    def sentence(self, text: str) -> None:
        # [LAW:no-ambient-temporal-coupling] A generation pause can outlast the audio of the preceding sentence.
        for reading in self._writing(self._reply_to):
            reading.playback = playback.queued(reading.playback, Own(text), continuing=self._continuing)
        self._continuing = True

    def queued(self, frames: Sequence[Frame]) -> None:
        """Hold complete sentences upstream of synthesis, including the answer behind a slow sentence."""
        for frame in frames:
            match frame:
                case ReplyStarted(reply_to=destination):
                    self._reply_to, self._continuing = destination, False
                case InterruptionFrame():
                    self._reply_to, self._continuing = None, False
                    # [LAW:no-ambient-temporal-coupling] A line entering behind this cut must not be settled by it.
                    for hearing in self._hearing.values():
                        if hearing.cut is None:
                            hearing.cut = frame
                case LLMFullResponseEndFrame():
                    self._reply_to, self._continuing = None, False
                case LineFrame(line=line, reply_to=destination):
                    for reading in self._writing(destination):
                        reading.playback = playback.queued(reading.playback, line)
                case AggregatedTextFrame(text=text) if not frame.will_be_spoken and not frame.skip_tts:
                    self.sentence(text)
                case _:
                    pass

    def next_barge_in(self) -> asyncio.Future[InterruptedReadings]:
        """The reading on the speaker when the next barge-in reaches it, and how many of its sentences had played to their
        end: all of them when it was cut off in none. Asked for before that barge-in is passed down, so it is the one."""
        barge_in = asyncio.get_running_loop().create_future()
        self._barge_ins_waiting.add(barge_in)
        barge_in.add_done_callback(self._barge_ins_waiting.discard)
        return barge_in

    async def act(self, act: Act) -> tuple[Line, ...]:
        """Moves playback by `act`, and says what it says, which is always something: a reading said again, each line still
        whose it was, or why not. What it says is held whole from the start, so a barge-in on it loses none of it."""
        address = self._address()
        histories = self._histories(address.destination)

        # Apply the existing resume/skip distinction once to everything this listener could hear.
        following, played = act(_as_heard(histories))
        remaining = {id(mark) for mark in following.bookmarks}
        for history in histories:
            before = history.playback
            history.playback = replace(
                before,
                interrupted=tuple(mark for mark in before.interrupted if id(mark) in remaining),
                stopped=before.stopped if id(before.stopped) in remaining else None,
            )
        if isinstance(played, Replay):
            self._replaying(address.destination)
        lines = said(played)
        # One line a frame, so each is a position.
        await self.lines.push_frames(
            tuple(
                line_frame(line, reply_to=address.destination, turn_id=address.turn_id, clip=address.clip)
                for line in lines
            )
        )
        return lines

    async def heard(self, line: Labelled) -> bool:
        """Whether the addressed output finished playing this line."""
        return await self.deliver(line) == "played"

    async def deliver(self, line: Labelled) -> LineDelivery:
        """Says one line and reports what its addressed output could deliver."""
        address = self._address()
        frame = line_frame(
            line, append_to_context=False, reply_to=address.destination, turn_id=address.turn_id, clip=address.clip
        )
        receipt = frame.receipt or PlaybackReceipt()
        frame.receipt = receipt
        hearing = _Hearing(receipt, asyncio.get_running_loop().create_future())
        marker = Marker(lambda: None)
        self._hearing[marker.id] = hearing
        try:
            if address.on_speech is not None:
                address.on_speech()
            await self.lines.push_frames((frame, marker))
            return await hearing.result
        finally:
            del self._hearing[marker.id]


def said(played: Played) -> tuple[Line, ...]:
    """What an act has hands say: the lines again, or in one line why there are none."""
    match played:
        case Replay(lines=lines):
            return lines
        case NothingBargedIn():
            return (hands_says("Nothing was cut off to go back to."),)
        case NothingSaid():
            return (hands_says("I haven't said anything yet."),)
        case LastOne():
            return (hands_says("That was the last of it."),)


@dataclass
class Marker(DataFrame):
    """A point in what is said: `played` is called once the speaker has played everything handed it ahead of the marker, and
    never if a barge-in cut any of that off. The TTS service keeps a data frame behind the audio of what was handed it
    first, and the output transport passes it on only once that audio is written, or drops it with that audio on a barge-in
    (Pipecat 1.10.0)."""

    played: Callable[[], None]


class Markers(FrameProcessor):
    """Stood right behind the output transport: calls each marker's `played` as it arrives, and passes the rest on."""

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        match frame:
            case Marker(played=played):
                played()
            case _:
                await self.push_frame(frame, direction)


class Lines(LLMTextProcessor):
    """Where every line of hands' enters the pipeline, ahead of the TTS service: what passes it downstream, pushed through
    it or by hands, is queued with the player before any of it is pushed on."""

    def __init__(self, player: Player) -> None:
        self._pieces = FenceAggregator()
        super().__init__(text_aggregator=self._pieces)
        self._player = player

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # [LAW:single-enforcer] Capture the pending sentence before the processor resets its aggregator.
        # It belongs in the bookmark only. Sending it to TTS now would talk over the interruption.
        if (
            isinstance(frame, InterruptionFrame)
            and direction is FrameDirection.DOWNSTREAM
            and (tail := self._pieces.at_interruption)
        ):
            self._player.sentence(tail)
        await super().process_frame(frame, direction)

    @override
    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        # Both ways in meet here: a frame passing through, and one hands pushes.
        await self.push_frames((frame,), direction)

    async def push_frames(self, frames: Sequence[Frame], direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Pushes `frames` on, in order, each queued before the first is pushed: a barge-in while they are pushed finds
        every one of them coming."""
        # [LAW:single-enforcer] the one place a line is queued.
        self._player.queued(frames if direction is FrameDirection.DOWNSTREAM else ())
        for frame in frames:
            await super().push_frame(frame, direction)


class _Watch(BaseObserver):
    """Shows the player what the speaker is handed and what it has played; every other push is one of those frames
    passing another processor, and tells it nothing."""

    def __init__(self, player: Player, speaker: FrameProcessor, output: FrameProcessor) -> None:
        super().__init__()  # (untyped in Pipecat)
        self._player = player
        self._speaker = speaker
        self._output = output

    @override
    async def on_push_frame(self, data: FramePushed) -> None:
        if data.source is self._speaker:
            self._player.handed(data.frame)
        elif data.source is self._output:
            self._player.played(data.frame)
