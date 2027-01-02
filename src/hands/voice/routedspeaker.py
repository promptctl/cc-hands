"""Route a synthesis to the speaker that owns its turn and record what that speaker accepted."""

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from functools import partial
from typing import Literal, Protocol, overload, override

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams

from hands.clock import Clock
from hands.core.place import ClientCall, PlaybackReceipt, ReadbackReceipt, ReplyTo
from hands.fanout import Fanout
from hands.sessions.audit import Played, Record
from hands.voice.clips import Synthesis
from hands.voice.cues import Cue, sound
from hands.voice.echo import seconds
from hands.voice.floorcontrol import FloorControl
from hands.voice.handsvoice import DeskQuiet, HandsStartedSpeaking, HandsStoppedSpeaking, HandsVoice, Spoken, asks
from hands.voice.phone import Phone, ReadbackPlayer
from hands.voice.synthesis import Chunker, Chunking, Ended, Made, SpeakOnClient, SpeakingIn, Syntheses
from hands.voice.turnstop import TurnOpened


@dataclass
class _DeskTail:
    """One chunk's last audible sample. Only a complete sentence has a receipt waiting on it."""

    played: asyncio.Future[bool]
    through: float
    receipt: PlaybackReceipt | None = None
    due: float | None = None

    def played_by(self, at: float) -> bool:
        if self.played.done():
            return self.played.result()
        return self.due is not None and self.due <= at

    def acknowledge(self, receipt: PlaybackReceipt) -> asyncio.Future[bool]:
        if self.played.done():
            if self.played.result():
                receipt.confirm()
        else:
            self.receipt = receipt
        return self.played

    def settle(self, heard: bool) -> None:
        # [LAW:no-ambient-temporal-coupling] Count the sample in the device callback itself.
        # The interruption can beat the task waiting on this future back onto the loop.
        self.played.set_result(heard)
        if heard and self.receipt is not None:
            self.receipt.confirm()


class _AudioWrites(Protocol):
    def write_routed_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> Awaitable[bool]: ...
    def write_desk_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> Awaitable[bool]: ...


class RoutedSpeaker(BaseOutputTransport):
    """Private replies use the addressed call. A transport with desk audio supplies the local writes."""

    def __init__(
        self, params: TransportParams, floor_control: FloorControl, phone: Phone, record: Record, clock: Clock
    ) -> None:
        super().__init__(params)
        self._floor_control = floor_control
        self._phone = phone
        self._record = record
        self._clock = clock
        self.sounded_at: float | None = None
        # Who is speaking, as the frames passing out of the pipeline say: hands as its sender starts and stops, the user
        # as a turn opens and closes. `idle` is set while it is nobody, and a cue for silence waits on it.
        self._speaking: set[Literal["hands", "user"]] = set()
        self.idle = asyncio.Event()
        self.idle.set()
        # Hands' speech starting and stopping, told to each listener.
        self._spoken: Fanout[HandsVoice] = Fanout()
        # [LAW:one-source-of-truth] whose each byte of hands' speech is travels with it (`hands.voice.synthesis`): cut
        # into the sender's chunks at ingress, and at egress, the synthesis of the last `SpeakingIn` the sender wrote.
        self._chunker = Chunker()
        self._writing: Synthesis | None = None
        self._receipt: PlaybackReceipt | None = None
        self._written_seconds = 0.0
        self._delegated_call: ClientCall | None = None
        self._readback_call: ClientCall | None = None
        self._readback: bytearray | None = None
        self._readback_failed = False
        self._readback_played = 0.0
        self._delivered_to: Spoken = "undelivered"
        self._tail: _DeskTail | None = None
        self._last_sound: _DeskTail | None = None
        self._quiet_at: float | None = None
        # [LAW:one-source-of-truth] the sentences said at the desk since hands last stopped speaking, in the order they were
        # written to it, each once though it is many chunks (a dict as an ordered set): what hands' words asked is read off
        # all of them, at each quiet and at the stop, each of which comes once the last of them has played.
        self._said: dict[Synthesis, None] = {}
        self.syntheses = Syntheses(record)

    @override
    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self._start_output()
        await super().set_transport_ready(frame)

    def _start_output(self) -> None:
        """A local stream begins before Pipecat starts its sender."""

    @property
    def hands_speaking(self) -> bool:
        """Whether hands is speaking, between its sender's start and stop."""
        return "hands" in self._speaking

    def spoken(self) -> AbstractAsyncContextManager[AsyncIterator[HandsVoice]]:
        """Each time hands starts speaking, and stops, with where it spoke, as its sender says, from now on."""
        return self._spoken.subscribed()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        # [LAW:single-enforcer] the ingress: hands' TTS audio reaches the sender as whole chunks of one synthesis each,
        # and each synthesis the speaker opens is ended here, once (`hands.voice.synthesis.Chunker`).
        chunking = Chunking(self.audio_chunk_size, self.sample_rate)
        match frame:
            case SpeakingIn(synthesis=synthesis):
                self.syntheses.opened(synthesis)
                passed = self._chunker.speaking_in(frame, chunking)
            case TTSAudioRawFrame():
                passed = self._chunker.heard(frame, chunking)
            case Made():
                passed = self._chunker.made(frame, chunking)
            case InterruptionFrame():
                # Pipecat's sender drops what it holds first; the end comes behind what of the synthesis still plays.
                await super().process_frame(frame, direction)
                passed = self._chunker.interrupted()
            case _:
                passed = [frame]
        for each in passed:
            await super().process_frame(each, direction)

    @override
    async def write_transport_frame(self, frame: Frame) -> None:
        # [LAW:no-ambient-temporal-coupling] the egress: the sender's audio task hands this each frame queued among the
        # audio, in order, after what is ahead of it has been written.
        match frame:
            case SpeakOnClient(call=call, play=play, receipt=receipt):
                self._delegated_call = call
                try:
                    if await play() == "played" and receipt is not None:
                        receipt.confirm()
                finally:
                    self._delegated_call = None
            case SpeakingIn(synthesis=synthesis, receipt=receipt):
                self._writing, self._receipt = synthesis, receipt
                self._written_seconds = 0.0
                self._last_sound = None
                # [LAW:one-source-of-truth] Only the phone can report playback. Use the same
                # acknowledged samples for a resumable answer and an actionable readback.
                self._readback_call = None
                if receipt is not None:
                    gate = self._floor_control.gate
                    if isinstance(synthesis.reply_to, ClientCall):
                        self._readback_call = synthesis.reply_to
                    elif synthesis.reply_to != "desk" and gate.place == "phone":
                        self._readback_call = gate.phone_call
                        if gate.phone_call is None:
                            self._receipt = None
                call = self._readback_call
                self._readback = bytearray() if call is not None and self._phone.drains_readback(call) else None
                self._readback_failed = False
                self._readback_played = 0.0
                if self._receipt is not None and call is None:
                    self._receipt.desk_played = partial(self._desk_sentence_played, synthesis, self._receipt)
            case Ended() as end:
                pcm, self._readback = self._readback, None
                complete = (
                    self._receipt is not None
                    and self._writing is end.synthesis
                    and isinstance(end.how, Made)
                    and end.how.made > 0
                    and end.how.failure is None
                    # Ended survives an interruption that can drop queued audio.
                    # The final chunk may contain silence added by the chunker.
                    and round(self._written_seconds * 1_000_000) >= round(end.how.made * 1_000_000)
                )
                call = self._readback_call
                if call is not None:
                    # Older calls can receive sound but cannot report playback.
                    complete = complete and pcm is not None
                if pcm is not None and call is not None:
                    complete = complete and not self._readback_failed
                    player: ReadbackPlayer = self._phone
                    if complete and pcm:
                        complete = await player.play_readback(call, bytes(pcm), self.sample_rate)
                        if complete:
                            self._readback_played += len(pcm) / (2 * self.sample_rate)
                    if self._readback_played:
                        self.syntheses.phoned(end.synthesis, self._readback_played)
                        self._delivered_to = "phone"
                        self.sounded_at = self._clock.now()
                    # Cancellation can take a segment out of the buffer without
                    # the device ever acknowledging it.
                    complete = complete and not self._readback_failed and round(self._readback_played * self.sample_rate) == round(
                        self._written_seconds * self.sample_rate
                    )
                    if not complete:
                        made = end.how.made if isinstance(end.how, Made) else self._readback_played
                        self.syntheses.undelivered(end.synthesis, max(0.0, made - self._readback_played))
                        self._delivered_to = "undelivered"
                self._readback_call = None
                receipt, self._receipt = self._receipt, None
                sound, self._last_sound = self._last_sound, None
                self._writing = None
                self._end(end)
                # [LAW:one-source-of-truth] Ended follows the last write. The
                # device clock tells us when its words have actually played.
                if receipt is not None:
                    receipt.desk_played = None
                    if complete:
                        if sound is not None:
                            if not receipt.played:
                                receipt.desk_played = lambda: sound.played_by(self._clock.now())
                            try:
                                await asyncio.shield(sound.acknowledge(receipt))
                            finally:
                                sound.receipt = None
                                receipt.desk_played = None
                        elif call is not None:
                            receipt.confirm()
            case _:
                pass
        await super().write_transport_frame(frame)

    @override
    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        # [LAW:one-source-of-truth] the sender pushes both edges of hands' speech through here, an interruption stops it,
        # and the user's turn edges pass through on their way out.
        was = self.hands_speaking
        match frame:
            case InterruptionFrame():
                # Ended survives a cut to account for the audio already sent. Never let it
                # start a buffered segment or wait on a phone still playing the previous one.
                if self._readback_call is not None:
                    self._readback_failed = True
                    self._phone.stop_playback(self._readback_call)
                if self._delegated_call is not None:
                    # An uninterruptible Ended can keep the sender task alive through the cut.
                    self._phone.stop_playback(self._delegated_call)
                # [LAW:no-ambient-temporal-coupling] Cut and the DAC callback use the same
                # lock. Once cut returns, the tail says whether the device took its final sample.
                cut = self._cut_desk(self._writing)
                self._settle_due_desk_tail()
                tail = self._tail
                if cut and tail is not None and tail.due is None and not tail.played.done():
                    self.desk_detached()
            case BotStartedSpeakingFrame():
                self._speaking.add("hands")
            case BotStoppedSpeakingFrame():
                self._speaking.discard("hands")
            case TurnOpened():
                # The user is speaking from their turn's first clip, before it cuts anything off.
                self._speaking.add("user")
            case UserStoppedSpeakingFrame():
                self._speaking.discard("user")
            case _:
                pass
        if self._speaking:
            self.idle.clear()
        else:
            self.idle.set()
        # [LAW:one-source-of-truth] each edge of hands' speech is told as it moves who is speaking, once, though Pipecat
        # pushes each edge both ways. Follow-up listening belongs where the speech was delivered.
        match was, self.hands_speaking:
            case False, True:
                self._tail = self._quiet_at = None
                self._spoken.publish(HandsStartedSpeaking())
            case True, False:
                if self._delivered_to != "desk":
                    self._stopped(self._clock.now())
                elif self._quiet_at is not None:
                    self._stopped(self._quiet_at)
            case _:
                pass
        await super().push_frame(frame, direction)

    def _desk_sentence_played(self, synthesis: Synthesis, receipt: PlaybackReceipt) -> bool:
        # [LAW:no-ambient-temporal-coupling] A late sender or loop notification cannot hide a completed DAC tail.
        return (
            self._writing is synthesis and self._receipt is receipt
            and (duration := synthesis.audio_made.seconds) is not None
            and (tail := self._last_sound) is not None
            and round(tail.through * 1_000_000) >= round(duration * 1_000_000)
            and tail.played_by(self._clock.now())
        )

    def _cut_desk(self, _writing: Synthesis | None, /) -> bool:
        """Whether an unplayed speech tail was discarded. The hub has no local output."""
        return False

    def desk_chunk(self, synthesis: Synthesis) -> _DeskTail:
        """A chunk of `synthesis` heard at the desk. A later chunk supersedes a queued stop, including a pause between
        sentences."""
        if self._quiet_at is not None:
            self._spoken.publish(HandsStartedSpeaking())
        self._delivered_to = "desk"
        self._said[synthesis] = None
        self._tail = self._last_sound = _DeskTail(asyncio.get_running_loop().create_future(), self._written_seconds)
        self._quiet_at = None
        return self._tail

    def played_through(self, tail: _DeskTail, at: float) -> None:
        """On the loop, when the callback has supplied the DAC position of this chunk's last sample."""
        if tail.played.done() or tail is not self._tail:
            return
        if at > self._clock.now():
            _ = self._clock.call_at(at, lambda: self.played_through(tail, at))
            return
        tail.settle(True)
        if self.hands_speaking:
            self._quiet_at = at
            if not self.desk_deaf():
                self._spoken.publish(DeskQuiet(self._asked()))
        else:
            self._stopped(at)

    def _settle_due_desk_tail(self) -> None:
        if (tail := self._tail) is not None and (due := tail.due) is not None and due <= self._clock.now():
            self.played_through(tail, due)
        if self._receipt is not None:
            # Latch elapsed playback before detach can make the final write report that its stream is gone.
            _ = self._receipt.played_now()

    def desk_detached(self) -> None:
        """An unplayed tail on the old device cannot open the next microphone. A stop that was waiting on it comes now, as
        speech that never reached the desk."""
        self._settle_due_desk_tail()
        unplayed = self._tail if self._tail is not None and not self._tail.played.done() else None
        if unplayed is not None:
            unplayed.settle(False)
            # A new sentence may already be going to a phone while the desk drains an older one.
            if self._last_sound is unplayed:
                self._receipt = None
        self._tail = self._quiet_at = None
        if self._delivered_to == "desk":
            self._delivered_to = "undelivered"
        # [LAW:no-silent-failure] once the sender has stopped, only the tail's last sample stops hands at the desk, and it
        # will never play: left waiting, hands would never stop, and its next words would be judged with these.
        if unplayed is not None and not self.hands_speaking:
            self._stopped(self._clock.now())

    def _stopped(self, at: float) -> None:
        destination = self._delivered_to
        if destination == "desk" and self.desk_deaf():
            destination = "deaf desk"
        asked = self._asked()
        self._delivered_to = "undelivered"
        self._tail = self._quiet_at = None
        self._said = {}
        self._spoken.publish(HandsStoppedSpeaking(at, destination, asked))

    def _asked(self) -> tuple[str, ...]:
        """What hands' words said at the desk since it last stopped speaking have asked the user."""
        return asks(synthesis.line for synthesis in self._said)

    @override
    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        writes: _AudioWrites = self
        synthesis = self._of(frame)
        if synthesis is not None:
            self._written_seconds += seconds(len(frame.audio), frame.sample_rate, frame.num_channels)
        call = self._readback_call
        if synthesis is not None and self._readback is not None and call is not None:
            if self._readback_failed:
                return False
            # Long answers start playing during synthesis. The call acknowledges each segment.
            segment = 2 * frame.sample_rate
            player: ReadbackPlayer = self._phone
            self._readback.extend(frame.audio)
            while len(self._readback) >= segment:
                pcm = bytes(self._readback[:segment])
                del self._readback[:segment]
                if not await player.play_readback(call, pcm, frame.sample_rate):
                    self._readback_failed = True
                    return False
                self._readback_played += len(pcm) / (2 * frame.sample_rate)
            return True
        if synthesis is None or self._receipt is None:
            return await writes.write_routed_audio(frame, synthesis)
        # A receipt is restored only after the addressed output accepted this chunk. Losing even one is audible.
        receipt = self._receipt
        sent = False
        try:
            if isinstance(receipt, ReadbackReceipt) and synthesis.reply_to == "conversation" and call is None:
                sent = await writes.write_desk_audio(frame, synthesis)
            else:
                sent = await writes.write_routed_audio(frame, synthesis)
            return sent
        finally:
            if not sent and self._writing is synthesis and self._receipt is receipt:
                receipt.desk_played = None
                self._receipt = None

    async def write_routed_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        # [LAW:no-ambient-temporal-coupling] a queued reply still belongs to the desk or call that opened the turn.
        # Unsolicited room audio and the shared conversation page follow the floor.
        writes: _AudioWrites = self
        match synthesis:
            case Synthesis(reply_to=ClientCall() as destination):
                length = seconds(len(frame.audio), frame.sample_rate, frame.num_channels)
                if await self._phone.play_for(destination, frame.audio):
                    self._delivered_to = "phone"
                    self.syntheses.phoned(synthesis, length)
                    if any(frame.audio):
                        self.sounded_at = self._clock.now()
                    return True
                self._delivered_to = "undelivered"
                self.syntheses.undelivered(synthesis, length)
                return False
            case Synthesis(reply_to="desk"):
                return await writes.write_desk_audio(frame, synthesis)
            case _:
                pass
        match self._floor_control.gate.place:
            case "phone":
                delivery = self._phone.play(frame.audio)
                if (not delivery.done() or delivery.result()) and any(frame.audio):
                    self.sounded_at = self._clock.now()
                sent = await delivery
                if synthesis is not None:
                    duration = seconds(len(frame.audio), frame.sample_rate, frame.num_channels)
                    if sent:
                        self._delivered_to = "phone"
                        self.syntheses.phoned(synthesis, duration)
                    else:
                        self._delivered_to = "undelivered"
                        self.syntheses.undelivered(synthesis, duration)
                return sent
            case "desk":
                return await writes.write_desk_audio(frame, synthesis)

    def _of(self, frame: OutputAudioRawFrame) -> Synthesis | None:
        """Whose `frame` is: the synthesis being written for a chunk of TTS audio, none for the silence and padding the
        transport writes of its own."""
        match frame:
            case TTSAudioRawFrame():
                return self._writing
            case _:
                return None

    def desk_deaf(self) -> bool:
        return True

    async def write_desk_audio(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        return self._undelivered(frame, synthesis)

    def _undelivered(self, frame: OutputAudioRawFrame, synthesis: Synthesis | None) -> bool:
        self._delivered_to = "undelivered"
        if synthesis is not None:
            self.syntheses.undelivered(synthesis, seconds(len(frame.audio), frame.sample_rate, frame.num_channels))
        return False

    def _end(self, end: Ended) -> None:
        self.syntheses.finished(end)

    @override
    async def cleanup(self) -> None:
        try:
            await super().cleanup()
        finally:
            self.syntheses.close()

    @overload
    def cue(self, cue: Cue, reply_to: None = None, *, owed_at: float | None = None) -> Played: ...

    @overload
    def cue(
        self, cue: Cue, reply_to: ReplyTo | None = None, *, owed_at: float | None = None
    ) -> Played | asyncio.Future[bool]: ...

    def cue(
        self, cue: Cue, reply_to: ReplyTo | None = None, *, owed_at: float | None = None
    ) -> Played | asyncio.Future[bool]:
        """Deliver the cue to its addressed client, or to the current floor for an ordinary cue."""
        if isinstance(reply_to, ClientCall):
            written = self._phone.play_for(reply_to, sound(cue, self.sample_rate, 1))
        elif reply_to is None and self._floor_control.gate.place == "phone":
            written = self._phone.play(sound(cue, self.sample_rate, 1))
        else:
            return self._desk_cue(cue, owed_at)
        if written.done() and not written.result():
            return "undelivered"
        self.sounded_at = self._clock.now()
        return written if isinstance(reply_to, ClientCall) else "phone"

    def _desk_cue(self, _cue: Cue, _owed_at: float | None, /) -> Played:
        return "unattached"
