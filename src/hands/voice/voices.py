"""The voice hands speaks in: one of Pocket TTS's own, or any voice in Kyutai's voice library, chosen by the user by ear, and
kept in the home so it outlives the daemon and needs no restart.

[LAW:one-source-of-truth] two facts, each with one owner: the file is the voice kept for the next start, which the daemon
builds its TTS service in, and `Voices` holds the voice hands speaks in now, the one it last handed the service. A choice
changes both, the file first: a voice kept and never handed to the service is the next start's, and the choice is said
to have failed. A file edited by hand changes only the first, until the next start takes it up.
"""

import asyncio
from asyncio import to_thread, wait
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, Protocol, cast, override

from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError, RepositoryNotFoundError
from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.pocket_tts.tts import PocketTTSService, PocketTTSSettings, language_to_pocket_tts_language
from pipecat.transcriptions.language import Language
from pipecat.utils.types import require_given
from pocket_tts.models.tts_model import CONFIGS_DIR, DEFAULT_LANGUAGE
from pocket_tts.utils.config import load_config
from pocket_tts.utils.utils import download_if_necessary, get_predefined_voice

from hands.clock import Clock
from hands.core.place import ClientCall, ClientSpeech, PlaybackReceipt, ReplyTo
from hands.core.playback import InterruptedReadings, Labelled, Own, hands_says
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.wide import begun
from hands.voice.clips import Clip, Synthesis
from hands.voice.conversation import ReplyStarted
from hands.voice.echo import seconds
from hands.voice.library import Found, Library, address
from hands.voice.player import LineFrame, LineText, SkippedLine, line_frame
from hands.voice.spoken import SpokenForm
from hands.voice.synthesis import Made, SpeakOnClient, SpeakingIn
from hands.voice.voicechoice import DEFAULT, VOICES, Chosen, LibraryVoice, SampleLine, Saved, keep, spoken, voice_files

# The language the TTS service speaks, which picks the set of embeddings a voice's name resolves to.
LANGUAGE = Language.EN

# Whatever a voice needs before it can be spoken in, made ready, or the reason it cannot be.
Fetch = Callable[[Chosen], None]

# Where a frame enters the pipeline ahead of the TTS service.
Push = Callable[[Frame], Awaitable[None]]


def source(voice: Chosen) -> str:
    """What pipecat is handed: a built-in name it resolves itself, or a library voice's audio prompt as an hf:// path."""
    match voice:
        case LibraryVoice(path=path):
            return address(path)
        case _:
            return voice


def cloning_available() -> None:
    """Raises Rejected unless the cloning weights hands' TTS model loads can be had: the default language's, as pocket_tts's
    config names them, fetched the way pocket_tts fetches them (cached, so this is offline-safe)."""
    weights = load_config(CONFIGS_DIR / f"{DEFAULT_LANGUAGE}.yaml").weights_path
    if weights is None:
        raise Rejected(
            f"pocket_tts's config for {DEFAULT_LANGUAGE} names no cloning model, so hands cannot speak in a voice from Kyutai's library"
        )
    try:
        download_if_necessary(weights)
    except OSError as error:
        raise Rejected(
            f"hands cannot fetch the cloning model {weights}, so it cannot speak in a voice from Kyutai's library: {error}"
        ) from error


def fetched(voice: Chosen) -> None:
    """The voice's embedding in the local cache, downloaded the first time, as the TTS service resolves the name; a library
    voice's audio prompt is fetched after the cloning model is checked, and a path the library lacks is refused by name."""
    match voice:
        case LibraryVoice(path=path):
            cloning_available()
            try:
                download_if_necessary(address(path))
            except LocalEntryNotFoundError:
                # Offline, not absent: the library may well have the voice, so it is an OSError the caller reports as unreachable.
                raise
            except RepositoryNotFoundError as error:
                # The hub answers a refused token with the same error as a missing repository, so both are named.
                raise Rejected(
                    f"hands cannot open Kyutai's voice library: it is not found, or the Hugging Face token was refused, for {path!r}"
                ) from error
            except EntryNotFoundError as error:
                raise Rejected(
                    f"Kyutai's voice library has no voice called {path!r}; hands also speaks in {', '.join(VOICES)}"
                ) from error
        case _:
            download_if_necessary(get_predefined_voice(language=language_to_pocket_tts_language(LANGUAGE), name=voice))


def prepare(voice: Chosen) -> Awaitable[None]:
    """Development's Hub resolver may load an audio prompt or cloning weights."""
    return to_thread(fetched, voice)


async def speak_in(push: Push, voice: Chosen) -> None:
    """From the next thing said on, the speaker is in `voice`: a frame in order with the speech around it."""
    await push(TTSUpdateSettingsFrame(delta=PocketTTSSettings(voice=source(voice))))


async def say(push: Push, voice: Chosen, text: str) -> None:
    """Set the render pipeline's voice before submitting the line to be recorded."""
    await speak_in(push, voice)
    await push(line_frame(hands_says(text), append_to_context=False))


def sample(voice: Chosen) -> str:
    """What a voice says when the user hears it and has given it no line: its name, and a line of hands' own that reports
    nothing, so said again after a barge-in it cannot pass for a session's news."""
    return f"This is {spoken(voice)}. Here's how I'll sound when we work together."


def said(voice: Chosen, written: str) -> str:
    """What `voice` says when it is heard, given the line written for it: that line, or hands' own where it is blank."""
    # [LAW:single-enforcer] the one rule for a blank line, whether it is the file's, the page's unsaved text, or none.
    return written.strip() or sample(voice)


class SampleLines(Protocol):
    """The lines voices say when they are heard, by voice (hands.daemon.config.SampleLines), which refuses a file whose
    keys name no voice, or one voice twice."""

    def read(self) -> Mapping[Chosen, str]: ...

    def keep(self, voice: Chosen, line: str) -> SampleLine: ...


class VoiceLines(Protocol):
    def push_frame(self, frame: Frame) -> Awaitable[None]: ...


class Audition(Protocol):
    def next_barge_in(self) -> asyncio.Future[InterruptedReadings]: ...

    @property
    def lines(self) -> VoiceLines: ...

    def heard(self, line: Labelled) -> Awaitable[bool]: ...


class InterruptedPreview(Rejected):
    """A new turn took the floor. A delayed download must not speak over it."""


class Voices:
    """The voices hands can speak in, heard and chosen through the player, and
    found in `library`. `speaking` is the voice the TTS service was built in, and from then on the voice is what this owner
    last handed it. What each voice says when it is heard is its line in `samples`, read again each time.

    A change of voice is a frame in order with the speech around it, so what was handed to the speaker before it is
    said in the old voice and what comes after in the new. Pipecat keeps a settings frame through a barge-in, which
    drops only the speech, so a hearing cut short still ends back in the chosen voice.
    """

    def __init__(
        self, home: Home, player: Audition, fetch: Callable[[Chosen], Awaitable[None]],
        library: Library | None, speaking: Chosen, samples: SampleLines
    ) -> None:
        self._home = home
        self._player = player
        self._fetch = fetch
        self._library = library
        self._samples = samples
        # [LAW:no-ambient-temporal-coupling] the one owner of a change of voice: Pipecat runs a reply's calls side by
        # side. Hold the choice through its confirmation so a second caller cannot replace it mid-sentence.
        self._changing = asyncio.Lock()
        # [LAW:one-source-of-truth] the voice hands speaks in is the one the speaker was last handed, never the file:
        # a file edited by hand is taken up at the next start, and until then hands speaks as it did.
        self._speaking = speaking

    @asynccontextmanager
    async def _selection(self) -> AsyncGenerator[None]:
        async with self._changing:
            with voice_files(self._home):
                yield

    def speaking_in(self) -> Chosen:
        return self._speaking

    @property
    def has_library(self) -> bool:
        return self._library is not None

    async def search(self, query: str, limit: int) -> Found:
        """The library voices whose paths contain `query`, and when the listing searched was made."""
        if self._library is None:
            raise OSError("Choose a built-in voice. Ask to hear the available voices.")
        return await self._library.search(query, limit)

    async def said_by(self, voices: tuple[Chosen, ...], *, named: bool = False) -> tuple[str, ...]:
        """The editor shows the stored line. Spoken auditions also identify custom lines by voice."""
        written = await asyncio.to_thread(self._samples.read)
        return tuple(
            f"This is {spoken(voice)}. {line}" if named and line else said(voice, line)
            for voice in voices
            for line in (written.get(voice, "").strip(),)
        )

    async def hear(self, voices: tuple[Chosen, ...], *, named: bool = False) -> Chosen:
        """Each voice says its line, in order, and then hands goes back to the voice it speaks in, which it returns.
        A voice that cannot be fetched is refused before any is heard."""
        return await self._hear(voices, named=named)

    async def preview(self, voice: Chosen, line: str) -> Chosen:
        """`voice` says `line`, a line not yet kept, as it would say it once kept; returns the voice hands speaks in."""
        return await self._hear((voice,), (said(voice, line),))

    async def keep_line(self, voice: Chosen, line: str) -> Saved:
        """From its next hearing on, `voice` says `line`, or hands' own where it is blank; returns what it will say, and the
        key the file keeps its line under."""
        kept = await asyncio.to_thread(self._samples.keep, voice, line)
        return Saved(kept.key, said(voice, kept.line))

    async def _hear(
        self, voices: tuple[Chosen, ...], preview: tuple[str, ...] | None = None, *, named: bool = False
    ) -> Chosen:
        cut = self._player.next_barge_in()

        def still_listening() -> None:
            if cut.done():
                raise InterruptedPreview("Voice preview stopped.")

        try:
            lines = await self.said_by(voices, named=named) if preview is None else preview
            async with self._selection():
                still_listening()
                # [LAW:no-ambient-temporal-coupling] A stalled connection must not hold the
                # chooser after a cut. Stop all outstanding transfers when one fails or the user speaks.
                transfers = [asyncio.ensure_future(self._fetch(voice)) for voice in dict.fromkeys(voices)]
                ready = asyncio.gather(*transfers)
                try:
                    _ = await wait((cut, ready), return_when=asyncio.FIRST_COMPLETED)
                    still_listening()
                    _ = ready.result()
                finally:
                    for transfer in transfers:
                        _ = transfer.cancel()
                    _ = await asyncio.gather(ready, *transfers, return_exceptions=True)
                for voice, line in zip(voices, lines, strict=True):
                    still_listening()
                    played = await self._player.heard(hands_says(line, sample_voice=source(voice)))
                    still_listening()
                    if not played:
                        raise Rejected(f"I couldn't play {spoken(voice)}. Try again or ask for another voice.")
                return self._speaking
        finally:
            _ = cut.cancel()

    async def use(self, voice: Chosen, *, confirm: bool = False) -> None:
        """An explicit choice lasts even when the caller interrupts its spoken confirmation."""
        cut = self._player.next_barge_in()
        try:
            async with self._selection():
                await self._fetch(voice)
                try:
                    await to_thread(keep, self._home, voice)
                except OSError as error:
                    raise Rejected(f"I couldn't save {spoken(voice)}. Try again.") from error
                await speak_in(self._player.lines.push_frame, voice)
                self._speaking = voice
                if confirm and not cut.done():
                    name = spoken(voice)
                    line = hands_says(f"This is {name}. I'll use this voice from now on.", sample_voice=source(voice))
                    if not await self._player.heard(line) and not cut.done():
                        raise Rejected(f"I saved {name}, but the confirmation didn't play. Ask to hear it again.")
        finally:
            _ = cut.cancel()


class ClientVoice(Protocol):
    def speech_on_client(self, destination: ClientCall, text: str, turn_id: str | None) -> ClientSpeech | None: ...


class SaidInTTS(PocketTTSService):
    """Pocket TTS, saying ahead of each synthesis which voice it is made in, and behind it how long it took to make.

    [LAW:one-source-of-truth] the voice is read as the synthesis is made, where the state it is made from is derived: a
    synthesis is made whole within the one call that processes its text, and a voice change is processed in its own
    call, so no change falls between the two. Nothing reads the service's voice after the fact.

    It also hands each line of hands' on still whose it is, as the `LineText` Pipecat pushes ahead of its audio, and says
    which it skipped (`SkippedLine`).
    """

    # The line whose LineFrame is being made into speech, for the one call that makes it (`_push_tts_frames`): None while
    # the model's text is.
    _making: LineFrame | None = None
    # The sentence being made into speech, whose it is and the receipt its playing settles, for the one call that makes it
    # (`_push_tts_frames`), the call inside which Pipecat calls `run_tts`.
    _sentence: LineText | None = None
    _reply_to: ReplyTo | None = None
    _turn_id: str | None = None
    _clip: Clip | None = None

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        match frame:
            case ReplyStarted(reply_to=reply_to, turn_id=turn_id):
                self._reply_to, self._turn_id, self._clip = reply_to, turn_id, frame.clip
                await super().process_frame(frame, direction)
            case LLMFullResponseEndFrame() | InterruptionFrame():
                try:
                    await super().process_frame(frame, direction)
                finally:
                    self._reply_to, self._turn_id, self._clip = None, None, None
            case LineFrame(reply_to=reply_to, turn_id=turn_id):
                previous = self._reply_to, self._turn_id, self._clip
                self._reply_to, self._turn_id, self._clip = reply_to, turn_id, frame.clip
                self._making = frame
                # [LAW:no-ambient-temporal-coupling] Only this line uses the preview voice. An unrelated
                # announcement already in the queue cannot slip between a settings change and its restoration.
                selected = require_given(self._settings.voice, "Pocket TTS voice")
                try:
                    if frame.sample_voice is not None:
                        _ = await self._update_settings(PocketTTSSettings(voice=frame.sample_voice))
                    await super().process_frame(frame, direction)
                finally:
                    self._making = None
                    self._reply_to, self._turn_id, self._clip = previous
                    if frame.sample_voice is not None:
                        _ = await self._update_settings(PocketTTSSettings(voice=selected))
            case TTSSpeakFrame():
                # [LAW:no-silent-failure] [LAW:single-enforcer] every line of hands' is a LineFrame, queued as it passes the
                # player's `lines`: one that is not would be told the brain as its own words.
                raise TypeError(f"{frame} reached the speaker as no LineFrame, so the player never learned whose it is")
            case _:
                await super().process_frame(frame, direction)

    @override
    async def _push_tts_frames(self, src_frame: AggregatedTextFrame, *args: Any, **kwargs: Any) -> None:
        # [LAW:types-are-the-program] Pipecat makes a LineFrame's sentence new, of its text alone, and pushes on the very
        # frame it hands this, marked `will_be_spoken` once past its gates: so the line rides that frame, and whether the
        # speaker skipped it is Pipecat's own answer, never a guess at its gates.
        making = self._making
        receipt = making.receipt if making is not None else None
        if receipt is None:
            receipt = PlaybackReceipt()
        line = making.line if making is not None else Own(src_frame.text)
        sentence = LineText(
            src_frame.text,
            src_frame.aggregated_by,
            raw_text=src_frame.raw_text,
            line=line,
            reply_to=self._reply_to,
            receipt=receipt,
        )
        self._sentence = sentence
        try:
            await super()._push_tts_frames(sentence, *args, **kwargs)
        finally:
            self._sentence = None
        if not sentence.will_be_spoken:
            await super().push_frame(SkippedLine(line, self._reply_to))

    def __init__(
        self, clock: Clock, client: ClientVoice | None, *, settings: PocketTTSSettings, text_filters: list[SpokenForm]
    ) -> None:
        super().__init__(settings=settings, text_filters=text_filters)
        self._clock = clock
        self._client = client
        self._local_audio_expected: dict[str, bool] = {}

    @override
    async def flush_audio(self, context_id: str | None = None) -> None:
        # This generator has finished putting frames in order even when there was no local PCM.
        if context_id is not None:
            await self.remove_audio_context(context_id)  # pyrefly: ignore [partially-unknown-type]

    @override
    async def _record_context_audio_outcome(self, context_id: str, received_audio: bool) -> None:
        # [LAW:single-enforcer] A delegated sentence has a client.playback outcome.
        # Only a context that asked Pocket TTS to render here can count as local synthesis going silent.
        if self._local_audio_expected.pop(context_id, True):
            await super()._record_context_audio_outcome(context_id, received_audio)

    @override
    async def on_audio_context_interrupted(self, context_id: str) -> None:
        self._local_audio_expected.pop(context_id, None)

    @override
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        # [LAW:no-ambient-temporal-coupling] yielded, never pushed, so each keeps its place among the audio in Pipecat's
        # audio context; a barge-in may drop either, and the speaker ends what it opened (`hands.voice.synthesis`).
        sentence = self._sentence
        if sentence is None:
            # [LAW:no-silent-failure] a synthesis must say whose words it is; Pipecat calls this only from `_push_tts_frames`.
            raise RuntimeError(f"{text!r} reached run_tts outside _push_tts_frames, with no sentence saying whose it is")
        receipt = sentence.receipt
        voice = require_given(self._settings.voice, "Pocket TTS voice")
        preview = self._making is not None and self._making.sample_voice is not None
        # The client's text playback has a default-only renderer. Other voices travel as hub audio.
        destination = self._reply_to
        if isinstance(destination, ClientCall) and self._client is not None and voice == source(DEFAULT) and not preview:
            play = self._client.speech_on_client(destination, text, self._turn_id)
            if play is not None:
                self._local_audio_expected.setdefault(context_id, False)
                yield SpeakOnClient(destination, play, receipt)
                return
        self._local_audio_expected[context_id] = True
        synthesis = Synthesis(
            voice,
            text,
            begun(self._clock),
            destination,
            self._turn_id,
            self._clip,
            line=sentence.line,
        )
        yield SpeakingIn(synthesis, receipt)
        made, failure = 0.0, None
        # Pipecat's tracing decorator leaves the method untyped.
        said = cast(Callable[[str, str], AsyncGenerator[Frame | None, None]], super().run_tts)
        async for frame in said(text, context_id):
            match frame:
                case TTSAudioRawFrame(audio=audio, sample_rate=rate, num_channels=channels):
                    made += seconds(len(audio), rate, channels)
                case ErrorFrame(error=error):
                    # Pipecat's Pocket TTS catches what its model raises, says so here, and returns as if done.
                    failure = error
                case _:
                    pass
            yield frame
        if made > 0 and failure is None:
            synthesis.audio_made.seconds = made
        # [LAW:nothing-unseen] how long the TTS took to make it, beside how long it plays: its real-time factor.
        yield Made(synthesis, self._clock.now() - synthesis.begun.began, made, failure)


def hands_tts(clock: Clock, voice: Chosen, client: ClientVoice | None = None) -> SaidInTTS:
    """hands' TTS service in `voice`: built here for the pipeline and for `hands.voice.render`, so what is rendered to be recorded
    is made by the service hands speaks with.

    [LAW:single-enforcer] every utterance is filtered by the service built here, whichever of them sent it: Pipecat applies a
    TTS service's filters to the text of a TTSSpeakFrame and to each aggregated sentence of the model's own reply alike, so
    this is the one place all of them meet before they are heard. It also decides the reply the audit log records, which is
    built from what a filter returned: what the user heard, never what was sent to the speaker. See voice/spoken.py."""
    return SaidInTTS(
        clock,
        client=client,
        settings=SaidInTTS.Settings(voice=source(voice), language=LANGUAGE),
        text_filters=[SpokenForm()],
    )
