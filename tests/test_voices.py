"""Choosing the voice: the voices heard in turn, the one kept, and what the speaker says each line in."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol, override

import pytest
from conftest import Running, running
from pipecat.frames.frames import Frame, InterruptionFrame, TTSAudioRawFrame
from pipecat.processors.filters.identity_filter import IdentityFilter
from test_draft_review import QUESTION, SHOP, Conversation, call, start
from test_playback import Stubbed

from hands.core.playback import Line, hands_says, resume
from hands.daemon.config import Config, SampleLines, Settings
from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice import voicechoice, voices
from hands.voice.library import Library
from hands.voice.player import Act, Player, line_frame
from hands.voice.tool import audited
from hands.voice.tools import voice_tools
from hands.voice.voicechoice import DEFAULT, VOICES, Chosen, LibraryVoice, Saved, Voice, chosen, parse_voice
from hands.voice.voices import Voices, sample


class Speaker(Stubbed):
    """Pipecat's own TTS service with the synthesis taken out: each line is said, as a record of the voice it was said
    in, with the service's settings moved by the same frames that move pocket-tts's."""

    def __init__(self, voice: Voice) -> None:
        super().__init__(voice=voice)
        self.said: list[tuple[str, str]] = []
        self.spoke = asyncio.Event()
        self.hold: asyncio.Event | None = None
        self.fail = False

    @override
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        self.said.append((str(self._settings.voice), text))
        self.spoke.set()
        if self.hold is not None:
            await self.hold.wait()
        yield TTSAudioRawFrame(b"\x01\x00", 16000, 1, context_id=context_id)
        receipt = None if self._sentence is None else self._sentence.receipt
        if not self.fail and receipt is not None:
            receipt.confirm()

    async def until(self, count: int) -> list[tuple[str, str]]:
        while len(self.said) < count:
            self.spoke.clear()
            await self.spoke.wait()
        return self.said


# The settings of a run started with no file: every default.
_NO_FILE = Settings(None, Config())


def ready(_voice: Chosen) -> asyncio.Future[None]:
    """Every voice already in the cache."""
    done = asyncio.Future[None]()
    done.set_result(None)
    return done


@asynccontextmanager
async def playing(player: Player, speaker: Speaker) -> AsyncGenerator[Running]:
    output = IdentityFilter()
    async with running([player.lines, speaker, output], [player.watching(speaker, output)]) as run:
        yield run


class Replay(Protocol):
    def act(self, act: Act) -> Awaitable[tuple[Line, ...]]: ...


class Controls(Protocol):
    def hear(self, voices: tuple[Chosen, ...]) -> Coroutine[object, object, Chosen]: ...

    def use(self, voice: Chosen) -> Coroutine[object, object, None]: ...


def audition(owner: Controls, samples: tuple[Chosen, ...]) -> asyncio.Task[Chosen]:
    return asyncio.create_task(owner.hear(samples))


class Download:
    """A transfer held until the test acts or the picker cancels it."""

    def __init__(self) -> None:
        self.started = asyncio.Future[None]()
        self.release = asyncio.Future[None]()

    def __call__(self, voice: Chosen) -> asyncio.Future[None]:
        if voice == "alba":
            self.started.set_result(None)
            return self.release
        return ready(voice)


async def offline(voice: Chosen) -> None:
    raise OSError(f"cannot reach the hub for {voice}")


def unlisted() -> Library:
    """A library that lists nothing: no test lists the real library, so each search finds nothing unless it is given a listing."""
    return Library(VirtualClock(), lambda: [])


def test_the_voices_on_offer_are_the_ones_the_installed_pocket_tts_resolves_by_name() -> None:
    from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

    assert tuple(_ORIGINS_OF_PREDEFINED_VOICES) == VOICES


def test_a_voice_is_named_as_a_person_says_it_and_one_hands_does_not_have_is_refused() -> None:
    assert parse_voice("Bill Boerst") == "bill_boerst"
    assert parse_voice("charles") == DEFAULT
    # A library voice is a folder and a file, so a bare name that is no built-in is refused at the parser, not sent to the hub.
    assert parse_voice("kyutai/Zed") == LibraryVoice("kyutai/Zed")
    with pytest.raises(Rejected, match="no voice called 'Zed'"):
        parse_voice("Zed")
    with pytest.raises(Rejected, match="no voice called 'Zed!'"):
        parse_voice("Zed!")


def test_the_voice_is_the_default_until_one_is_kept() -> None:
    home = Home(Path("/nonexistent"))
    assert chosen(home) == DEFAULT


def test_a_chosen_voice_is_read_back_by_a_daemon_started_after_it(tmp_path: Path) -> None:
    voicechoice.keep(Home(tmp_path), parse_voice("Mary"))
    # A new Home over the same directory is a restart: nothing is carried but the file.
    assert chosen(Home(tmp_path)) == "mary"


def test_a_hand_edited_choice_hands_has_no_voice_for_is_refused_by_name(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.voice.write_text("../zed\n")
    with pytest.raises(Rejected, match=f"{home.voice} says '../zed'"):
        chosen(home)


def test_a_choice_that_is_not_text_is_refused_by_name(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.voice.write_bytes(b"\xff\xfe")
    with pytest.raises(Rejected, match="names no voice"):
        chosen(home)


async def test_a_voice_that_cannot_be_fetched_is_neither_heard_nor_kept(tmp_path: Path) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    tools = {
        tool.name: tool
        for tool in voice_tools(
            Voices(home, player, offline, unlisted(), voicechoice.DEFAULT, SampleLines(home, _NO_FILE))
        )
    }
    async with playing(player, speaker) as run:
        assert "cannot reach the hub for mary" in str((await tools["hear_voices"].body(names=["Mary"]))["error"])
        assert "cannot reach the hub for mary" in str((await tools["use_voice"].body(name="Mary"))["error"])
        await run.worker.queue_frame(line_frame(hands_says("Still me.")))
        assert await speaker.until(1) == [(DEFAULT, "Still me.")]
    assert not home.voice.exists()


async def test_the_voices_heard_each_say_their_line_in_their_own_voice_and_the_next_line_is_in_the_kept_one(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    chosen_voices = Voices(home, player, ready, unlisted(), voicechoice.DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker) as run:
        assert await chosen_voices.hear((Voice("mary"), Voice("bill_boerst"))) == DEFAULT
        await run.worker.queue_frame(line_frame(hands_says("Back to you.")))
        assert await speaker.until(3) == [
            ("mary", sample(Voice("mary"))),
            ("bill_boerst", sample(Voice("bill_boerst"))),
            (DEFAULT, "Back to you."),
        ]

        await chosen_voices.use(Voice("mary"))
        await run.worker.queue_frame(line_frame(hands_says("Like this.")))
        assert (await speaker.until(4))[-1] == ("mary", "Like this.")
    assert chosen(Home(tmp_path)) == "mary"


async def test_a_library_voice_chosen_is_told_by_what_the_tts_service_is_handed(tmp_path: Path) -> None:
    # One string names the voice to the TTS service and to the speaker's SpeakingIn.
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    async with playing(player, speaker) as run:
        await Voices(
            Home(tmp_path), player, ready, unlisted(), voicechoice.DEFAULT, SampleLines(Home(tmp_path), _NO_FILE)
        ).use(LibraryVoice("vctk/p225_023_enhanced"))
        await run.worker.queue_frame(line_frame(hands_says("In the library's voice.")))
        [(spoke_in, _)] = await speaker.until(1)
    assert spoke_in == voices.source(LibraryVoice("vctk/p225_023_enhanced"))
    assert spoke_in.startswith("hf://")


async def test_a_hearing_and_a_choice_called_together_each_run_whole(tmp_path: Path) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    downloading = Download()
    chosen_voices: Controls = Voices(home, player, downloading, unlisted(), voicechoice.DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker) as run:
        preview = audition(chosen_voices, (Voice("alba"), Voice("bill_boerst")))
        await downloading.started
        try:
            speaker.hold = asyncio.Event()
            choosing = asyncio.create_task(chosen_voices.use(Voice("mary")))
            downloading.release.set_result(None)
            _ = await speaker.until(1)
            assert not choosing.done()
            assert chosen(home) == DEFAULT
            speaker.hold.set()
            assert await preview == DEFAULT
            await choosing
        finally:
            _ = downloading.release.cancel()
        await run.worker.queue_frame(line_frame(hands_says("After both.")))
        said = await speaker.until(3)
    assert said == [
        ("alba", sample(Voice("alba"))),
        ("bill_boerst", sample(Voice("bill_boerst"))),
        ("mary", "After both."),
    ]
    assert chosen(home) == "mary"


async def test_a_hearing_cut_short_still_ends_in_the_voice_hands_speaks_in(tmp_path: Path) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    async with playing(player, speaker) as run:
        speaker.hold = asyncio.Event()
        owner = Voices(home, player, ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
        preview = audition(owner, VOICES[:3])
        _ = await speaker.until(1)
        await run.worker.queue_frame(InterruptionFrame())
        with pytest.raises(voices.InterruptedPreview):
            _ = await preview
        speaker.hold.set()
        await run.worker.queue_frame(line_frame(hands_says("After the barge-in.")))
        assert await speaker.until(2) == [(VOICES[0], sample(VOICES[0])), (DEFAULT, "After the barge-in.")]
        replay: Replay = player
        _ = await replay.act(resume)
        assert (await speaker.until(3))[-1] == (VOICES[0], sample(VOICES[0]))
    assert chosen(home) == DEFAULT


async def test_each_voice_tool_answers_with_the_voice_spoken_in_after_it_and_refuses_a_voice_hands_lacks(
    tmp_path: Path,
) -> None:
    recorded: list[Entry] = []
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    tools = {
        tool.name: audited(VirtualClock(), tool, recorded.append)
        for tool in voice_tools(
            Voices(Home(tmp_path), player, ready, unlisted(), voicechoice.DEFAULT, SampleLines(Home(tmp_path), _NO_FILE))
        )
    }
    async with playing(player, speaker):
        assert await tools["voices_on_offer"].body() == {"speaking_in": DEFAULT, "voices": VOICES}
        assert await tools["hear_voices"].body(names=["Eve"]) == {"heard": ["eve"], "speaking_in": "charles"}
        assert await tools["use_voice"].body(name="Eve") == {"speaking_in": "eve"}
        assert speaker.said[-1] == ("eve", "This is Eve. I'll use this voice from now on.")
        assert (await tools["voices_on_offer"].body())["speaking_in"] == "eve"
        refused = await tools["use_voice"].body(name="Zed!")
        assert "no voice called 'Zed!'" in str(refused["error"])
    assert [(entry.event, entry.outcome) for entry in recorded if isinstance(entry, WideEvent)] == [
        ("tool.run", "ok")
    ] * 4 + [("tool.run", "failed")]
    assert len(recorded) == 5
    assert chosen(Home(tmp_path)) == "eve"


async def test_the_voice_spoken_in_is_the_one_the_speaker_was_handed_and_not_a_file_edited_by_hand(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    chosen_voices = Voices(home, player, ready, unlisted(), Voice("alba"), SampleLines(home, _NO_FILE))
    assert chosen_voices.speaking_in() == "alba"
    # Taken up at the next start, as hands speaks on in alba until then; a name that is no voice is never read here.
    home.voice.write_text("zed!\n")
    assert chosen_voices.speaking_in() == "alba"
    async with playing(player, speaker):
        await chosen_voices.use(Voice("mary"))
        assert await chosen_voices.hear((Voice("eve"),)) == "mary"
    assert chosen_voices.speaking_in() == "mary"


async def test_a_voice_heard_says_the_line_config_toml_gives_it_and_a_voice_given_none_says_hands_own(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    home.config.write_text('[sample_lines]\nmary = "Mary here, with your news."\n')
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    async with playing(player, speaker):
        owner: Controls = Voices(home, player, ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
        _ = await owner.hear((Voice("mary"), Voice("alba")))
        assert await speaker.until(2) == [("mary", "Mary here, with your news."), ("alba", sample(Voice("alba")))]


async def test_a_line_previewed_is_said_in_its_voice_and_kept_nowhere_and_a_blank_one_is_hands_own(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    chosen_voices = Voices(home, player, ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker) as run:
        assert await chosen_voices.preview(Voice("mary"), "Not saved yet.") == DEFAULT
        await chosen_voices.preview(Voice("mary"), "  ")
        await run.worker.queue_frame(line_frame(hands_says("Back to you.")))
        assert await speaker.until(3) == [
            ("mary", "Not saved yet."),
            ("mary", sample(Voice("mary"))),
            (DEFAULT, "Back to you."),
        ]
    assert not home.config.exists()


async def test_a_line_kept_is_said_from_the_next_hearing_on_and_a_blank_one_goes_back_to_hands_own(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    chosen_voices = Voices(home, player, ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker):
        assert await chosen_voices.keep_line(Voice("bill_boerst"), " Bill, at your service. ") == Saved(
            "bill_boerst", "Bill, at your service."
        )
        await chosen_voices.hear((Voice("bill_boerst"),))
        assert await chosen_voices.keep_line(Voice("bill_boerst"), "") == Saved(
            "bill_boerst", sample(Voice("bill_boerst"))
        )
        await chosen_voices.hear((Voice("bill_boerst"),))
        assert await speaker.until(2) == [
            ("bill_boerst", "Bill, at your service."),
            ("bill_boerst", sample(Voice("bill_boerst"))),
        ]


async def test_a_line_kept_over_a_hand_written_key_for_the_voice_is_the_line_it_says_when_heard(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[sample_lines]\n"Bill Boerst" = "Hand-written."\n')
    player, speaker = Player(lambda _: None), Speaker(DEFAULT)
    chosen_voices = Voices(home, player, ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker):
        assert await chosen_voices.keep_line(Voice("bill_boerst"), "Saved from the page.") == Saved(
            "Bill Boerst", "Saved from the page."
        )
        await chosen_voices.hear((Voice("bill_boerst"),))
        assert await speaker.until(1) == [("bill_boerst", "Saved from the page.")]
    assert home.config.read_text() == '[sample_lines]\n"Bill Boerst" = "Saved from the page."\n'


async def test_a_file_whose_sample_line_key_names_no_voice_or_one_voice_twice_refuses_the_hearing_naming_it(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    chosen_voices = Voices(home, Player(lambda _: None), ready, unlisted(), DEFAULT, SampleLines(home, _NO_FILE))
    home.config.write_text('[sample_lines]\n"Zed!" = "Who?"\n')
    with pytest.raises(Rejected, match="no voice called 'Zed!'"):
        await chosen_voices.hear((Voice("mary"),))
    home.config.write_text('[sample_lines]\nbill_boerst = "One."\n"Bill Boerst" = "Two."\n')
    with pytest.raises(Rejected, match="names one voice twice"):
        await chosen_voices.said_by((Voice("bill_boerst"),))

async def test_hear_more_repeat_and_choose_during_a_pending_draft(tmp_path: Path) -> None:
    desk = Conversation(tmp_path)
    await start(desk)
    _ = await call(desk, "session_overview", include_quiet=True)
    draft = await call(desk, "stage_draft", session="Shop", text=QUESTION, resolutions=[])
    speaker = Speaker(DEFAULT)
    _ = desk.home.config.write_text('[sample_lines]\nmary = "All clear."\n')
    async with playing(desk.player, speaker) as run:
        first = await call(desk, "hear_voices", names=[])
        assert first["heard"] == ["charles", "alba", "mary"]
        assert "repeat" in str(first["says"])
        assert speaker.said[2] == ("mary", "This is Mary. All clear.")
        second = await call(desk, "hear_voices", names=[], group=first["next_group"])
        assert second["heard"] == ["cosette", "marius", "javert"]
        assert await call(desk, "hear_voices", names=[], group=second["group"]) == second
        assert chosen(desk.home) == DEFAULT
        assert [name for name, _ in speaker.said] == ["charles", "alba", "mary", *VOICES[:3], *VOICES[:3]]
        for name, words in speaker.said:
            assert name.title() in words
        assert await call(desk, "use_voice", name="Marius") == {"speaking_in": "marius"}
        _ = await run.worker.queue_frame(line_frame(hands_says("What's next?")))
        assert (await speaker.until(11))[-2:] == [
            ("marius", "This is Marius. I'll use this voice from now on."),
            ("marius", "What's next?"),
        ]
    assert chosen(Home(desk.home.root)) == "marius"
    assert (await call(desk, "read_draft"))["says"] == draft["says"]
    assert desk.sessions.pending_drafts[SHOP].words.text == QUESTION
    assert not desk.writes


async def test_a_cut_while_downloading_cannot_start_a_late_preview(tmp_path: Path) -> None:
    home = Home(tmp_path, application=True)
    player, speaker, download = Player(lambda _: None), Speaker(DEFAULT), Download()
    owner = Voices(home, player, download, None, DEFAULT, SampleLines(home, _NO_FILE))
    async with playing(player, speaker) as run:
        preview = audition(owner, (Voice("alba"), Voice("mary")))
        await download.started
        await run.worker.queue_frame(InterruptionFrame())
        with pytest.raises(voices.InterruptedPreview):
            _ = await preview
        assert download.release.cancelled()
        await run.worker.queue_frame(line_frame(hands_says("New question.")))
        assert await speaker.until(1) == [(DEFAULT, "New question.")]
    assert chosen(home) == DEFAULT


async def test_a_missing_receipt_and_a_failed_save_leave_the_previous_voice_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path, application=True)
    old = Voice("mary")
    voicechoice.keep(home, old)
    player, speaker = Player(lambda _: None), Speaker(old)
    owner = Voices(home, player, ready, None, old, SampleLines(home, _NO_FILE))
    tools = {tool.name: tool for tool in voice_tools(owner)}
    assert "find_voices" not in tools

    def full(_home: Home, _voice: Chosen) -> None:
        raise OSError("disk full")

    async with playing(player, speaker) as run:
        unclear = await tools["use_voice"].body(name="Bill")
        assert unclear["speaking_in"] == old
        assert unclear["alternatives"] == ("mary", "charles")
        speaker.fail = True
        failed = await tools["hear_voices"].body(names=["Alba", "Charles"])
        assert "couldn't play Alba" in str(failed["error"])
        assert "heard" not in failed
        assert speaker.said == [("alba", sample(Voice("alba")))]
        speaker.fail = False
        with monkeypatch.context() as patch:
            patch.setattr(voices, "keep", full)
            refused = await tools["use_voice"].body(name="Alba")
        assert "couldn't save Alba" in str(refused["error"])
        assert chosen(home) == owner.speaking_in() == old
        await run.worker.queue_frame(line_frame(hands_says("I can still help.")))
        assert (await speaker.until(2))[-1] == (old, "I can still help.")
        assert (await tools["hear_voices"].body(names=["Alba"]))["heard"] == ["alba"]
        assert (await tools["use_voice"].body(name="Alba"))["speaking_in"] == "alba"
        assert chosen(home) == "alba"
        speaker.fail = True
        missed = await tools["use_voice"].body(name="Mary")
        assert missed["speaking_in"] == chosen(home) == "mary"
        assert "saved Mary" in str(missed["error"])
        assert "didn't play" in str(missed["error"])

async def test_a_choice_cut_while_downloading_is_kept_without_speaking_over_the_next_turn(tmp_path: Path) -> None:
    home = Home(tmp_path, application=True)
    player, speaker, download = Player(lambda _: None), Speaker(DEFAULT), Download()
    owner = Voices(home, player, download, None, DEFAULT, SampleLines(home, _NO_FILE))
    tools = {tool.name: tool for tool in voice_tools(owner)}
    async with playing(player, speaker) as run:
        choice = asyncio.ensure_future(tools["use_voice"].body(name="Alba"))
        await download.started
        cut = player.next_barge_in()
        await run.worker.queue_frame(InterruptionFrame())
        _ = await cut
        download.release.set_result(None)
        assert await choice == {"speaking_in": "alba"}
        assert chosen(home) == "alba"
        await run.worker.queue_frame(line_frame(hands_says("New question.")))
        assert await speaker.until(1) == [("alba", "New question.")]
