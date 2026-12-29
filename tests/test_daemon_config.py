"""The process boundary: the settings file, parsed once, and the secret each backend it names reaches its model with."""

import asyncio
import json
import os
import re
import shutil
import tempfile
import threading
import weakref
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import NoReturn, cast

import pytest
from conftest import LOGGED_IN, laid_out, onboard, pin, shell_without_hands_settings, spawned_on
from fakechildren import FakeChildren, exited
from fakeindicators import FIRST, FakeIndicators
from fakeparties import main_on_fakes
from fakeprocesses import processes
from faketerminals import FakeFritters, FakeScreen, FakeTerminals
from fixtures.fakemachine import UNMANAGED
from fixtures.pins import LAID_OUT
from fixtures.sessionregistry import new_sessions
from test_asides import BRAIN, HEADERS, OPENED, Waiting, answered, as_sent, main_turn, reply

from hands.brain import configdir, pinned, process
from hands.brain.fork import Credential, Turn
from hands.brain.handover import Carried, Handed, Handing, handed_bytes, read_handed
from hands.brain.session import BrainSession
from hands.clock import SYSTEM, Clock
from hands.core.front import FrontUnread
from hands.core.session import PinnedClaude, Runnable
from hands.core.wire import UPSTREAM, Text
from hands.daemon import cli, config, handover, preflight, run, sharedmemory
from hands.daemon.backend import backend
from hands.daemon.config import Claude, Config
from hands.daemon.handover import BRAIN_HANDOVER, Handover, arguments, handed_over
from hands.daemon.restart import RESTART_SIGNAL
from hands.daemon.sharedmemory import Descriptor, parsed
from hands.daemon.starting import (
    CannotStart,
    Cause,
    Ended,
    Failing,
    QuitKey,
    Signalled,
    Start,
    Stop,
    start,
)
from hands.sessions import audit, heartbeat
from hands.sessions.audit import Entry, SettingsEdited
from hands.sessions.child import SpawnedChildren
from hands.sessions.home import Home
from hands.sessions.payload import Rejected
from hands.sessions.processes import parse_pid
from hands.sessions.registry import Sessions
from hands.sessions.wide import WideEvent
from hands.virtualclock import VirtualClock
from hands.voice import voicechoice
from hands.voice.backends import Account, ClaudeCodeBackend
from hands.voice.desk import Desk, Loaded, Resting
from hands.voice.devicechoice import Auto, Choices, Named, Off
from hands.voice.listening import Driving, Listening, ListeningMode, ListeningModes
from hands.voice.offeredmodels import OFFERED_MODELS, OfferedModel
from hands.voice.wakeword import HEY_HANDS, Word

HOME = Home(Path("/Users/someone/.hands"))


def caught_up() -> Callable[[], Awaitable[None]]:
    """The spool's hearing, already caught up on what the spool held as the run began."""

    async def caught() -> None:
        return None

    return caught


def test_no_file_is_the_brain_on_sonnet(tmp_path: Path) -> None:
    assert config.load(Home(tmp_path)) == config.Settings(
        None, Config(llm=Claude(model="claude-sonnet-5-5"), collector=None)
    )
    assert config.parse("") == Config()


def test_the_file_names_the_backend_and_its_model(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nbackend = "claude"\nmodel = "claude-opus-5-5"\n')
    settings = config.load(home)
    assert settings.config == Config(llm=Claude(model="claude-opus-5-5"))
    assert settings.path(home) == home.config
    assert config.parse('[llm]\nmodel = "claude-opus-5-5"\n').llm == Claude(model="claude-opus-5-5")


@pytest.mark.outside
def test_the_file_names_how_hands_comes_across_in_the_users_words(fake_claude: Path, tmp_path: Path) -> None:
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    brain = pin(home.brain, fake_claude)
    home.config.write_text('[talk]\npersonality = """\n  Dry and wry.\n"""\n')
    assert (
        run.configured_from(
            spawned_on(SYSTEM),
            home,
            config.load(home),
            preflight.preflight(home, brain, UNMANAGED, shell_without_hands_settings()),
        ).voice.personality
        == "Dry and wry."
    )
    # Left out, hands comes across as its own.
    assert config.parse("").personality is None


def test_the_file_names_the_wake_word_hey_hands_the_one_hands_ships_or_the_users_own_model() -> None:
    # Left out, it is Hey Hands, heard with the model in the package.
    assert config.parse("").wake == HEY_HANDS
    # The user's own is said as written, its spaces collapsed, and its model's path may start at the home directory.
    assert config.parse(
        '[talk]\nwake_word = "Hey Computer"\nwake_word_model = "~/wake/hey_computer.onnx"\n'
    ).wake == Word("Hey Computer", Path.home() / "wake" / "hey_computer.onnx")
    assert config.parse(
        '[talk]\nwake_word = " Hey   Computer "\nwake_word_model = "/wake/hey_computer.onnx"\n'
    ).wake == Word("Hey Computer", Path("/wake/hey_computer.onnx"))


@pytest.mark.outside
def test_the_file_names_the_audio_devices_each_auto_off_or_a_device_by_name(fake_claude: Path, tmp_path: Path) -> None:
    # Left out, each side follows the system's default, as auto does, however it is capitalised.
    assert config.parse("").devices == Choices(Auto(), Auto())
    assert config.parse('[audio]\ninput_device = "Auto"\noutput_device = "auto"\n').devices == Choices(Auto(), Auto())
    # Off opens no device, however it is capitalised; any other text is a device's name, as the system gives it, matched as written.
    assert config.parse('[audio]\ninput_device = "Off"\noutput_device = "off"\n').devices == Choices(Off(), Off())
    named = config.parse(
        '[audio]\ninput_device = " MacBook Pro Microphone "\noutput_device = "Off Stage Monitor"\n'
    ).devices
    assert named == Choices(Named("MacBook Pro Microphone"), Named("Off Stage Monitor"))
    assert config.parse('[audio]\noutput_device = "MacBook Pro Speakers"\n').devices == Choices(
        Auto(), Named("MacBook Pro Speakers")
    )
    # And the voice is built on them.
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    brain = pin(home.brain, fake_claude)
    home.config.write_text('[audio]\ninput_device = "MacBook Pro Microphone"\n')
    assert run.configured_from(
        spawned_on(SYSTEM),
        home,
        config.load(home),
        preflight.preflight(home, brain, UNMANAGED, shell_without_hands_settings()),
    ).voice.devices == Choices(Named("MacBook Pro Microphone"), Auto())


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("[llm\n", "not TOML"),
        ('[llm]\nbackend = "local"\n', "backend 'local' is not one hands runs on: it runs on claude, the brain"),
        # A model API reached with a key is no harness hands drives.
        (
            '[llm]\nbackend = "anthropic"\n',
            "backend 'anthropic' is not one hands runs on: it runs on claude, the brain, a Claude Code of its own, never on a model API reached with a key",
        ),
        ('[llm]\nbackend = "openai"\n', "backend 'openai' is not one hands runs on"),
        # A url for the brain would be ignored, its requests going through hands' proxy, so it is refused.
        (
            '[llm]\nbackend = "claude"\nurl = "http://localhost:8080"\n',
            "[llm] for claude has no 'url'; it takes backend, model",
        ),
        ('[llm]\nurl = "https://api.anthropic.com"\n', "[llm] for claude has no 'url'; it takes backend, model"),
        # A key misspelled is refused, not a setting silently left at its default.
        ('[llm]\nmodle = "m"\n', "has no 'modle'"),
        ('voice = "charles"\n', "the file has no 'voice'"),
        ("[llm]\nmodel = 4\n", "model should be a non-empty string, got 4"),
        ('llm = "claude"\n', "llm should be a table"),
        ('[talk]\npersonality = "  "\n', "[talk] personality should be a non-empty string"),
        ('[talk]\nmood = "dry"\n', "[talk] has no 'mood'; it takes personality, wake_word, wake_word_model"),
        # A phrase with no model could never be heard: hands ships none of openWakeWord's own words, so one of them named
        # alone is refused like any other, saying what to write instead.
        (
            '[talk]\nwake_word = "Hey Jarvis"\n',
            "[talk] wake_word and wake_word_model go together: the phrase of a word you trained, which hands tells you to say, and the model trained on it (docs/wake-word-training.md). Leave both out for Hey Hands, the word hands ships",
        ),
        ('[talk]\nwake_word_model = "/models/hey_computer.onnx"\n', "wake_word and wake_word_model go together"),
        (
            '[talk]\nwake_word = " "\nwake_word_model = "/models/hey_computer.onnx"\n',
            "[talk] wake_word should be a non-empty string",
        ),
        (
            '[talk]\nwake_word = "Hey Computer"\nwake_word_model = "models/hey_computer.onnx"\n',
            "is not a full path to an ONNX model",
        ),
        (
            '[talk]\nwake_word = "Hey Computer"\nwake_word_model = "/models/hey_computer.tflite"\n',
            "is not a full path to an ONNX model",
        ),
        (
            '[audio]\nmicrophone = "MacBook Pro Microphone"\n',
            "[audio] has no 'microphone'; it takes input_device, output_device",
        ),
        ('[audio]\ninput_device = " "\n', "[audio] input_device should be a non-empty string"),
        ("[audio]\noutput_device = false\n", "[audio] output_device should be a non-empty string, got False"),
        ('audio = "off"\n', "audio should be a table"),
    ],
)
def test_a_file_that_does_not_parse_is_refused_saying_what_is_wrong(text: str, said: str) -> None:
    with pytest.raises(Rejected) as refused:
        config.parse(text)
    assert said in str(refused.value)


def test_a_refused_file_is_refused_naming_itself(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nbackend = "local"\n')
    with pytest.raises(Rejected, match=f"{home.config}: \\[llm\\] backend 'local'"):
        config.load(home)


def test_the_collector_is_an_http_address_spelled_without_a_trailing_slash() -> None:
    assert config.parse("").collector is None
    assert (
        config.parse('[telemetry]\ncollector = "http://otel.example:4318/"\n').collector == "http://otel.example:4318"
    )
    assert config.parse('[telemetry]\ncollector = "https://[::1]:4318/otel"\n').collector == "https://[::1]:4318/otel"
    # No scheme, a bracket left open, no host, a port out of range, the traces endpoint itself, a query, credentials
    # urllib would take for part of the host and the log would hold: none is a
    # base address a batch could ever be posted under, so each is refused as the file is read, not batch by batch.
    for unusable in (
        "otel.example:4317",
        "http://[::1:4318",
        "http://:4318",
        "http://otel.example:99999",
        "http://otel.example:4318/v1/traces",
        "http://otel.example:4318?x=1",
        "http://user:secret@otel.example:4318",
    ):
        with pytest.raises(Rejected, match="is not an OTLP/HTTP collector's base address") as refused:
            config.parse(f'[telemetry]\ncollector = "{unusable}"\n')
        # A refused edit is a log line: the address it refused is not in it.
        assert "secret" not in str(refused.value)
    with pytest.raises(Rejected, match="\\[telemetry\\] has no 'endpoint'"):
        config.parse('[telemetry]\nendpoint = "http://otel.example:4318"\n')


def test_a_file_naming_a_transcription_server_or_a_whisper_model_is_refused() -> None:
    # Either would be a setting silently not applied: hands transcribes with its own Whisper, on one model.
    with pytest.raises(Rejected, match="the file has no 'transcription'"):
        config.parse('[transcription]\nurl = "http://127.0.0.1:8610/v1"\n')
    with pytest.raises(Rejected, match="the file has no 'whisper'"):
        config.parse('[whisper]\nmodel = "mlx-community/whisper-large-v3-turbo"\n')


@pytest.mark.outside
def test_a_brain_it_cannot_reach_stops_the_start_naming_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_claude: Path
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    brain = pin(home.brain, fake_claude)
    with pytest.raises(CannotStart, match="`hands login` gives it one"):
        run.configured_from(
            spawned_on(SYSTEM),
            home,
            config.load(home),
            preflight.preflight(home, brain, UNMANAGED, shell_without_hands_settings()),
        )


def test_a_hands_setting_left_in_the_environment_stops_the_start_naming_the_file(tmp_path: Path) -> None:
    # The variables settings used to be: one still exported would run hands on the default backend, silently.
    home = Home(tmp_path)
    laid_out(home)
    environment = {"HANDS_HOME": str(tmp_path), "HANDS_LLM": "claude", "HANDS_WHISPER_MODEL": "w"}
    with pytest.raises(CannotStart, match=f"^HANDS_LLM, HANDS_WHISPER_MODEL set, .* put the setting in {home.config}"):
        run.configured_from(
            FakeChildren(SYSTEM, {str(LAID_OUT.claude(home.brain)): exited(0, LOGGED_IN)}),
            home,
            config.load(home),
            preflight.preflight(home, LAID_OUT, UNMANAGED, environment),
        )


@pytest.mark.outside
def test_claude_is_the_brain_on_the_login_in_hands_own_config_dir_with_no_key(
    fake_claude: Path, tmp_path: Path
) -> None:
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    assert backend(
        spawned_on(SYSTEM), Claude(), home, os.environ, Runnable(PinnedClaude(fake_claude, pinned.PIN.version), None)
    ) == ClaudeCodeBackend(
        model="claude-sonnet-5-5",
        config_dir=home.brain,
        account=Account("claude.ai", "brain@example.com"),
        brain=Runnable(PinnedClaude(fake_claude, pinned.PIN.version), None),
    )
    assert (
        backend(
            spawned_on(SYSTEM),
            Claude(model="claude-opus-5-5"),
            home,
            os.environ,
            Runnable(PinnedClaude(fake_claude, pinned.PIN.version), None),
        ).model
        == "claude-opus-5-5"
    )


@pytest.mark.outside
@pytest.mark.parametrize("model", OFFERED_MODELS)
def test_claude_runs_on_each_model_on_offer(fake_claude: Path, tmp_path: Path, model: OfferedModel) -> None:
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    assert (
        backend(
            spawned_on(SYSTEM),
            Claude(model=model),
            home,
            os.environ,
            Runnable(PinnedClaude(fake_claude, pinned.PIN.version), None),
        ).model
        == model
    )


def test_a_claude_model_not_on_offer_is_refused_as_the_file_is_parsed() -> None:
    # A model by its spoken name, one that does not exist, and a real one hands does not offer: each is refused naming the
    # ones it does.
    for model in ("opus", "claude-opus-9", "claude-sonnet-4-5-20250929"):
        with pytest.raises(Rejected, match=f"^hands runs Claude on {', '.join(OFFERED_MODELS)}, not {model!r}$"):
            config.parse(f'[llm]\nbackend = "claude"\nmodel = "{model}"\n')


def test_a_model_flag_outranks_the_files_on_the_files_backend(tmp_path: Path) -> None:
    home = Home(tmp_path)
    assert config.load(home, "claude-opus-5-5") == config.Settings(
        None, Config(llm=Claude(model="claude-opus-5-5")), "claude-opus-5-5"
    )
    home.config.write_text(
        '[llm]\nbackend = "claude"\nmodel = "claude-fable-5-1"\n[telemetry]\ncollector = "http://otel.example:4318"\n'
    )
    assert config.load(home, "claude-opus-5-5").config == Config(
        llm=Claude(model="claude-opus-5-5"), collector="http://otel.example:4318"
    )
    # The file's model, outranked, is never read: one hands no longer offers is no reason to refuse the run.
    home.config.write_text('[llm]\nbackend = "claude"\nmodel = "claude-sonnet-4"\n')
    assert config.load(home, "claude-opus-5-5").config == Config(llm=Claude(model="claude-opus-5-5"))


@pytest.mark.parametrize("given", ["  ", "opus"])
def test_a_model_flag_hands_does_not_offer_refuses_the_start_on_its_event_naming_the_flag_not_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], given: str
) -> None:
    # A restart carries the run's --model onto the release an update brings, which may not offer it: the refusal is the
    # start's own, on record for a launcher nobody watches.
    from hands.voice import eventtap

    home = Home(tmp_path)
    laid_out(home)
    home.config.write_text('[llm]\nbackend = "claude"\n')
    monkeypatch.setattr(eventtap, "granted", lambda: True)

    def logged_in(*_: object) -> Account:
        return Account("claude.ai", "brain@example.com")

    monkeypatch.setattr(process, "logged_in", logged_in)
    assert main_on_fakes(["--home", str(home.root), "run", "--model", given], clock=SYSTEM, pin=LAID_OUT) == 1
    reason = f"--model: hands runs Claude on {', '.join(OFFERED_MODELS)}, not {given.strip()!r}; then run hands again"
    assert capsys.readouterr().err == f"hands: {reason}\n"
    [refused] = [line for line in map(json.loads, audit.tail(home.audit, 100)[0]) if line.get("event") == "hands.start"]
    assert (refused["outcome"], refused["error"], refused["facts"]["model_flag"]) == (
        "failed",
        f"CannotStart: {reason}",
        given,
    )


def test_a_start_says_the_model_flag_it_was_given_though_refused_before_the_settings_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hands.voice import eventtap

    home = Home(tmp_path)
    monkeypatch.setattr(eventtap, "granted", lambda: False)
    monkeypatch.setattr(eventtap, "ask", lambda: None)
    for given in ((), ("--model", "claude-opus-5-5")):
        assert main_on_fakes(["--home", str(home.root), "run", *given], clock=SYSTEM) == 1
    capsys.readouterr()
    starts = [line for line in map(json.loads, audit.tail(home.audit, 100)[0]) if line.get("event") == "hands.start"]
    assert [(start["outcome"], start["facts"]["model_flag"]) for start in starts] == [
        ("failed", None),
        ("failed", "claude-opus-5-5"),
    ]


class Execed(Exception):
    """A restart's exec, faked: raised with the argv it would have run and the descriptors it would have kept open."""


def execd(argv: list[str], *kept: Descriptor) -> None:
    raise Execed(argv, kept)


def held_nothing(_clock: Clock, _home: Home, _record: object, *, restarted: bool) -> None:
    pass


def door_open(*_: object) -> config.Settings:
    return config.Settings(None, Config(), None)


def restarting_on_fakes(
    monkeypatch: pytest.MonkeyPatch, door: Callable[..., config.Settings], loaded: Callable[..., cli.Run]
) -> None:
    """`hands run` with its home held by nothing, its settings read by `door` and its run made by `loaded`, and a
    restart's exec raising Execed."""
    monkeypatch.setattr(cli, "hold", held_nothing)
    monkeypatch.setattr(cli, "door", door)
    monkeypatch.setattr(cli, "loaded", loaded)
    monkeypatch.setattr(cli, "execv", execd)


@pytest.mark.parametrize(
    ("given", "loads", "carried"),
    [((), None, ()), (("--model", " claude-opus-5-5 "), "claude-opus-5-5", ("--model=claude-opus-5-5",))],
)
def test_a_restart_runs_again_on_the_model_flag_the_run_was_given_in_the_listening_mode_its_desk_was_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    given: tuple[str, ...],
    loads: OfferedModel | None,
    carried: tuple[str, ...],
) -> None:
    home = Home(tmp_path)
    loaded_on: list[OfferedModel | None] = []
    # What each run's desk does before the restart: the first goes into conversation mode; the others are restarted before
    # their desk steps the listening mode it starts in, as a restart told while the models load is.
    stepped: list[tuple[ListeningMode, ...]] = [("conversation",), (), ()]
    # The listening mode each run's owner held as it loaded: off, as nothing listens yet, and what a restart then would
    # carry.
    started: list[tuple[ListeningMode, ListeningMode]] = []

    def door(
        _home: Home,
        _pin: pinned.Pin,
        _machine: configdir.Machine,
        _environment: Mapping[str, str],
        model: str | None,
        _run_start: Start,
    ) -> config.Settings:
        return config.Settings(None, Config(), None if model is None else cli.model_flag(model))

    def loaded(
        clock: Clock,
        _parties: cli.Parties,
        home: Home,
        pin: pinned.Pin,
        environment: Mapping[str, str],
        settings: config.Settings,
        heart: heartbeat.Heart,
        record: audit.Record,
        degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
        after_crash: bool,
        run_start: Start,
        listening: Listening,
        driving: Driving,
        _carried: Carried,
    ) -> cli.Run:
        loaded_on.append(settings.model)
        started.append((listening.mode, driving.last_chosen))

        async def restarted(stop: Stop) -> Ended:
            for mode in stepped.pop(0):
                driving.stepped(Desk(Loaded(Resting(mode))))
            stop.tell(Signalled(RESTART_SIGNAL))
            return Ended(None, 0)

        return restarted

    restarting_on_fakes(monkeypatch, door, loaded)
    # One machine across the restart, so the run after ends the indicator the run before showed.
    indicators = FakeIndicators()
    with pytest.raises(Execed) as first:
        main_on_fakes(["--home", str(home.root), "run", *given], clock=SYSTEM, indicators=indicators)
    again = first.value.args[0][-3 - len(carried) :]
    assert again == ["--restarted", str(FIRST), "--listening-mode=conversation", *carried]
    # The restart's own command line parses back to the run it restarts, its --model and all, its desk to start in the
    # listening mode the run before's desk was in; restarted before it steps it, it carries that mode on again.
    with pytest.raises(Execed) as second:
        main_on_fakes(["--home", str(home.root), "run", *again], clock=SYSTEM, indicators=indicators)
    # It hands on the indicator it showed, having ended the one before.
    secondly: list[str] = second.value.args[0][-3 - len(carried) :]
    assert secondly == ["--restarted", str(FIRST + 1), *again[2:]]
    # A hands from before the listening mode had its name restarts into this one with --level, and "engaged" for
    # conversation mode: the run comes back in conversation mode all the same, and hands it on by its name.
    with pytest.raises(Execed) as third:
        main_on_fakes(
            ["--home", str(home.root), "run", *secondly[:2], "--level=engaged", *secondly[3:]],
            clock=SYSTEM,
            indicators=indicators,
        )
    assert third.value.args[0][-3 - len(carried) :] == ["--restarted", str(FIRST + 2), *again[2:]]
    assert (indicators.shown, indicators.retired) == ([home, home, home], [(FIRST, "ended"), (FIRST + 1, "ended")])
    assert (loaded_on, started) == (
        [loads, loads, loads],
        [("off", "off"), ("off", "conversation"), ("off", "conversation")],
    )
    lines = list(map(json.loads, audit.tail(home.audit, 100)[0]))
    # Each start says the --listening-mode it was given and the listening mode its desk starts in, and each run the mode
    # its desk was in and the one last chosen.
    assert [
        (line["facts"]["listening_mode_flag"], line["facts"]["listening_mode_chosen"])
        for line in lines
        if line.get("event") == "hands.start"
    ] == [(None, "off"), ("conversation", "conversation"), ("conversation", "conversation")]
    assert [
        (line["facts"]["listening_mode"], line["facts"]["listening_mode_chosen"])
        for line in lines
        if line.get("event") == "hands.run"
    ] == [("conversation", "conversation"), ("off", "conversation"), ("off", "conversation")]


# The brain's main turn as test_asides tells one: its login, in HEADERS, is "Bearer the-brains-own".
DONE = reply(Text("Done."))
TURN = Turn("x1", "/v1/messages", HEADERS, as_sent(OPENED), DONE)


class Restarting:
    """A fake `loaded`, and what each run it loads was handed: run n's brain sends its main turn TURN where `heard(n)`,
    and the run then ends for `ending`."""

    def __init__(self, heard: Callable[[int], bool], ending: Cause) -> None:
        self.handed: list[Handing] = []
        self._heard = heard
        self._ending = ending

    def loaded(
        self,
        _clock: Clock,
        _parties: cli.Parties,
        _home: Home,
        _pin: pinned.Pin,
        _environment: Mapping[str, str],
        _settings: config.Settings,
        _heart: heartbeat.Heart,
        _record: audit.Record,
        _degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
        _after_crash: bool,
        _run_start: Start,
        _listening: Listening,
        _driving: Driving,
        carried: Carried,
    ) -> cli.Run:
        self.handed.append(carried.handing())
        heard = self._heard(len(self.handed))

        async def ran(stop: Stop) -> Ended:
            if heard:
                main_turn(carried.newest(BrainSession(BRAIN)), TURN.exchange, OPENED, answered(DONE))
            stop.tell(self._ending)
            return Ended(None, 0)

        return ran


def told(home: Home, event: str) -> list[dict[str, object]]:
    """Each `event` the audit log holds, oldest first, as its facts, its outcome and its error."""
    lines = [cast(dict[str, object], json.loads(line)) for line in audit.forwards(home.audit)]
    return [
        {**cast(dict[str, object], line["facts"]), "outcome": line["outcome"], "error": line["error"]}
        for line in lines
        if line.get("event") == event
    ]


def test_a_restart_hands_the_run_after_the_brains_newest_turn_and_login_in_memory_and_the_run_after_starts_from_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    # The first run's brain sends a main turn; the next two are restarted before their brains start, making no Newest.
    restarting = Restarting(lambda run: run == 1, Signalled(RESTART_SIGNAL))
    restarting_on_fakes(monkeypatch, door_open, restarting.loaded)
    indicators = FakeIndicators()
    given: tuple[str, ...] = ()
    for _ in range(3):
        with pytest.raises(Execed) as execed:
            main_on_fakes(["--home", str(home.root), "run", *given], clock=SYSTEM, indicators=indicators)
        argv: list[str] = execed.value.args[0]
        given = tuple(argv[argv.index("run") + 1 :])
    # The run after a restart starts from the turn and login the run before heard, and one restarted before its brain
    # started hands the same on.
    turn = Handed(BRAIN, TURN, Credential(TURN.exchange, "authorization", "Bearer the-brains-own"))
    assert restarting.handed == [Handing(None, 0), Handing(turn, 0), Handing(turn, 0)]
    [descriptor] = [
        parsed(each.removeprefix(f"{BRAIN_HANDOVER}=")) for each in given if each.startswith(BRAIN_HANDOVER)
    ]
    # The exec keeps open the shared memory its arguments name, and no other.
    assert execed.value.args[1] == (descriptor,)
    assert read_handed(sharedmemory.read(descriptor)) == turn
    # Each restart says the turn it wrote and the exchange its login was heard on, and each start the same of the turn it
    # took.
    assert [
        (each["outcome"], each["exchange"], each["credential_from"], each["dropped"])
        for each in told(home, "brain.handover")
    ] == [("ok", "x1", "x1", 0)] * 3
    assert [
        (each["brain_handover"], each.get("brain_handover_exchange"), each.get("brain_handover_credential_from"))
        for each in told(home, "hands.start")
    ] == [("none", None, None), ("taken", "x1", "x1"), ("taken", "x1", "x1")]
    # The login crossed in memory alone: no line written holds it.
    assert not [line for line in audit.forwards(home.audit) if "the-brains-own" in line]


def test_a_restarted_run_releases_the_inherited_brain_turn_when_it_hears_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    original: weakref.ReferenceType[Turn] | None = None

    def track(data: bytes) -> Handed:
        nonlocal original
        handed = read_handed(data)
        original = weakref.ref(handed.turn)
        return handed

    def loaded(*startup: object) -> cli.Run:
        carried = startup[-1]
        assert isinstance(carried, Carried)

        async def ran(stop: Stop) -> Ended:
            newest = carried.newest(BrainSession(BRAIN))
            waiting: Waiting = newest
            assert await waiting.turn() == TURN
            main_turn(newest, "x2", OPENED, answered(DONE))
            assert original is not None
            assert original() is None
            stop.tell(Signalled(RESTART_SIGNAL))
            return Ended(None, 0)

        return ran

    monkeypatch.setattr(handover, "read_handed", track)
    restarting_on_fakes(monkeypatch, door_open, loaded)
    descriptor = sharedmemory.write(SYSTEM, handed_bytes(Handed(BRAIN, TURN, None)))
    with pytest.raises(Execed) as execed:
        main_on_fakes(
            ["--home", str(home.root), "run", *arguments(Handover(None, "off", descriptor))], clock=SYSTEM
        )
    [crossing] = cast(tuple[Descriptor, ...], execed.value.args[1])
    assert read_handed(sharedmemory.read(crossing)).turn.exchange == "x2"
    [started] = told(home, "hands.start")
    assert started["brain_handover_exchange"] == TURN.exchange


def test_a_restart_that_cannot_write_the_brains_turn_still_restarts_and_says_why_and_the_run_after_starts_with_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    restarting = Restarting(lambda run: run == 1, Signalled(RESTART_SIGNAL))

    def full(_clock: Clock, _data: bytes) -> Descriptor:
        raise OSError(28, "No space left on device")

    restarting_on_fakes(monkeypatch, door_open, restarting.loaded)
    monkeypatch.setattr(sharedmemory, "write", full)
    with pytest.raises(Execed) as execed:
        main_on_fakes(["--home", str(home.root), "run"], clock=SYSTEM, indicators=FakeIndicators())
    argv: list[str] = execed.value.args[0]
    # Neither named to the run after nor kept open for it.
    assert ([each for each in argv if each.startswith(BRAIN_HANDOVER)], execed.value.args[1]) == ([], ())
    [written] = told(home, "brain.handover")
    assert (written["outcome"], written["exchange"]) == ("failed", "x1")
    assert "No space left on device" in str(written["error"])
    assert restarting.handed == [Handing(None, 0)]


def test_a_run_handed_a_brains_turn_it_cannot_read_starts_as_one_handed_none_and_its_start_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    restarting = Restarting(lambda _run: False, QuitKey())
    restarting_on_fakes(monkeypatch, door_open, restarting.loaded)
    # Shared memory a run before wrote, holding no handover of the brain's turn.
    descriptor = sharedmemory.write(SYSTEM, b"no handover")
    assert (
        main_on_fakes(
            ["--home", str(home.root), "run", *arguments(Handover(None, "off", descriptor))],
            clock=SYSTEM,
            indicators=FakeIndicators(),
        )
        == 0
    )
    assert restarting.handed == [Handing(None, 0)]
    [started] = told(home, "hands.start")
    assert started["brain_handover"] == "unreadable"
    assert "no line of JSON" in str(started["brain_handover_why"])
    # Taken at the door, and closed there.
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(descriptor.number)


def test_a_brains_turn_handed_to_a_start_that_is_no_restart_or_on_stdio_is_refused_as_the_command_line_is_parsed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for given, refused in (
        (("--brain-handover=7",), "--brain-handover is a restart's"),
        (
            ("--restarted", "42", "--brain-handover=2"),
            "argument --brain-handover: '2' is no descriptor shared memory crosses an exec by",
        ),
    ):
        with pytest.raises(SystemExit) as exited:
            main_on_fakes(["--home", str(tmp_path), "run", *given], clock=SYSTEM)
        assert exited.value.code == 2
        assert refused in capsys.readouterr().err


def test_a_listening_mode_given_to_a_start_that_is_no_restart_is_refused_as_the_command_line_is_parsed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for given, refused in (
        (("--listening-mode=conversation",), "--listening-mode is a restart's"),
        (
            ("--restarted", "42", "--listening-mode=loud"),
            "argument --listening-mode: hands listens in off, wake word, conversation, not 'loud'",
        ),
    ):
        with pytest.raises(SystemExit) as exited:
            main_on_fakes(["--home", str(tmp_path), "run", *given], clock=SYSTEM)
        assert exited.value.code == 2
        assert refused in capsys.readouterr().err


@pytest.mark.parametrize("given", ["0", "-1", "99999999", "the indicator"])
def test_a_restart_naming_no_pid_an_indicator_could_have_is_refused_as_the_command_line_is_parsed(
    given: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 0 and -1 would signal a whole group of processes, the run's own among them, as the indicator is retired.
    with pytest.raises(SystemExit) as exited:
        main_on_fakes(["--home", str(tmp_path), "run", "--restarted", given], clock=SYSTEM)
    assert exited.value.code == 2
    assert f"argument --restarted: {given!r} is not a process id" in capsys.readouterr().err


def test_a_restart_that_names_no_listening_mode_comes_back_with_listening_off_as_one_exec_d_by_a_hands_from_before_it_was_carried() -> (
    None
):
    # The first restart onto this hands is exec'd by the one before it, which passed no listening mode: neither refused,
    # which would leave hands down, nor taken for a listening mode given, since its start says listening_mode_flag None.
    assert handed_over(never_refused, parse_pid(42), None, None) == Handover(parse_pid(42), "off", None)
    assert handed_over(never_refused, None, None, None) is None


def never_refused(message: str) -> NoReturn:
    raise AssertionError(f"refused: {message}")


async def test_an_edit_to_the_files_model_is_no_edit_while_a_model_flag_outranks_it_and_one_to_anything_else_is(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    laid_out(home)
    home.config.write_text('[llm]\nbackend = "claude"\n')
    recorded: list[Entry] = []
    running = config.load(home, "claude-opus-5-5")
    async with _watch_edits(home, recorded, running) as poll:
        home.config.write_text('[llm]\nbackend = "claude"\nmodel = "claude-fable-5-1"\n')
        assert await poll() is None
        assert await poll() is None
        # Nor is one to a model hands does not offer: outranked, it is never read, so nothing is refused.
        home.config.write_text('[llm]\nbackend = "claude"\nmodel = "opus"\n')
        assert await poll() is None
        assert await poll() is None
        home.config.write_text('[llm]\nbackend = "claude"\nmodel = "claude-fable-5-1"\n[talk]\npersonality = "Dry."\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert recorded == []


@pytest.mark.outside
def test_a_brain_with_no_login_stops_the_run_before_the_voice_loads_naming_the_command(
    monkeypatch: pytest.MonkeyPatch, fake_claude: Path
) -> None:
    monkeypatch.setenv("LOGGED_IN", "0")
    with pytest.raises(Rejected, match="`hands login` gives it one"):
        backend(
            spawned_on(SYSTEM),
            Claude(),
            HOME,
            os.environ,
            Runnable(PinnedClaude(fake_claude, pinned.PIN.version), None),
        )


def _starting(tmp_path: Path) -> tuple[Home, Sessions, heartbeat.Heart, run.VoiceConfig]:
    heart = heartbeat.Heart(
        tmp_path / "status.json",
        pid=4242,
        started_at=datetime.now(UTC),
        period=timedelta(seconds=0.01),
        kick_watchdog=lambda: None,
        clock=SYSTEM,
    )
    sessions = new_sessions(clock=SYSTEM)
    config = run.VoiceConfig(
        llm=ClaudeCodeBackend(
            model="claude-sonnet-5-5",
            config_dir=tmp_path / "brain",
            account=Account("claude.ai", "brain@example.com"),
            brain=Runnable(PinnedClaude(pinned.PIN.claude(tmp_path / "brain"), pinned.PIN.version), None),
        ),
        voice=voicechoice.DEFAULT,
        personality="Dry and wry.",
        wake=Word("Hey Computer", Path("/wake/hey_computer.onnx")),
        devices=Choices(Named("MacBook Pro Microphone"), Auto()),
    )
    return Home(tmp_path), sessions, heart, config


async def test_the_start_beats_while_the_configuration_is_read(tmp_path: Path) -> None:
    # A login check answered slowly is a start that is waiting, never one that looks stuck.
    home, sessions, heart, config = _starting(tmp_path)
    answered = threading.Event()

    def prompted(_checked: preflight.Preflight) -> run.Configured:
        answered.wait()
        return run.Configured(config, run.Settings(b"", Config(collector="http://otel.example:4318")))

    run_start = Start(restarted=False, clock=SYSTEM)
    # A collector already failing while hands starts is said by the start's beats, as it is once hands runs.
    exporting_down = heartbeat.Degradation(
        "export", "can't export traces", "the collector has not taken all of its traces"
    )
    starting = asyncio.create_task(
        start(
            lambda: run.configured(
                prompted, lambda _: None, processes(), home, LAID_OUT, UNMANAGED, {}, sessions, run_start, caught_up()
            ),
            heart,
            sessions.live_count,
            lambda: (exporting_down,),
            Stop(),
            SYSTEM,
        )
    )
    # The prompt is answered only once the start has said "starting" three times while it waited.
    beats: set[datetime] = set()
    while len(beats) < 3:
        status = heartbeat.read(heart.path)
        if status is not None and status.lifecycle == "starting":
            assert isinstance(status.writer, heartbeat.Run)
            assert status.writer.degraded == (exporting_down,)
            beats.add(status.written_at)
        await asyncio.sleep(0.005)
    answered.set()
    read = await starting
    assert read is not None
    assert read.voice == config
    # The start's event says which file the settings came from, the collector they name, which server and
    # model the run reaches and on what account, the voice it speaks in, the personality it comes across in, and the
    # wake word it listens for, with the model of the user's own it is heard with, and the devices config.toml chooses.
    recorded: list[Entry] = []
    run_start.ended(recorded.append, None)
    [event] = recorded
    assert isinstance(event, WideEvent)
    assert (event.event, event.outcome) == ("hands.start", "ok")
    # How big hands was as its start ended.
    assert isinstance(event.facts["footprint_mb"], float)
    assert event.facts["footprint_mb"] > 0
    chosen = {
        name: event.facts[name]
        for name in (
            "settings",
            "collector",
            "backend",
            "model",
            "account",
            "voice",
            "personality",
            "wake_word",
            "wake_word_model",
            "input_device",
            "output_device",
        )
    }
    assert chosen == {
        "settings": home.config,
        "collector": "http://otel.example:4318",
        "backend": "ClaudeCodeBackend",
        "model": "claude-sonnet-5-5",
        "account": "claude.ai",
        "voice": voicechoice.DEFAULT,
        "personality": "Dry and wry.",
        "wake_word": "Hey Computer",
        "wake_word_model": "/wake/hey_computer.onnx",
        "input_device": Named("MacBook Pro Microphone"),
        "output_device": Auto(),
    }


async def test_a_stop_during_the_configuration_read_ends_the_start(tmp_path: Path) -> None:
    home, sessions, heart, _config = _starting(tmp_path)
    never = threading.Event()

    def prompted(_checked: preflight.Preflight) -> run.Configured:
        never.wait()
        raise AssertionError("the prompt was never answered")

    stop = Stop()
    stop.tell(QuitKey())
    assert (
        await start(
            lambda: run.configured(
                prompted,
                lambda _: None,
                processes(),
                home,
                LAID_OUT,
                UNMANAGED,
                {},
                sessions,
                Start(restarted=False, clock=SYSTEM),
                caught_up(),
            ),
            heart,
            sessions.live_count,
            lambda: (),
            stop,
            SYSTEM,
        )
        is None
    )
    never.set()


def test_a_refused_configuration_stops_the_start(tmp_path: Path) -> None:
    # Run as the CLI runs it, so only asyncio.run's caller sees it.
    home, sessions, heart, _config = _starting(tmp_path)

    def refused(_checked: preflight.Preflight) -> run.Configured:
        raise CannotStart("no key")

    surveyed: list[run.Configured | CannotStart] = []
    with pytest.raises(CannotStart, match="no key"):
        asyncio.run(
            start(
                lambda: run.configured(
                    refused,
                    surveyed.append,
                    processes(),
                    home,
                    LAID_OUT,
                    UNMANAGED,
                    {},
                    sessions,
                    Start(restarted=False, clock=SYSTEM),
                    caught_up(),
                ),
                heart,
                sessions.live_count,
                lambda: (),
                Stop(),
                SYSTEM,
            )
        )
    # Every other step is still said: the readiness check is given the refusal, as the backend's step.
    [refusal] = surveyed
    assert isinstance(refusal, CannotStart)
    assert str(refusal) == "no key"


def test_a_restart_lists_its_running_sessions_before_the_configuration_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, sessions, heart, config = _starting(tmp_path)
    order: list[str] = []

    async def swept(*_: object) -> None:
        order.append("sweep")

    def configure(_checked: preflight.Preflight) -> run.Configured:
        order.append("configure")
        return run.Configured(config, run.Settings(b"", Config()))

    monkeypatch.setattr(run, "sweep", swept)
    asyncio.run(
        start(
            lambda: run.configured(
                configure,
                lambda _: order.append("survey"),
                processes(),
                home,
                LAID_OUT,
                UNMANAGED,
                {},
                sessions,
                Start(restarted=False, clock=SYSTEM),
                caught_up(),
            ),
            heart,
            sessions.live_count,
            lambda: (),
            Stop(),
            SYSTEM,
        )
    )
    assert order == ["sweep", "configure", "survey"]


@pytest.mark.outside
async def test_a_start_says_where_the_run_listens_as_it_serves_each(monkeypatch: pytest.MonkeyPatch) -> None:
    # A unix socket path is capped near 104 bytes on macOS, so not under pytest's long tmp_path.
    root = Path(tempfile.mkdtemp(prefix="hands-"))
    home = Home(root)
    # The system picks the hosts' port, so a hands running on this machine keeps its own.
    monkeypatch.setattr(Home, "hub_port", 0)
    heart = heartbeat.Heart(
        root / "status.json",
        pid=4242,
        started_at=datetime.now(UTC),
        period=timedelta(seconds=0.01),
        kick_watchdog=lambda: None,
        clock=SYSTEM,
    )

    def refused(_checked: preflight.Preflight) -> run.Configured:
        raise CannotStart("no key")

    async def unstarted(
        _launch: process.Launch, _session: BrainSession, _clock: Clock, _record: audit.Record
    ) -> process.BrainUp:
        raise AssertionError("a run refused at its settings started its brain")

    run_start = Start(restarted=False, clock=SYSTEM)
    recorded: list[Entry] = []
    modes = ListeningModes("off")
    try:
        with pytest.raises(CannotStart, match="no key"), run_start.ending(recorded.append):
            await run.run(
                refused,
                lambda _: None,
                processes(),
                SpawnedChildren(SYSTEM, recorded.append),
                FakeTerminals(),
                FakeFritters(),
                FakeScreen(FrontUnread("no screen in tests")),
                unstarted,
                home,
                heart,
                recorded.append,
                lambda: (),
                Stop(),
                False,
                {},
                LAID_OUT,
                UNMANAGED,
                run_start,
                config.OwnModel(home, LAID_OUT, UNMANAGED, {}, _NO_FILE),
                modes,
                modes,
                Carried(None).newest,
            )
    finally:
        shutil.rmtree(root)
    # Refused at its settings, after every server was up: the start says where each listened.
    [event] = [entry for entry in recorded if isinstance(entry, WideEvent) and entry.event == "hands.start"]
    proxy = event.facts["proxy"]
    assert (event.outcome, event.facts["spool"], event.facts["upstream"]) == ("failed", home.spool, UPSTREAM)
    assert isinstance(proxy, str)
    assert re.fullmatch(r"http://127\.0\.0\.1:[1-9]\d*", proxy)
    # The port the hosts' server was bound on, not the 0 it was asked for, on every address family the machine has, each
    # its own.
    hosts = event.facts["hosts"]
    assert isinstance(hosts, tuple)
    assert "0.0.0.0" in {str(each).rsplit(":", 1)[0] for each in hosts}
    assert all(re.fullmatch(r"(0\.0\.0\.0|\[::\]):[1-9]\d*", str(each)) for each in hosts)


def test_a_start_refused_says_why_in_the_audit_log_and_in_hands_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Started from a launcher whose terminal nobody watches, the reason is still on record: the run's first read of its
    # configuration, through the CLI's start, refusing a setting left in the environment.
    from hands.voice import eventtap

    home = Home(tmp_path)
    laid_out(home)
    monkeypatch.setattr(eventtap, "granted", lambda: True)

    # The brain is logged in, so the setting is the one refusal: the login is asked beside every refusal of the start.
    def logged_in(*_: object) -> Account:
        return Account("claude.ai", "brain@example.com")

    monkeypatch.setattr(process, "logged_in", logged_in)
    # Exported in the process, so the refusal is of what `main` hands down to the run, not of an environment the test makes up.
    monkeypatch.setenv("HANDS_LLM", "claude")

    def loaded(
        clock: Clock,
        parties: cli.Parties,
        home: Home,
        pin: pinned.Pin,
        environment: Mapping[str, str],
        settings: config.Settings,
        heart: heartbeat.Heart,
        record: audit.Record,
        _degraded: Callable[[], tuple[heartbeat.Degradation, ...]],
        _after_crash: bool,
        run_start: Start,
        _listening: Listening,
        _driving: Driving,
        _carried: Carried,
    ) -> cli.Run:
        sessions = new_sessions(clock=SYSTEM, record=record)

        async def refused(stop: Stop) -> Ended:
            configure = partial(run.configured_from, parties.children_on(clock, record), home, settings)
            await start(
                lambda: run.configured(
                    configure,
                    lambda _: None,
                    parties.processes,
                    home,
                    pin,
                    UNMANAGED,
                    environment,
                    sessions,
                    run_start,
                    caught_up(),
                ),
                heart,
                sessions.live_count,
                lambda: (),
                stop,
                clock,
            )
            raise AssertionError("a start with HANDS_LLM set went on")

        return refused

    monkeypatch.setattr(cli, "loaded", loaded)
    assert main_on_fakes(["--home", str(home.root), "run"], clock=SYSTEM, pin=LAID_OUT) == 1
    reason = f"HANDS_LLM set, and hands reads no setting from the environment: unset HANDS_LLM, and put the setting in {home.config}; then run hands again"
    assert capsys.readouterr().err == f"hands: {reason}\n"
    # The start's one event is failed with the reason, and says which run it was.
    [refused] = [line for line in map(json.loads, audit.tail(home.audit, 100)[0]) if line.get("event") == "hands.start"]
    assert (refused["level"], refused["outcome"], refused["error"]) == ("error", "failed", f"CannotStart: {reason}")
    assert (refused["facts"]["pid"], refused["facts"]["restarted"], refused["facts"]["after_crash"]) == (
        os.getpid(),
        False,
        False,
    )
    assert main_on_fakes(["--home", str(home.root), "status"], clock=SYSTEM) == 1
    assert capsys.readouterr().out == f"hands refused to start 0s ago: {reason}\n"


def test_a_start_refused_as_a_task_fails_is_still_said_and_the_failure_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hands.voice import eventtap

    home = Home(tmp_path)
    monkeypatch.setattr(eventtap, "granted", lambda: True)

    def loaded(*_: object) -> cli.Run:
        async def refused(stop: Stop) -> Ended:
            stop.tell(Failing("the namer", OSError("the disk is gone")))
            raise CannotStart("no key")

        return refused

    monkeypatch.setattr(cli, "loaded", loaded)
    with pytest.RaisesGroup(pytest.RaisesExc(OSError, match="the disk is gone")):
        main_on_fakes(["--home", str(home.root), "run"], clock=SYSTEM)
    assert capsys.readouterr().err == "hands: no key\n"
    assert main_on_fakes(["--home", str(home.root), "status"], clock=SYSTEM) == 1
    assert capsys.readouterr().out == "hands refused to start 0s ago: no key\n"


def test_a_start_that_fails_before_its_launch_is_still_one_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Past the door, before the run's launch: the indicator cannot be started.
    from hands.voice import eventtap

    home = Home(tmp_path)
    monkeypatch.setattr(eventtap, "granted", lambda: True)

    with pytest.raises(OSError, match="no indicator"):
        main_on_fakes(
            ["--home", str(home.root), "run"], clock=SYSTEM, indicators=FakeIndicators(OSError("no indicator"))
        )
    [failed] = [line for line in map(json.loads, audit.tail(home.audit, 100)[0]) if line.get("event") == "hands.start"]
    assert (failed["outcome"], failed["error"]) == ("failed", "OSError: no indicator")


@pytest.mark.outside
def test_a_settings_file_it_cannot_read_refuses_the_start_at_the_door_and_a_restarts_in_its_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Before its first heartbeat a run holds none: the one there, here a crash's, is left for the next run to read.
    from hands.voice import eventtap

    home = Home(tmp_path)
    home.config.write_text('[llm]\nbackend = "nonesuch"\n')
    monkeypatch.setattr(eventtap, "granted", lambda: True)
    # The crashed run's pid, which no process holds now.
    gone, table = 4343, processes()
    crashed = heartbeat.Heart(
        home.status, gone, datetime.now(UTC), heartbeat.HEARTBEAT, kick_watchdog=lambda: None, clock=SYSTEM
    )
    crashed.beat("running", None, 0, listening=False, degraded=())
    assert main_on_fakes(["--home", str(home.root), "run"], clock=SYSTEM, processes=table) == 1
    reason = capsys.readouterr().err.removeprefix("hands: ").rstrip("\n")
    assert str(home.config) in reason
    # Refused at the door, before the settings name a collector: the hold's event and the start's are on the log alone.
    assert [(line["event"], line["error"]) for line in map(json.loads, audit.tail(home.audit, 10)[0])] == [
        ("hands.hold", None),
        ("hands.start", f"CannotStart: {reason}"),
    ]
    assert cli.crashed_before(SYSTEM, table, home)
    # A restart's run holds the heartbeat from the outset, the run before it having beat starting under its pid.
    assert (
        main_on_fakes(["--home", str(home.root), "run", "--restarted", str(FIRST)], clock=SYSTEM, processes=table) == 1
    )
    capsys.readouterr()
    assert main_on_fakes(["--home", str(home.root), "status"], clock=SYSTEM, processes=table) == 1
    assert capsys.readouterr().out == f"hands refused to start 0s ago: {reason}\n"


@pytest.mark.outside
def test_the_voice_is_charles_until_one_is_chosen_and_the_chosen_one_after_a_restart(
    fake_claude: Path, tmp_path: Path
) -> None:
    """Charles by the name the installed pocket_tts resolves itself, until the user chooses another, which the next run
    is built in.

    A voice state is a cache computed by one network and noise under another, and the loader does not check; so the
    default is a catalogue name, which the package maps to the state primed by the weights it loads. The membership
    check here is the one get_state_for_audio_prompt makes, so a dependency bump that drops the name fails in its commit.
    """
    from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES

    logged_in = shell_without_hands_settings()
    home = Home(tmp_path / ".hands")
    onboard(home.brain)
    brain = pin(home.brain, fake_claude)
    assert (
        run.configured_from(
            spawned_on(SYSTEM), home, config.load(home), preflight.preflight(home, brain, UNMANAGED, logged_in)
        ).voice.voice
        == "charles"
    )
    assert "charles" in _ORIGINS_OF_PREDEFINED_VOICES
    voicechoice.keep(home, voicechoice.parse_voice("Bill Boerst"))
    assert (
        run.configured_from(
            spawned_on(SYSTEM), home, config.load(home), preflight.preflight(home, brain, UNMANAGED, logged_in)
        ).voice.voice
        == "bill_boerst"
    )
    # A kept name the installed pocket_tts no longer has stops the start, naming the file to fix.
    home.voice.write_text("zed\n")
    with pytest.raises(CannotStart, match=f"{home.voice} says 'zed'"):
        run.configured_from(
            spawned_on(SYSTEM), home, config.load(home), preflight.preflight(home, brain, UNMANAGED, logged_in)
        )
    # One it cannot read stops it the same way, naming the file.
    home.voice.unlink()
    home.voice.mkdir()
    with pytest.raises(CannotStart, match=str(home.voice)):
        run.configured_from(
            spawned_on(SYSTEM), home, config.load(home), preflight.preflight(home, brain, UNMANAGED, logged_in)
        )


# The settings of a run started with no file: every default.
_NO_FILE = config.Settings(None, Config())


@asynccontextmanager
async def _watch_edits(
    home: Home, recorded: list[Entry], running: config.Settings | None = None
) -> AsyncGenerator[Callable[[], Awaitable[SettingsEdited | None]]]:
    clock = VirtualClock()
    period = config.EDIT_SECONDS
    running = config.load(home) if running is None else running

    async def watch() -> SettingsEdited:
        return await config.edited(home, LAID_OUT, UNMANAGED, {}, recorded.append, running, clock)

    watching = asyncio.create_task(watch())

    async def settled() -> SettingsEdited | None:
        # The next sleep starts after the current poll's read, any off-loop preflight, and refusal recording.
        sleeping = clock.sleeping(clock.at + period)
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def resume(_finished: object) -> None:
            if not ready.done():
                ready.set_result(None)

        sleeping.add_done_callback(resume)
        watching.add_done_callback(resume)
        try:
            await ready
        finally:
            _ = sleeping.cancel()
            _ = watching.remove_done_callback(resume)
        return watching.result() if watching.done() else None

    async def poll() -> SettingsEdited | None:
        clock.advance(period)
        return await settled()

    try:
        assert await settled() is None
        yield poll
    finally:
        _ = watching.cancel()
        with suppress(asyncio.CancelledError):
            _ = await watching


async def test_an_edit_that_parses_is_heard_and_said(tmp_path: Path) -> None:
    home = Home(tmp_path)
    laid_out(home)
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert recorded == []


async def test_a_file_saved_unchanged_is_no_edit(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() is None
    assert recorded == []


async def test_an_edit_that_does_not_parse_is_said_and_outlived_until_one_that_does(tmp_path: Path) -> None:
    home = Home(tmp_path)
    laid_out(home)
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nbackend = "local"\n')
        assert await poll() is None
        assert await poll() is None
        assert recorded == [
            SettingsEdited(
                path=str(home.config),
                refused=f"{home.config}: [llm] backend 'local' is not one hands runs on: it runs on claude, the brain, a Claude Code of its own, never on a model API reached with a key",
            )
        ]
        assert audit.level(recorded[0]) == "error"
        home.config.write_text('[llm]\nmodel = "claude-fable-5-1"\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert len(recorded) == 1


async def test_settings_removed_are_an_edit_back_to_the_defaults(tmp_path: Path) -> None:
    home = Home(tmp_path)
    laid_out(home)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.unlink()
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert recorded == []


async def test_an_edit_undone_back_to_the_settings_the_run_is_on_is_no_edit(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nbackend = "local"\n')
        assert await poll() is None
        assert await poll() is None
        assert len(recorded) == 1
        home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() is None
    assert [type(entry) for entry in recorded] == [SettingsEdited]
    assert audit.level(recorded[0]) == "error"


async def test_a_file_that_cannot_be_read_is_a_refused_edit_and_outlived(tmp_path: Path) -> None:
    home = Home(tmp_path)
    laid_out(home)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.unlink()
        home.config.mkdir()
        assert await poll() is None
        assert await poll() is None
        assert recorded == [
            SettingsEdited(
                path=str(home.config),
                refused=f"{home.config} could not be read: [Errno 21] Is a directory: '{home.config}'",
            )
        ]
        home.config.rmdir()
        home.config.write_text('[llm]\nmodel = "claude-fable-5-1"\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)


async def test_a_save_written_in_two_steps_is_weighed_once_whole(tmp_path: Path) -> None:
    home = Home(tmp_path)
    laid_out(home)
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nbackend = "cla')
        assert await poll() is None
        home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert recorded == []


async def test_a_comment_added_is_no_edit(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('# opus for now\n[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() is None
    assert recorded == []


async def test_a_sample_line_edited_is_no_edit_since_it_is_read_where_it_is_said(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded) as poll:
        config.SampleLines(home, config.load(home)).keep(voicechoice.Voice("mary"), "Mary here.")
        assert await poll() is None
        assert await poll() is None
    assert recorded == []
    assert config.SampleLines(home, config.load(home)).read() == {voicechoice.Voice("mary"): "Mary here."}


def test_a_sample_line_kept_is_an_edit_to_the_file_that_keeps_every_other_line_as_written(tmp_path: Path) -> None:
    home = Home(tmp_path)
    written = (
        '# hands, by hand\n[llm]\nmodel = "claude-opus-5-5"  # for now\n\n[sample_lines]\nalba = "Alba here."  # hers\n'
    )
    home.config.write_text(written)
    lines = config.SampleLines(home, config.load(home))
    alba, library = voicechoice.Voice("alba"), voicechoice.LibraryVoice("vctk/p225_023_enhanced")
    lines.keep(library, "  From the library.  ")
    assert home.config.read_text() == written + '"vctk/p225_023_enhanced" = "From the library."\n'
    lines.keep(alba, "Alba, again.")
    assert lines.read() == {alba: "Alba, again.", library: "From the library."}
    assert home.config.read_text().startswith(
        '# hands, by hand\n[llm]\nmodel = "claude-opus-5-5"  # for now\n\n[sample_lines]\nalba = "Alba, again."'
    )
    lines.keep(alba, "")
    lines.keep(library, " ")
    # The last line taken out takes its table with it: the file is the user's as it was before any line.
    assert home.config.read_text() == '# hands, by hand\n[llm]\nmodel = "claude-opus-5-5"  # for now\n\n'
    assert lines.read() == {}


def test_sample_lines_are_none_with_no_file_and_one_that_is_not_text_refuses_the_file() -> None:
    assert config.parse('[sample_lines]\nmary = "Mary here."\n') == Config()
    with pytest.raises(Rejected, match=r"\[sample_lines\] mary should be a non-empty string"):
        config.parse("[sample_lines]\nmary = 3\n")
    with pytest.raises(Rejected, match="sample_lines should be a table"):
        config.parse('sample_lines = "Mary here."\n')


def test_a_sample_line_key_that_names_no_voice_refuses_the_file_naming_the_key_and_so_does_one_voice_named_twice() -> (
    None
):
    with pytest.raises(Rejected, match=r"\[sample_lines\] hands has no voice called 'Zed!'"):
        config.parse('[sample_lines]\nmary = "Mary here."\n"Zed!" = "Who?"\n')
    with pytest.raises(
        Rejected, match=r"\[sample_lines\] names one voice twice, spelled two ways: 'bill_boerst' and 'Bill Boerst'"
    ):
        config.parse('[sample_lines]\nbill_boerst = "One."\n"Bill Boerst" = "Two."\n')


def test_a_line_kept_for_a_voice_replaces_the_line_the_file_keeps_for_it_under_whatever_spelling_it_holds(
    tmp_path: Path,
) -> None:
    home = Home(tmp_path)
    bill = voicechoice.Voice("bill_boerst")
    home.config.write_text('[sample_lines]\n"Bill Boerst" = "Hand-written."\nalba = "Alba here."\n')
    lines = config.SampleLines(home, config.load(home))
    assert lines.keep(bill, "Saved from the page.") == voicechoice.SampleLine("Bill Boerst", "Saved from the page.")
    assert home.config.read_text() == '[sample_lines]\n"Bill Boerst" = "Saved from the page."\nalba = "Alba here."\n'
    assert lines.read() == {bill: "Saved from the page.", voicechoice.Voice("alba"): "Alba here."}
    # A blank line takes the line out from under that spelling too, so no key is left for the voice.
    assert lines.keep(bill, "") == voicechoice.SampleLine("Bill Boerst", "")
    assert home.config.read_text() == '[sample_lines]\nalba = "Alba here."\n'


def test_a_line_is_never_kept_under_a_key_a_start_would_refuse(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[sample_lines]\nalba = "Alba here."\n')
    # A voice no crossing made: the file is read back as a start reads it before it is written.
    with pytest.raises(Rejected, match=r"\[sample_lines\] hands has no voice called 'Zed!'"):
        config.SampleLines(home, config.load(home)).keep(voicechoice.Voice("Zed!"), "Who?")
    assert home.config.read_text() == '[sample_lines]\nalba = "Alba here."\n'


def test_a_sample_line_is_never_kept_in_a_file_a_start_would_refuse(tmp_path: Path) -> None:
    home = Home(tmp_path)
    home.config.write_text('[llm]\nmodel = "gpt-9"\n')
    with pytest.raises(Rejected, match="not 'gpt-9'"):
        config.SampleLines(home, _NO_FILE).keep(voicechoice.Voice("mary"), "Mary here.")
    assert home.config.read_text() == '[llm]\nmodel = "gpt-9"\n'
    # A start on --model never reads the file's model, so a line is kept in a file whose model only it outranks.
    config.SampleLines(home, config.load(home, "claude-opus-5-5")).keep(voicechoice.Voice("mary"), "Mary here.")
    assert config.SampleLines(home, _NO_FILE).read() == {voicechoice.Voice("mary"): "Mary here."}
    assert config.SampleLines(Home(tmp_path / "none"), _NO_FILE).read() == {}


async def test_an_edit_saved_over_while_it_is_weighed_is_not_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    laid_out(home)
    recorded: list[Entry] = []
    weighed: list[bytes] = []

    def overwritten(
        weighing: Home, pin: pinned.Pin, machine: configdir.Machine, environment: Mapping[str, str]
    ) -> preflight.Preflight:
        weighed.append(weighing.config.read_bytes())
        # The first edit is saved over with a typo while the home is weighed for it.
        if weighed == [b'[llm]\nmodel = "claude-opus-5-5"\n']:
            home.config.write_text('[llm]\nbackend = "claud"\n')
        return preflight.preflight(weighing, pin, machine, environment)

    monkeypatch.setattr(config, "preflight", overwritten)
    async with _watch_edits(home, recorded) as poll:
        home.config.write_text('[llm]\nmodel = "claude-opus-5-5"\n')
        assert await poll() is None
        assert await poll() is None
        # Had the edit saved over been taken, the watch would have ended on it before ever weighing the typo.
        assert await poll() is None
        assert await poll() is None
        assert [type(entry) for entry in recorded] == [SettingsEdited]
        assert "'claud'" in str(recorded[0])
        # And it is still watching: the next edit is the one it takes.
        home.config.write_text('[llm]\nmodel = "claude-fable-5-1"\n')
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)


async def test_an_edit_saved_over_while_weighed_and_back_again_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    laid_out(home)
    edit, other = b'[llm]\nmodel = "claude-opus-5-5"\n', b'[llm]\nmodel = "claude-fable-5-1"\n'
    # Seen, settled, saved over as its backend is checked, and back before the next poll.
    reads = iter([edit, edit, other, edit, edit])

    def held(_home: Home) -> bytes | None:
        return next(reads)

    monkeypatch.setattr(config, "_held", held)
    recorded: list[Entry] = []
    async with _watch_edits(home, recorded, _NO_FILE) as poll:
        assert await poll() is None
        assert await poll() is None
        assert await poll() == SettingsEdited(path=str(home.config), refused=None)
    assert recorded == []
