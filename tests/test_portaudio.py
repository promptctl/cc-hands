"""`hands devices`: it prints the names hands matches a configured device by, and the system's default among them."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import pytest

from hands.daemon import cli, desktop, exits
from hands.sessions.home import Home
from hands.sessions.wide import WideEvent, begun, unit
from hands.virtualclock import VirtualClock
from hands.voice.portaudio import Listed, Lists, default_input, default_output, device_index, listing

CURLY = "Studio’s AirPods"  # macOS spells the apostrophe in a device's name curly; a typed one is straight


@pytest.fixture(autouse=True)
def command_unit() -> Iterator[None]:
    """The unit of work a command runs inside, which the devices listed land on."""
    with unit("hands.command", lambda _event: None, begun(VirtualClock())):
        yield


def device(name: str, inputs: int, outputs: int) -> dict[str, object]:
    return {"name": name, "maxInputChannels": inputs, "maxOutputChannels": outputs}


class Listing:
    """PortAudio listing `devices`, with the system default input and output devices among them: None where it has none."""

    def __init__(self, devices: list[dict[str, object]], default_input: str | None, default_output: str | None) -> None:
        self.devices = devices
        self.default_input = default_input
        self.default_output = default_output
        self.ended = False

    def get_device_count(self) -> int:
        return len(self.devices)

    def get_device_info_by_index(self, device_index: int) -> object:
        return self.devices[device_index]

    def get_default_input_device_info(self) -> object:
        if self.default_input is None:
            raise OSError("No Default Input Device Available")
        return {"name": self.default_input}

    def get_default_output_device_info(self) -> object:
        if self.default_output is None:
            raise OSError("No Default Output Device Available")
        return {"name": self.default_output}

    def terminate(self) -> None:
        self.ended = True


MAC = [
    device("MacBook Pro Microphone", 1, 0),
    device("MacBook Pro Speakers", 0, 2),
    device(CURLY, 1, 2),
    device("Aggregate Device", 0, 0),
]


@pytest.mark.parametrize("issue", ["none", "driver", "encoding"])
def test_setup_only_shows_device_names_to_the_person_at_the_mac(tmp_path: Path, issue: str) -> None:
    class Driver(Listing):
        @override
        def get_default_input_device_info(self) -> object:
            if issue == "driver":
                raise OSError(f"Cannot access {CURLY}")
            if issue == "encoding":
                return {"name": b"Private headset\xff"}
            return super().get_default_input_device_info()

    mac = Driver(MAC, default_input=CURLY, default_output=None)
    recorded: list[WideEvent] = []
    report = desktop.setup(Home(tmp_path), VirtualClock(), lambda: mac, recorded.append)
    assert mac.ended
    [event] = recorded
    assert (event.event, event.facts["command"]) == ("hands.command", "setup")
    assert CURLY not in str(event)
    assert "Private headset" not in str(event)
    if issue == "none":
        assert isinstance(report, str)
        assert CURLY in report
        assert (event.facts["has_input"], event.facts["has_output"], event.facts["exit_code"]) == (True, False, 0)
    else:
        assert isinstance(report, exits.Failed)
        assert (CURLY if issue == "driver" else "readable name") in report.why
        assert (event.outcome, event.facts["exit_code"]) == ("failed", 1)


def test_each_side_lists_the_devices_that_carry_sound_that_way_and_marks_the_default() -> None:
    mac = Listing(MAC, default_input=CURLY, default_output="MacBook Pro Speakers")
    assert listing(mac, "maxInputChannels", default_input(mac)) == (
        Listed("MacBook Pro Microphone", False),
        Listed(CURLY, True),
    )
    assert listing(mac, "maxOutputChannels", default_output(mac)) == (
        Listed("MacBook Pro Speakers", True),
        Listed(CURLY, False),
    )


def test_every_name_listed_is_a_name_the_opener_finds_whatever_its_characters() -> None:
    mac = Listing(MAC, default_input=None, default_output=None)
    for channels in ("maxInputChannels", "maxOutputChannels"):
        for listed in listing(mac, channels, None):
            assert device_index(mac, listed.name, channels) is not None
    # The straight apostrophe a user types is no device: the opener would say it is missing.
    assert device_index(mac, "Studio's AirPods", "maxInputChannels") is None


def test_a_mac_with_no_default_marks_none_and_a_device_without_a_name_is_not_listed() -> None:
    bare = Listing(
        [{"maxInputChannels": 1, "maxOutputChannels": 1}, device("Studio Display Microphone", 1, 0)],
        default_input=None,
        default_output=None,
    )
    assert listing(bare, "maxInputChannels", default_input(bare)) == (Listed("Studio Display Microphone", False),)


def test_devices_prints_what_can_be_heard_on_then_what_can_be_played_on(capsys: pytest.CaptureFixture[str]) -> None:
    mac = Listing(MAC, default_input=CURLY, default_output="MacBook Pro Speakers")
    assert cli.list_devices(lambda: mac) == 0
    assert capsys.readouterr().out == (
        f"To hear on:\n  MacBook Pro Microphone\n  {CURLY} (default)\nTo play on:\n  MacBook Pro Speakers (default)\n  {CURLY}\n"
    )
    assert mac.ended


def test_a_side_with_no_device_prints_none(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        cli.list_devices(lambda: Listing([device("Speakers", 0, 2)], default_input=None, default_output="Speakers"))
        == 0
    )
    assert capsys.readouterr().out == "To hear on:\n  none\nTo play on:\n  Speakers (default)\n"


def test_devices_fails_naming_the_install_when_portaudio_cannot_be_loaded(capsys: pytest.CaptureFixture[str]) -> None:
    def unloadable() -> Lists:
        raise ImportError("dlopen: libportaudio.2.dylib not found")

    ended = cli.list_devices(unloadable)
    assert isinstance(ended, exits.Failed)
    assert ended.code == 1
    assert "brew install portaudio" in capsys.readouterr().err


def test_only_portaudios_own_no_default_reads_as_none_whichever_side() -> None:
    bare = Listing([], default_input=None, default_output=None)
    assert default_input(bare) is None
    assert default_output(bare) is None
    refusing = cast(
        Lists,
        SimpleNamespace(
            get_default_input_device_info=lambda: (_ for _ in ()).throw(OSError(-9999, "Unanticipated host error")),
            get_default_output_device_info=lambda: (_ for _ in ()).throw(OSError(-9999, "Unanticipated host error")),
        ),
    )
    for asked in (default_input, default_output):
        with pytest.raises(OSError, match="host error"):
            asked(refusing)


def test_two_devices_of_one_name_list_once_since_a_name_opens_the_first() -> None:
    twins = Listing(
        [device("USB Headset", 1, 2), device("USB Headset", 1, 2)], default_input="USB Headset", default_output=None
    )
    assert listing(twins, "maxInputChannels", default_input(twins)) == (Listed("USB Headset", True),)


def test_devices_fails_without_a_traceback_when_portaudio_loads_but_will_not_start(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def would_not_start() -> Lists:
        raise OSError(-9999, "Unanticipated host error")

    ended = cli.list_devices(would_not_start)
    assert isinstance(ended, exits.Failed)
    assert ended.code == 1
    assert "host error" in capsys.readouterr().err


def test_portaudio_is_ended_even_when_it_cannot_say_its_defaults() -> None:
    mac = Listing(MAC, default_input=None, default_output=None)

    def refuse() -> object:
        raise OSError(-9999, "Unanticipated host error")

    mac.get_default_input_device_info = refuse
    with pytest.raises(OSError, match="host error"):
        cli.list_devices(lambda: mac)
    assert mac.ended
