# [LAW:types-are-the-program] exception: PyObjC ships no type stubs, as in coreaudio.py.
"""CoreAudio device discovery, volume and change notifications."""

import contextlib
import struct
import threading
from collections.abc import Iterator
from typing import NamedTuple

import CoreAudio
import offline
import pytest
from conftest import Contended
from loguru import logger

from hands.voice import coreaudio

_NONE = (CoreAudio.kAudioHardwareUnknownPropertyError, b"")


def test_output_can_be_muted_or_at_zero_volume_or_have_no_level_control() -> None:
    for replies, muted in (
        ([(0, struct.pack("I", 1))], True),
        ([_NONE, (0, struct.pack("f", 0.0))], True),
        ([_NONE, _NONE, (0, struct.pack("f", 0.0))], True),
        ([_NONE, _NONE, _NONE], False),
        ([(0, bytes(4)), (0, struct.pack("f", 0.25)), _NONE], False),
    ):
        readings = iter(replies)
        assert coreaudio.muted(3, lambda _device, _address, values=readings: next(values)) is muted


def _listed() -> tuple[int, ...]:
    """The system's audio devices, as CoreAudio lists them. [LAW:no-silent-failure] a test of the system's devices that
    saw none proved nothing, and CoreAudio lists none, saying nothing failed, where coreaudiod is not reached
    (docs/testing.md, the unit layer)."""
    devices = coreaudio._devices()
    assert devices, (
        f"CoreAudio lists no audio device, and this run's lookup of coreaudiod is answered {offline.looked_up(offline.COREAUDIOD)}"
    )
    return devices


@pytest.mark.outside
def test_each_device_of_the_systems_has_a_name_it_is_found_by() -> None:
    hardware = coreaudio.hardware()
    unfound: list[tuple[int, str]] = []
    for device in _listed():
        try:
            name = coreaudio._name(device)
            assert name, f"device {device} is named nothing"
            for scope, find in (
                (coreaudio._INPUT_STREAMS, hardware.inputs),
                (coreaudio._OUTPUT_STREAMS, hardware.outputs),
            ):
                # The first device of that name on this side: this one, or another of the same name and side.
                if coreaudio._has_streams(device, scope) and (
                    (found := find(name)) is None
                    or coreaudio._name(found) != name
                    or not coreaudio._has_streams(found, scope)
                ):
                    unfound.append((device, name))
        except coreaudio._Gone:
            continue  # torn down while it was read: whether it was found says nothing
    # A device is unfound only where it has gone since: read from one listing, taken after every find.
    listed = _listed()
    assert not [(device, name) for device, name in unfound if device in listed], (
        f"not found by their names (device, name): {unfound}"
    )


class _Listened(NamedTuple):
    """CoreAudio's listener calls, faked: each (address, token) added and removed, in turn, and the status a removal of
    an address answers, 0 unless set."""

    added: list[tuple[object, int]]
    removed: list[tuple[object, int]]
    refusing: list[tuple[object, int]]


@pytest.fixture
def listened(monkeypatch: pytest.MonkeyPatch) -> _Listened:
    calls = _Listened([], [], [])

    def remove(_object: int, address: object, _listener: object, token: int) -> int:
        calls.removed.append((address, token))
        return next((status for refused, status in calls.refusing if refused is address), 0)

    monkeypatch.setattr(
        coreaudio.CoreAudio,
        "AudioObjectAddPropertyListener",
        lambda _object, address, _listener, token: calls.added.append((address, token)) or 0,
    )
    monkeypatch.setattr(coreaudio.CoreAudio, "AudioObjectRemovePropertyListener", remove)
    monkeypatch.setattr(coreaudio, "_targets", {})
    return calls


@pytest.fixture
def said() -> Iterator[list[tuple[str, str]]]:
    """What the adapter logs, as each line's level and message."""
    lines: list[tuple[str, str]] = []
    sink = logger.add(
        lambda message: lines.append((message.record["level"].name, message.record["message"])),
        level="WARNING",
        filter="hands.voice.coreaudio",
    )
    yield lines
    logger.remove(sink)


def _notice(token: int) -> None:
    coreaudio._listener(0, 1, None, token)


_LATE = ("WARNING", "a change to the audio devices came after listening for them had stopped")


def test_a_change_reaches_who_listens_until_listening_stops_and_one_after_is_said(
    listened: _Listened, said: list[tuple[str, str]]
) -> None:
    changes: list[str] = []
    with coreaudio.device_changes(lambda: changes.append("changed")):
        token = listened.added[0][1]
        _notice(token)
    _notice(token)
    listening = [(coreaudio._INPUT, token), (coreaudio._OUTPUT, token), (coreaudio._DEVICES, token)]
    assert (listened.added, listened.removed, changes, said) == (listening, listening, ["changed"], [_LATE])


def test_a_listener_coreaudio_would_not_remove_is_said_and_calls_nobody(
    listened: _Listened, said: list[tuple[str, str]]
) -> None:
    listened.refusing.append((coreaudio._DEVICES, -50))
    changes: list[str] = []
    with coreaudio.device_changes(lambda: changes.append("changed")):
        token = listened.added[0][1]
    _notice(token)
    assert changes == []
    assert said == [("ERROR", "CoreAudio would not stop listening for changes to the device list: OSStatus -50"), _LATE]


def test_a_stop_whose_removal_raises_still_calls_nobody(
    listened: _Listened, said: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def raising(*_: object) -> int:
        raise RuntimeError("removal raised")

    changes: list[str] = []
    with contextlib.ExitStack() as listening:
        listening.enter_context(coreaudio.device_changes(lambda: changes.append("changed")))
        token = listened.added[0][1]
        monkeypatch.setattr(coreaudio.CoreAudio, "AudioObjectRemovePropertyListener", raising)
        # The removal raises as the context closes, so the close is the one statement that is expected to raise.
        with pytest.raises(RuntimeError, match="removal raised"):
            listening.close()
    _notice(token)
    assert (changes, said) == ([], [_LATE])


def test_a_stop_waits_for_a_change_being_passed_on_so_none_is_passed_on_once_it_has_stopped(
    listened: _Listened, said: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # [LAW:no-ambient-temporal-coupling] the interleaving forced, not hoped for: a change is held in who listens while
    # the stop runs, and is let go only once the stop has either waited for it or finished without it.
    waited_or_stopped, passing, let_go = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(coreaudio, "_calling", Contended(waited_or_stopped))
    happened: list[str] = []

    def held() -> None:
        passing.set()
        let_go.wait()
        happened.append("passed on")

    listening = coreaudio.device_changes(held)
    listening.__enter__()
    notice = threading.Thread(target=_notice, args=(listened.added[0][1],))
    notice.start()
    passing.wait()

    def stop() -> None:
        listening.__exit__(None, None, None)
        happened.append("stopped")
        waited_or_stopped.set()

    stopper = threading.Thread(target=stop)
    stopper.start()
    waited_or_stopped.wait()
    while_held = list(happened)
    let_go.set()
    notice.join()
    stopper.join()
    assert (while_held, happened, said) == ([], ["passed on", "stopped"], [])


def test_a_change_who_listens_cannot_take_is_said_where_it_happened(
    listened: _Listened, said: list[tuple[str, str]]
) -> None:
    def broken() -> None:
        raise RuntimeError("Event loop is closed")

    with coreaudio.device_changes(broken):
        _notice(listened.added[0][1])
    assert said == [("ERROR", "an audio device change could not be passed on")]
