"""Client-only audio for a hub running without a desk microphone or speakers."""

from pipecat.transports.base_transport import TransportParams

from hands.clock import Clock
from hands.sessions.audit import Record
from hands.voice.floorcontrol import FloorControl
from hands.voice.gateinput import GateInput
from hands.voice.phone import Phone
from hands.voice.routedspeaker import RoutedSpeaker


class RemoteAudio:
    def __init__(self, clock: Clock, floor: FloorControl, phone: Phone, record: Record) -> None:
        self._input = GateInput(
            TransportParams(audio_in_enabled=True), floor, "the client audio input could not be forwarded"
        )
        self._output = RoutedSpeaker(TransportParams(audio_out_enabled=True), floor, phone, record, clock)

    def input(self) -> GateInput:
        return self._input

    def output(self) -> RoutedSpeaker:
        return self._output
