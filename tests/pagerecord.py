"""What the wake page tests keep of a page they speak to (SPEECH, tests/test_phonewakepage.py): each thing said into its
microphone, with how much of it was aloud and what the page fed its detector from then until the next, and everything the
page sent on its call, each at the time it happened. Read from the page as JSON, and told for a failed test's report in
the order it happened, at the times hands' audit log stamps its own, so the two read side by side."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Self

from hands.sessions.payload import Payload, Rejected


def _time(milliseconds: float) -> datetime:
    """A time the page took, in milliseconds since the epoch."""
    return datetime.fromtimestamp(milliseconds / 1000, UTC)


def _at(time: datetime | None) -> str:
    """A time as hands' audit log writes its own."""
    return "not yet" if time is None else time.isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Fed:
    """What the page fed its detector over a stretch of time: the seconds of audio, and the seconds of them that were loud.
    None fed is no detector listening; some fed and none of it loud, a detector given only quiet."""

    seconds: float
    loud: float

    @classmethod
    def parsed(cls, fed: Payload) -> Self:
        return cls(fed.number("seconds"), fed.number("loud"))

    def told(self) -> str:
        return f"the detector was fed {self.seconds:.2f} s, {self.loud:.2f} s of it loud"


@dataclass(frozen=True)
class Said:
    """A thing said into the microphone: what it was, when it began and when it ended (None while it plays on), the seconds
    of it that were aloud, and what the page fed its detector from when it began until the next was said."""

    what: str
    began: datetime
    ended: datetime | None
    aloud: float
    fed: Fed

    @classmethod
    def parsed(cls, said: Payload) -> Self:
        ended = said.fields.get("ended")
        return cls(
            said.text("what"),
            _time(said.number("began")),
            None if ended is None else _time(said.number("ended")),
            said.number("aloud"),
            Fed.parsed(Payload.of(said.mapping("fed"), "what the detector was fed")),
        )

    def told(self) -> str:
        return f"{self.what}, to {_at(self.ended)}, {self.aloud:.2f} s of it aloud: from then to the next, {self.fed.told()}"


@dataclass(frozen=True)
class Audio:
    """Microphone audio the page sent in a turn, in a run of `count` messages from `at` to `last`: how many samples, and the
    loudest of them."""

    at: datetime
    last: datetime
    count: int
    samples: int
    peak: int

    def then(self, more: Self) -> Self:
        return replace(
            self,
            last=more.last,
            count=self.count + more.count,
            samples=self.samples + more.samples,
            peak=max(self.peak, more.peak),
        )

    def told(self) -> str:
        return f"sent audio x{self.count}, to {_at(self.last)}: {self.samples} samples, peak {self.peak}"


@dataclass(frozen=True)
class Silence:
    """The page's `silence` outside a turn, in a run of `count` messages from `at` to `last`: how many samples it gathered and
    sent none of (call.js)."""

    at: datetime
    last: datetime
    count: int
    samples: int

    def then(self, more: Self) -> Self:
        return replace(self, last=more.last, count=self.count + more.count, samples=self.samples + more.samples)

    def told(self) -> str:
        return f"sent silence x{self.count}, to {_at(self.last)}: {self.samples} samples"


@dataclass(frozen=True)
class Message:
    """Any other JSON message the page sent, as it sent it: a wake, an `ignored`, its detector's state."""

    at: datetime
    body: Mapping[str, object]

    def told(self) -> str:
        return f"sent {json.dumps(self.body)}"


@dataclass(frozen=True)
class Button:
    """A word of the button's the page sent bare (call.js): `arm`, `press`, `release`."""

    at: datetime
    word: str

    def told(self) -> str:
        return f"sent {self.word}"


type Sent = Audio | Silence | Message | Button


def _sent(sent: Payload) -> Sent:
    """One thing the page sent, by how SPEECH saw it go: audio, a JSON message, or a bare word."""
    at = _time(sent.number("at"))
    entry = Payload.of(sent.mapping("entry"), "what the page sent")
    match sent.text("how"):
        case "audio":
            return Audio(at, at, 1, entry.integer("audio"), entry.integer("peak"))
        case "message" if entry.fields.get("kind") == "silence":
            return Silence(at, at, 1, entry.integer("samples"))
        case "message":
            return Message(at, entry.fields)
        case "button":
            return Button(at, entry.text("button"))
        case other:
            raise Rejected(f"the page sent {other!r}, which is none of audio, a message, or the button's word")


def _runs(sent: list[Sent]) -> list[Sent]:
    """What the page sent, with each run of audio, and each of silence, made one: the page sends one every 20 ms."""
    runs = list[Sent]()
    for each in sent:
        match runs[-1:], each:
            case [Audio() as run], Audio() as more:
                runs[-1] = run.then(more)
            case [Silence() as run], Silence() as more:
                runs[-1] = run.then(more)
            case _:
                runs.append(each)
    return runs


@dataclass(frozen=True)
class PageRecord:
    """What SPEECH kept of a page: when it opened, what its detector was fed before anything was said, each thing said, and
    what the page sent, runs of audio and of silence each made one."""

    opened: datetime
    unsaid: Fed
    said: list[Said]
    sent: list[Sent]

    @classmethod
    def parsed(cls, raw: bytes) -> Self:
        record = Payload.parse(raw)
        return cls(
            _time(record.number("opened")),
            Fed.parsed(Payload.of(record.mapping("unsaid"), "what the detector was fed before anything was said")),
            [Said.parsed(Payload.of(each, "a thing said")) for each in record.items("said")],
            _runs([_sent(Payload.of(each, "a thing sent")) for each in record.items("sent")]),
        )


def told(record: PageRecord) -> str:
    """The record, a line for each thing in the order it happened, each at its time: so a wake, an `ignored`, and the page
    going back to waiting (its silence again) each stand out, beside what the detector was fed of the word before them."""
    lines = [
        (record.opened, f"the page opened: before anything was said, {record.unsaid.told()}"),
        *((said.began, said.told()) for said in record.said),
        *((sent.at, sent.told()) for sent in record.sent),
    ]
    return "\n".join(f"{_at(at)} {line}" for at, line in sorted(lines, key=lambda each: each[0]))
