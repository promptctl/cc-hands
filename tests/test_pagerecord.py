"""A wake page's record (tests/pagerecord.py), read from the JSON the page gives and told for a failed test's report."""

import json

import pytest
from pagerecord import PageRecord, told

from hands.sessions.payload import Rejected

# 2026-12-15T10:00:00Z, in milliseconds since the epoch, as the page takes its times.
OPENED = 1_797_328_800_000


def sent(after: int, how: str, entry: dict[str, object]) -> dict[str, object]:
    return {"at": OPENED + after, "how": how, "entry": entry}


def said(began: int, ended: int | None, aloud: float, fed: float, loud: float) -> dict[str, object]:
    return {
        "what": "said 1.41 s of speech",
        "began": OPENED + began,
        "ended": None if ended is None else OPENED + ended,
        "aloud": aloud,
        "fed": {"seconds": fed, "loud": loud},
    }


def record(*, said: list[dict[str, object]], sent: list[dict[str, object]]) -> PageRecord:
    page = {"opened": OPENED, "unsaid": {"seconds": 1.5, "loud": 0}, "said": said, "sent": sent}
    return PageRecord.parsed(json.dumps(page).encode())


def test_a_record_is_told_in_the_order_it_happened_with_each_run_of_audio_and_of_silence_on_one_line() -> None:
    page = record(
        said=[said(2000, 3410, 0.9, 2.2, 0.88), said(5000, None, 0.9, 0.1, 0)],
        sent=[
            sent(20, "message", {"kind": "silence", "samples": 960}),
            sent(40, "message", {"kind": "silence", "samples": 960}),
            sent(3000, "message", {"kind": "wake", "score": 0.99}),
            sent(3020, "audio", {"audio": 960, "peak": 9000}),
            sent(3040, "audio", {"audio": 960, "peak": 12000}),
            sent(3100, "button", {"button": "press"}),
            sent(4000, "message", {"kind": "silence", "samples": 960}),
        ],
    )
    assert told(page).splitlines() == [
        "2026-12-15T10:00:00.000+00:00 the page opened: before anything was said, the detector was fed 1.50 s, 0.00 s of it loud",
        "2026-12-15T10:00:00.020+00:00 sent silence x2, to 2026-12-15T10:00:00.040+00:00: 1920 samples",
        "2026-12-15T10:00:02.000+00:00 said 1.41 s of speech, to 2026-12-15T10:00:03.410+00:00, 0.90 s of it aloud: from then to the next, the detector was fed 2.20 s, 0.88 s of it loud",
        '2026-12-15T10:00:03.000+00:00 sent {"kind": "wake", "score": 0.99}',
        "2026-12-15T10:00:03.020+00:00 sent audio x2, to 2026-12-15T10:00:03.040+00:00: 1920 samples, peak 12000",
        "2026-12-15T10:00:03.100+00:00 sent press",
        "2026-12-15T10:00:04.000+00:00 sent silence x1, to 2026-12-15T10:00:04.000+00:00: 960 samples",
        "2026-12-15T10:00:05.000+00:00 said 1.41 s of speech, to not yet, 0.90 s of it aloud: from then to the next, the detector was fed 0.10 s, 0.00 s of it loud",
    ]


def test_a_record_of_something_sent_some_other_way_than_the_page_sends_is_refused() -> None:
    with pytest.raises(Rejected, match="'video'"):
        _ = record(said=[], sent=[sent(20, "video", {"frames": 1})])
