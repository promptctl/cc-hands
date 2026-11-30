"""A file hands fetches whole and holds to the digest it pins, and pinned files kept in a directory. The network is replaced
where hands reads it (`urllib.request.urlopen`), or the download is the test's, so no socket opens: what a real server does
to a download is tests/test_pinnedfile_served.py's."""

import asyncio
import errno
import hashlib
import os
import ssl
import threading
import urllib.error
from collections.abc import Callable
from email.message import Message
from http.client import BadStatusLine, IncompleteRead
from pathlib import Path

import pytest
from fakefetch import Downloads, Network, answer, pinned

from hands.virtualclock import VirtualClock
from hands.voice import pinnedfile
from hands.voice.pinnedfile import Contents, How, Kept, Mismatch, Pin, PinnedCache, Unserved, fetched

BODY = b"the pinned file"
DIGEST = hashlib.sha256(BODY).hexdigest()
URL = "https://example.test/pinned"
PIN = Pin("model.bin", URL, DIGEST, "revision 1")
PINNED = Contents(BODY)


def test_no_file_is_kept_as_a_pins_with_other_bytes_than_the_pins() -> None:
    other = Contents(b"other bytes")
    with pytest.raises(Mismatch) as refused:
        Kept(Path("models"), PIN, "kept", other)
    assert str(refused.value) == f"model.bin at revision 1 is {other.digest}, not the {DIGEST} pinned"


def test_a_file_that_is_not_there_is_fetched_whole_from_its_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = Network(monkeypatch, BODY)
    kept = fetched(tmp_path, PIN, threading.Event())
    assert kept == Kept(tmp_path, PIN, "fetched", PINNED)
    assert (kept.path.read_bytes(), network.asked, [each.name for each in tmp_path.iterdir()]) == (
        BODY,
        [URL],
        ["model.bin"],
    )


def test_a_file_there_with_the_digest_is_kept_and_not_fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.bin").write_bytes(BODY)
    network = Network(monkeypatch, b"never read")
    assert fetched(tmp_path, PIN, threading.Event()) == Kept(tmp_path, PIN, "kept", PINNED)
    assert network.asked == []


def test_a_file_there_without_the_digest_is_fetched_again_and_said_to_have_been_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.bin").write_bytes(b"changed on disk")
    network = Network(monkeypatch, BODY)
    kept = fetched(tmp_path, PIN, threading.Event())
    assert (kept.how, kept.path.read_bytes(), network.asked) == ("replaced", BODY, [URL])


def test_a_download_that_is_not_the_pinned_file_is_refused_with_its_name_where_it_is_from_and_both_digests_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Network(monkeypatch, b"other bytes")
    with pytest.raises(Unserved) as refused:
        fetched(tmp_path, PIN, threading.Event())
    found = hashlib.sha256(b"other bytes").hexdigest()
    # Bytes that are not the pin's would be the same downloaded again.
    assert (str(refused.value), refused.value.transient) == (
        f"hands cannot get revision 1's model.bin: model.bin at revision 1 is {found}, not the {DIGEST} pinned",
        False,
    )
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_cannot_be_put_in_its_place_leaves_no_part_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Network(monkeypatch, BODY)
    # A directory in the file's place cannot be written over.
    (tmp_path / "model.bin").mkdir()
    (tmp_path / "model.bin" / "in the way").write_bytes(b"x")
    with pytest.raises(Unserved, match="Is a directory") as refused:
        fetched(tmp_path, PIN, threading.Event())
    # What failed in hands' own directory would fail the same again.
    assert refused.value.transient is False
    assert [each.name for each in tmp_path.iterdir()] == ["model.bin"]


FIRST, SECOND = pinned("first.bin"), pinned("second.bin")


async def test_a_pins_file_is_what_its_download_answers_kept_in_the_directory(tmp_path: Path) -> None:
    downloads = Downloads()
    kept = await PinnedCache(tmp_path, VirtualClock(), downloads).path(SECOND)
    assert (kept, kept.path.read_bytes(), downloads.asked) == (
        Kept(tmp_path, SECOND, "fetched", Contents(answer("second.bin"))),
        answer("second.bin"),
        [SECOND],
    )


def truncated(path: Path) -> None:
    os.truncate(path, 0)


@pytest.mark.parametrize(("since", "how"), [(truncated, "replaced"), (Path.unlink, "fetched")])
async def test_each_ask_holds_the_file_there_to_its_digest_so_one_changed_or_gone_since_the_last_is_fetched_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, since: Callable[[Path], None], how: How
) -> None:
    network = Network(monkeypatch, BODY)
    cache = PinnedCache(tmp_path, VirtualClock())
    path = (await cache.path(PIN)).path
    since(path)
    assert await cache.path(PIN) == Kept(tmp_path, PIN, how, PINNED)
    # And one that has not changed is kept, read and held to its digest by this ask, with nothing fetched.
    assert await cache.path(PIN) == Kept(tmp_path, PIN, "kept", PINNED)
    assert network.asked == [URL, URL]


async def test_ensured_fetches_each_pin_for_itself(tmp_path: Path) -> None:
    downloads = Downloads()
    await PinnedCache(tmp_path, VirtualClock(), downloads).ensured([FIRST, SECOND])
    assert downloads.names == ["first.bin", "second.bin"]


# A download's failures may pass: the network's, raised as whatever error it is, a connection or a handshake ended, an
# answer that is not HTTP, a read cut short, one that took too long, and the server's own; but for an address the server
# refuses, which would be the same asked for again.
@pytest.mark.parametrize(
    ("failure", "transient"),
    [
        (urllib.error.HTTPError("https://example.invalid/second.bin", 404, "Not Found", Message(), None), False),
        (urllib.error.URLError("the network is down"), True),
        (OSError(errno.ENETUNREACH, "Network is unreachable"), True),
        (ConnectionResetError("the server hung up"), True),
        (ssl.SSLError("the handshake ended"), True),
        (BadStatusLine("not an HTTP status line"), True),
        (
            urllib.error.HTTPError("https://example.invalid/second.bin", 503, "Service Unavailable", Message(), None),
            True,
        ),
        (urllib.error.HTTPError("https://example.invalid/second.bin", 429, "Too Many Requests", Message(), None), True),
        (IncompleteRead(b"", 10), True),
        (TimeoutError("took too long"), True),
    ],
)
async def test_a_download_that_fails_is_unserved_with_the_reason_and_whether_it_may_pass_and_the_next_ask_fetches_again(
    tmp_path: Path, failure: Exception, transient: bool
) -> None:
    downloads = Downloads()
    cache = PinnedCache(tmp_path, VirtualClock(), downloads)
    downloads.failure = failure
    with pytest.raises(Unserved) as unserved:
        await cache.path(SECOND)
    assert (
        str(unserved.value).startswith("hands cannot get release 2's second.bin: "),
        str(failure) in str(unserved.value),
    ) == (True, True)
    assert unserved.value.transient is transient
    downloads.failure = None
    assert (await cache.path(SECOND)).path == tmp_path / "second.bin"
    assert len(downloads.asked) == 2


async def test_a_download_of_other_bytes_than_the_pins_is_unserved_as_what_would_be_the_same_again(
    tmp_path: Path,
) -> None:
    downloads = Downloads({"second.bin": b"other bytes"})
    with pytest.raises(Unserved) as unserved:
        await PinnedCache(tmp_path, VirtualClock(), downloads).path(SECOND)
    found = hashlib.sha256(b"other bytes").hexdigest()
    assert (str(unserved.value), unserved.value.transient) == (
        f"hands cannot get release 2's second.bin: second.bin at release 2 is {found}, not the {SECOND.digest} pinned",
        False,
    )


async def test_a_download_that_outlasts_its_deadline_is_unserved_naming_the_deadline_and_the_next_ask_fetches_again(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    downloads = Downloads()
    downloads.release.clear()
    cache = PinnedCache(tmp_path, clock, downloads)
    asking = asyncio.create_task(cache.path(FIRST))
    await asyncio.to_thread(downloads.begun.wait)
    clock.advance(pinnedfile.FETCH_DEADLINE + 1)
    with pytest.raises(Unserved) as unserved:
        await asking
    assert (str(unserved.value), unserved.value.transient) == (
        f"hands cannot get release 2's first.bin: it took more than {pinnedfile.FETCH_DEADLINE} s",
        True,
    )
    # The download is told to give up, and the lock is let go, so an ask after it is not held behind it.
    assert [stop.is_set() for stop in downloads.stops] == [True]
    downloads.release.set()
    assert (await cache.path(FIRST)).path == tmp_path / "first.bin"


async def test_a_directory_that_cannot_be_made_is_unserved_naming_why_as_what_would_be_the_same_again(
    tmp_path: Path,
) -> None:
    blocked = tmp_path / "a file"
    blocked.write_bytes(b"in the way")
    downloads = Downloads()
    with pytest.raises(Unserved, match=r"hands cannot get release 2's first\.bin: ") as unserved:
        await PinnedCache(blocked / "under it", VirtualClock(), downloads).path(FIRST)
    # Nothing is downloaded for a file with no place to go.
    assert (unserved.value.transient, downloads.asked) == (False, [])


async def test_a_defect_in_a_download_is_raised_as_itself(tmp_path: Path) -> None:
    downloads = Downloads()
    downloads.failure = ValueError("unknown url type: 'htps'")
    with pytest.raises(ValueError, match="unknown url type"):
        await PinnedCache(tmp_path, VirtualClock(), downloads).path(FIRST)


async def test_asks_that_arrive_while_a_file_is_being_fetched_wait_for_that_fetch(tmp_path: Path) -> None:
    downloads = Downloads()
    downloads.release.clear()
    cache = PinnedCache(tmp_path, VirtualClock(), downloads)
    first = asyncio.create_task(cache.path(FIRST))
    # The download is under way, held open by the test; the other asks arrive in it.
    await asyncio.to_thread(downloads.begun.wait)
    others = [asyncio.create_task(cache.path(FIRST)) for _ in range(3)]
    await asyncio.sleep(0)
    assert not any(ask.done() for ask in others)
    downloads.release.set()
    # Each in turn, each held to the digest: the first fetched the file, and the others found it there.
    assert [(kept.path, kept.how) for kept in await asyncio.gather(first, *others)] == [
        (tmp_path / "first.bin", "fetched"),
        *[(tmp_path / "first.bin", "kept")] * 3,
    ]
