"""A file hands fetches whole and holds to the digest it pins, and pinned files kept in a directory. The network is replaced
where hands reads it (`urllib.request.urlopen`), so no socket opens: what a real server does to a fetch is
tests/test_pinnedfile_served.py's."""

import asyncio
import hashlib
import os
import ssl
import urllib.error
from collections.abc import Callable
from email.message import Message
from http.client import BadStatusLine, IncompleteRead
from pathlib import Path

import pytest
from fakefetch import Fetching, Network

from hands.virtualclock import VirtualClock
from hands.voice import pinnedfile
from hands.voice.pinnedfile import Contents, How, Kept, Mismatch, Pin, PinnedCache, Unserved, fetched

BODY = b"the pinned file"
DIGEST = hashlib.sha256(BODY).hexdigest()
URL = "https://example.test/pinned"
PIN = Pin("model.bin", URL, DIGEST, "revision 1")
PINNED = Contents(BODY)


def test_a_file_that_is_not_there_is_fetched_whole_from_its_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = Network(monkeypatch, BODY)
    kept = fetched(tmp_path, PIN)
    assert kept == Kept(tmp_path / "model.bin", "fetched", PINNED)
    assert (kept.path.read_bytes(), network.asked, [each.name for each in tmp_path.iterdir()]) == (
        BODY,
        [URL],
        ["model.bin"],
    )


def test_a_file_there_with_the_digest_is_kept_and_not_fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "model.bin").write_bytes(BODY)
    network = Network(monkeypatch, b"never read")
    assert fetched(tmp_path, PIN) == Kept(tmp_path / "model.bin", "kept", PINNED)
    assert network.asked == []


def test_a_file_there_without_the_digest_is_fetched_again_and_said_to_have_been_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.bin").write_bytes(b"changed on disk")
    network = Network(monkeypatch, BODY)
    kept = fetched(tmp_path, PIN)
    assert (kept.how, kept.path.read_bytes(), network.asked) == ("replaced", BODY, [URL])


def test_a_download_that_is_not_the_pinned_file_is_refused_with_its_name_where_it_is_from_and_both_digests_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Network(monkeypatch, b"other bytes")
    with pytest.raises(Mismatch) as refused:
        fetched(tmp_path, PIN)
    found = hashlib.sha256(b"other bytes").hexdigest()
    assert str(refused.value) == f"model.bin at revision 1 is {found}, not the {DIGEST} pinned"
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_cannot_be_put_in_its_place_leaves_no_part_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Network(monkeypatch, BODY)
    # A directory in the file's place cannot be written over.
    (tmp_path / "model.bin").mkdir()
    (tmp_path / "model.bin" / "in the way").write_bytes(b"x")
    with pytest.raises(IsADirectoryError, match="Is a directory"):
        fetched(tmp_path, PIN)
    assert [each.name for each in tmp_path.iterdir()] == ["model.bin"]


FIRST = Pin("first.bin", f"{URL}/first.bin", "digest of the first", "release 2")
SECOND = Pin("second.bin", f"{URL}/second.bin", "digest of the second", "release 2")


def made(pin: Pin) -> Contents:
    """What the stand-in fetch writes for `pin`, as it holds it."""
    return Contents(f"the contents of {pin.name}".encode())


async def test_a_pins_file_is_what_the_fetch_answers_for_the_pin_in_the_directory(tmp_path: Path) -> None:
    fetching = Fetching()
    kept = await PinnedCache(tmp_path, VirtualClock(), fetching).path(SECOND)
    assert (kept, fetching.calls) == (Kept(tmp_path / "second.bin", "fetched", made(SECOND)), [(tmp_path, SECOND)])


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
    assert await cache.path(PIN) == Kept(path, how, PINNED)
    # And one that has not changed is kept, read and held to its digest by this ask, with nothing fetched.
    assert await cache.path(PIN) == Kept(path, "kept", PINNED)
    assert network.asked == [URL, URL]


async def test_ensured_fetches_each_pin_for_itself(tmp_path: Path) -> None:
    fetching = Fetching()
    await PinnedCache(tmp_path, VirtualClock(), fetching).ensured([FIRST, SECOND])
    assert fetching.names == ["first.bin", "second.bin"]


# Bytes that are not the pinned ones, an address the server refuses, and a directory hands may not write would be the
# same fetched again; the network's failures, a connection or a handshake ended, an answer that is not HTTP, a read cut
# short, one that took too long, and the server's own may pass.
@pytest.mark.parametrize(
    ("failure", "transient"),
    [
        (Mismatch("second.bin at release 2 is aaa, not the bbb pinned"), False),
        (urllib.error.HTTPError("https://example.invalid/second.bin", 404, "Not Found", Message(), None), False),
        (PermissionError("the directory is read-only"), False),
        (urllib.error.URLError("the network is down"), True),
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
async def test_a_fetch_that_fails_is_unserved_with_the_reason_and_whether_it_may_pass_and_the_next_ask_fetches_again(
    tmp_path: Path, failure: Exception, transient: bool
) -> None:
    fetching = Fetching()
    cache = PinnedCache(tmp_path, VirtualClock(), fetching)
    fetching.failure = failure
    with pytest.raises(Unserved) as unserved:
        await cache.path(SECOND)
    assert (
        str(unserved.value).startswith("hands cannot get release 2's second.bin: "),
        str(failure) in str(unserved.value),
    ) == (True, True)
    assert unserved.value.transient is transient
    fetching.failure = None
    assert (await cache.path(SECOND)).path == tmp_path / "second.bin"
    assert len(fetching.calls) == 2


async def test_a_fetch_that_outlasts_its_deadline_is_unserved_naming_the_deadline_and_the_next_ask_fetches_again(
    tmp_path: Path,
) -> None:
    clock = VirtualClock()
    fetching = Fetching()
    fetching.release.clear()
    cache = PinnedCache(tmp_path, clock, fetching)
    asking = asyncio.create_task(cache.path(FIRST))
    await fetching.begun.wait()
    clock.advance(pinnedfile.FETCH_DEADLINE + 1)
    with pytest.raises(
        Unserved, match=f"hands cannot get release 2's first.bin: it took more than {pinnedfile.FETCH_DEADLINE} s"
    ):
        await asking
    # The fetch is told to give up, and the lock is let go, so an ask after it is not held behind it.
    assert fetching.stops[0].is_set()
    fetching.release.set()
    assert (await cache.path(FIRST)).path == tmp_path / "first.bin"


async def test_a_directory_that_cannot_be_made_is_unserved_naming_why(tmp_path: Path) -> None:
    blocked = tmp_path / "a file"
    blocked.write_bytes(b"in the way")
    with pytest.raises(Unserved, match=r"hands cannot get release 2's first\.bin: "):
        await PinnedCache(blocked / "under it", VirtualClock(), Fetching()).path(FIRST)


async def test_a_defect_in_a_fetch_is_raised_as_itself(tmp_path: Path) -> None:
    fetching = Fetching()
    fetching.failure = ValueError("unknown url type: 'htps'")
    with pytest.raises(ValueError, match="unknown url type"):
        await PinnedCache(tmp_path, VirtualClock(), fetching).path(FIRST)


async def test_asks_that_arrive_while_a_file_is_being_fetched_wait_for_that_fetch(tmp_path: Path) -> None:
    fetching = Fetching()
    fetching.release.clear()
    cache = PinnedCache(tmp_path, VirtualClock(), fetching)
    first = asyncio.create_task(cache.path(FIRST))
    # The fetch is under way, held open by the test; the other asks arrive in it.
    await fetching.begun.wait()
    others = [asyncio.create_task(cache.path(FIRST)) for _ in range(3)]
    await asyncio.sleep(0)
    assert not any(ask.done() for ask in others)
    fetching.release.set()
    # Each in turn, each held to the digest: the first fetched the file, and the others found it there.
    assert [(kept.path, kept.how) for kept in await asyncio.gather(first, *others)] == [
        (tmp_path / "first.bin", "fetched"),
        *[(tmp_path / "first.bin", "kept")] * 3,
    ]
