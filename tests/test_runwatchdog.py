"""How the watchdog decodes a run's messages and decides when to report a hang."""

import pytest
from runwatchdog import Heard, Watched, Watching, decoded, encoded, said

# A node id holding what a line could be broken on: a space, and a newline.
TEST = "tests/test_a.py::test_b[a case\nover two lines]"


@pytest.mark.parametrize(
    ("watching", "heard"),
    [(Watching(TEST, 79.75), Watching(TEST, 79.75)), (Watching(TEST, 60), Watching(TEST, 60.0)), (None, None)],
)
def test_what_the_run_tells_is_one_line_the_watchdog_hears_as_it_was_told(
    watching: Watching | None, heard: Watching | None
) -> None:
    line = encoded(watching)
    assert line.count(b"\n") == 1
    assert line.endswith(b"\n")
    assert decoded(line) == heard


@pytest.mark.parametrize("line", [b"80.0", b'["tests/test_a.py::test_b"]', b'[80.0, "tests/test_a.py::test_b"]'])
def test_a_line_the_run_could_not_have_told_is_refused(line: bytes) -> None:
    with pytest.raises(ValueError, match="neither a bound nor a stop"):
        _ = decoded(line)


def test_a_bound_comes_due_once_it_and_the_grace_have_passed_from_when_it_was_heard() -> None:
    heard = Heard(None, b"").hearing(encoded(Watching(TEST, 80.0)), 100.0, 10.0)
    assert heard == Heard(Watched(Watching(TEST, 80.0), 190.0), b"")


def test_a_line_read_in_parts_is_heard_once_the_run_ends_it() -> None:
    line = encoded(Watching(TEST, 80.0))
    begun = Heard(None, b"").hearing(line[:7], 100.0, 10.0)
    assert begun == Heard(None, line[:7])
    assert begun.hearing(line[7:], 101.0, 10.0) == Heard(Watched(Watching(TEST, 80.0), 191.0), b"")


def test_the_last_line_a_read_ends_stands_in_for_each_before_it() -> None:
    told = encoded(Watching(TEST, 80.0)) + encoded(None) + encoded(Watching("tests/test_c.py::test_d", 5.0))
    assert Heard(None, b"").hearing(told, 100.0, 10.0).watched == Watched(
        Watching("tests/test_c.py::test_d", 5.0), 115.0
    )
    assert Heard(None, b"").hearing(told + encoded(None), 100.0, 10.0).watched is None


def test_what_it_says_is_what_it_saw_and_no_cause_it_could_only_guess() -> None:
    assert said(Watched(Watching("tests/test_a.py::test_b", 79.75), 190.0), 10.0) == (
        "\ntests/test_a.py::test_b: its bound came due 79.8 s after the run last armed it, and its handler had not begun"
        " 10.0 s later, so the run's main thread has run no Python since. The run's watchdog ends the run"
        " (tests/runwatchdog.py); every thread's stack follows.\n"
    )
