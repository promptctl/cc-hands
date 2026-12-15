"""The tmux hands asks the user's servers through: the one found on the PATH as the run starts, or none."""

import signal
from pathlib import Path

import pytest
from fakechildren import NOT_THERE, Answer, FakeChildren, exited

from hands.core.effects import Command, Text
from hands.core.session import CommandName, PromptText
from hands.core.tmux import Pane, Unanswered
from hands.sessions.child import Ran
from hands.sessions.processes import parse_pid
from hands.sessions.terminals import (
    Dead,
    Opened,
    PaneState,
    Unconfirmed,
    Unended,
    Unkept,
    UnknownSignal,
    Unopened,
    Untyped,
)
from hands.sessions.tmux import OPEN_SECONDS, TYPING, NoTmux, TmuxTerminals, found_in
from hands.sessions.waitstatus import Exited, Signalled
from hands.virtualclock import VirtualClock

SOCKET = Path("/tmp/tmux-501/default")


def test_the_tmux_asked_is_the_first_runnable_one_on_the_path(tmp_path: Path) -> None:
    unrunnable, runnable = tmp_path / "unrunnable", tmp_path / "runnable"
    for folder, mode in ((unrunnable, 0o644), (runnable, 0o755)):
        folder.mkdir()
        (folder / "tmux").touch(mode)
    assert isinstance(found_in(FakeChildren(VirtualClock()), {"PATH": f"{unrunnable}:{runnable}"}), TmuxTerminals)
    assert isinstance(found_in(FakeChildren(VirtualClock()), {"PATH": str(unrunnable)}), NoTmux)


async def test_with_no_tmux_on_the_path_every_ask_says_so_and_nothing_is_opened_or_typed(tmp_path: Path) -> None:
    terminals = found_in(FakeChildren(VirtualClock()), {"PATH": str(tmp_path)})
    reason = f"no tmux is on the PATH {tmp_path}"
    assert [
        await terminals.panes(SOCKET),
        await terminals.clients(SOCKET),
        await terminals.shown(SOCKET, "%0"),
        await terminals.styled(SOCKET, "%0"),
        await terminals.state(SOCKET, "%0"),
    ] == [Unanswered(reason)] * 5
    assert await terminals.open("billing", tmp_path, ["claude"], {}, {}) == Unopened(reason)
    assert await terminals.make("hands-brain-1", tmp_path, ["claude"], {}, 80, 24) == Unopened(reason)
    assert await terminals.end("hands-brain-1", {}) == Unended(reason)
    with pytest.raises(Untyped, match=reason):
        await terminals.type(Pane(SOCKET, "%0", "billing", 0), Text(PromptText("hello")))


async def test_a_tmux_that_cannot_be_run_opens_and_types_nothing_and_answers_nothing(tmp_path: Path) -> None:
    # [LAW:no-ambient-temporal-coupling] a tmux never started is never waited on: no real time passes.
    terminals = TmuxTerminals(FakeChildren(VirtualClock(), {str(tmp_path / "tmux"): NOT_THERE}), tmp_path / "tmux")
    match await terminals.open("billing", tmp_path, ["claude"], {}, {}):
        case Unopened(reason=reason):
            assert reason.startswith("tmux could not be started: ")
        case other:
            pytest.fail(f"opened as {other}")
    with pytest.raises(Untyped, match="could not be started"):
        await terminals.type(Pane(SOCKET, "%0", "billing", 0), Text(PromptText("hello")))
    match await terminals.panes(SOCKET):
        case Unanswered(reason=reason):
            assert reason.startswith("tmux could not be started: ")
        case other:
            pytest.fail(f"listed as {other}")


async def test_a_typing_tmux_stopped_after_its_first_key_may_have_typed_and_one_stopped_before_typed_nothing(
    tmp_path: Path,
) -> None:
    # tmux keeps what a list ran before the command it stopped at (test_terminals_contract_tmux.py), so the name of a
    # command can be in the input when its arguments' paste fails.
    pane, command = Pane(SOCKET, "%3", "billing", 0), Command(CommandName("model"), PromptText("opus"))
    partway = FakeChildren(
        VirtualClock(), {str(tmp_path / "tmux"): exited(1, out=f"{TYPING}\n".encode(), err=b"no buffer hands-1\n")}
    )
    with pytest.raises(
        Unconfirmed, match=f"tmux at {SOCKET} began typing into pane %3 and stopped partway: no buffer hands-1"
    ):
        await TmuxTerminals(partway, tmp_path / "tmux").type(pane, command)
    before = FakeChildren(VirtualClock(), {str(tmp_path / "tmux"): exited(1, err=b"can't find pane: %3\n")})
    with pytest.raises(Untyped, match=f"tmux at {SOCKET} did not type into pane %3: can't find pane: %3"):
        await TmuxTerminals(before, tmp_path / "tmux").type(pane, command)


# As tmux 3.8 prints a pane's state: a dead one's exit status, or the signal that ended it by name, or by number where
# it has no name for it. A dead pane it gives neither for is dead all the same, and a signal Python has no name for is
# kept as tmux printed it.
@pytest.mark.parametrize(
    ("printed", "state"),
    [
        (b"0\t\t\n", "running"),
        (b"1\t3\t\n", Dead(Exited(3))),
        (b"1\t\tkill\n", Dead(Signalled(signal.SIGKILL))),
        (b"1\t\t31\n", Dead(Signalled(signal.Signals(31)))),
        (b"1\t\t\n", Dead(None)),
        (b"1\t\tnosuchsignal\n", Dead(UnknownSignal("nosuchsignal"))),
    ],
)
async def test_a_panes_state_is_what_tmux_prints_of_it_a_dead_ones_with_how_its_program_ended(
    tmp_path: Path, printed: bytes, state: PaneState
) -> None:
    terminals = TmuxTerminals(
        FakeChildren(VirtualClock(), {str(tmp_path / "tmux"): exited(0, out=printed)}), tmp_path / "tmux"
    )
    assert await terminals.state(SOCKET, "%3") == state


async def test_a_pane_state_tmux_prints_none_of_is_unanswered_saying_what_it_printed(tmp_path: Path) -> None:
    terminals = TmuxTerminals(
        FakeChildren(VirtualClock(), {str(tmp_path / "tmux"): exited(0, out=b"dead\n")}), tmp_path / "tmux"
    )
    assert await terminals.state(SOCKET, "%3") == Unanswered(
        f"tmux at {SOCKET} did not say whether pane %3 runs: it exited 0, printing {b'dead\n'!r}"
    )


TMUX = Path("/opt/tmux/bin/tmux")
MADE = Opened(True, Path("/private/tmp/tmux-501/default"), "%12", parse_pid(4242))


def _tmux(answer: Answer) -> tuple[TmuxTerminals, FakeChildren]:
    children = FakeChildren(VirtualClock(), {str(TMUX): answer})
    return TmuxTerminals(children, TMUX), children


@pytest.mark.parametrize(
    ("out", "opened"),
    [
        (b"/private/tmp/tmux-501/default %12 4242\n", MADE),
        # A socket's name may hold a space; the pane's id and pid never do.
        (b"/tmp/tmux-501/my server %3 7", Opened(True, Path("/tmp/tmux-501/my server"), "%3", parse_pid(7))),
        (b"%12 4242\n", None),
        (b"/tmp/tmux-501/default 12 4242\n", None),
        # A pid of 0 names a group: no pane runs one.
        (b"/tmp/tmux-501/default %12 0\n", None),
        (b"", None),
    ],
)
async def test_a_window_tmux_printed_is_opened_as_its_server_its_id_and_its_pid_and_anything_else_unanswered(
    out: bytes, opened: Opened | None
) -> None:
    terminals, _ = _tmux(exited(0, out=out))
    answered = await terminals.open("billing", Path("/code"), ["claude"], {}, {})
    assert answered == opened if opened is not None else isinstance(answered, Unanswered)


@pytest.mark.parametrize(
    ("answer", "made"),
    [
        (exited(0, out=b"/private/tmp/tmux-501/default %12 4242\noff\n"), MADE),
        (
            exited(0, out=b"/private/tmp/tmux-501/default %12 4242\non\n"),
            Unkept(MADE, "its server exits once no client is attached to it (exit-unattached on)"),
        ),
        (
            exited(0, out=b"/private/tmp/tmux-501/default %12 4242\nmaybe\n"),
            Unkept(
                MADE,
                "tmux did not say whether its server exits once no client is attached to it: it printed b'maybe\\n'",
            ),
        ),
        # tmux stops a command list at its first failure, keeping the session it made.
        (
            exited(1, out=b"/private/tmp/tmux-501/default %12 4242\n", err=b"invalid option: destroy-unattached\n"),
            Unkept(MADE, "tmux made it and refused how it is kept: invalid option: destroy-unattached"),
        ),
        (
            exited(1, err=b"duplicate session: hands-brain-1\n"),
            Unopened("tmux could not make session hands-brain-1: duplicate session: hands-brain-1"),
        ),
    ],
)
async def test_a_session_made_is_opened_where_its_server_keeps_it_unkept_where_not_and_unopened_where_tmux_made_none(
    answer: Ran, made: Opened | Unkept | Unopened
) -> None:
    terminals, children = _tmux(answer)
    assert await terminals.make("hands-brain-1", Path("/code"), ["claude"], {"PATH": "/opt"}, 100, 30) == made
    [asked] = children.asked
    # Made as from a terminal, in the server tmux picks: no -S.
    assert (asked.argv[1:4], asked.env) == (("new-session", "-d", "-P"), {"PATH": "/opt"})


@pytest.mark.parametrize(
    "answer",
    [
        exited(0, out=b"off\n"),
        # A list tmux stopped partway: something ran before the command that failed.
        exited(1, out=b"made it\n", err=b"invalid option: destroy-unattached\n"),
    ],
)
async def test_a_session_whose_window_tmux_names_unreadably_is_unanswered_so_it_may_have_been_made(answer: Ran) -> None:
    terminals, _ = _tmux(answer)
    assert isinstance(await terminals.make("hands-brain-1", Path("/code"), ["claude"], {}, 100, 30), Unanswered)


async def test_a_window_is_opened_or_a_session_made_within_the_open_limit_as_its_server_may_start_first() -> None:
    # A server tmux starts to open the window in loads the user's tmux.conf before it answers.
    printed = b"/private/tmp/tmux-501/default %12 4242\noff\n"
    terminals, children = _tmux(exited(0, out=printed))
    _ = await terminals.open("work", Path("/code"), ["claude"], {}, {})
    _ = await terminals.make("hands-brain-1", Path("/code"), ["claude"], {}, 100, 30)
    assert [asked.limit for asked in children.asked] == [OPEN_SECONDS, OPEN_SECONDS]


async def test_a_session_named_for_a_folder_ending_in_a_semicolon_is_passed_to_tmux_whole() -> None:
    terminals, children = _tmux(exited(0, out=b"/private/tmp/tmux-501/default %12 4242\n"))
    _ = await terminals.open("work;", Path("/code;"), ["claude", "--name", "a;"], {"NAME": "b;"}, {})
    [asked] = children.asked
    # tmux ends a command at an argument ending in ";" that no backslash is before (tmux 3.8a).
    assert [argument for argument in asked.argv if argument.endswith(";")] == [
        "work\\;",
        "/code\\;",
        "NAME=b\\;",
        "a\\;",
    ]


async def test_a_session_made_and_ended_by_a_name_ending_in_a_semicolon_is_named_to_tmux_whole() -> None:
    terminals, children = _tmux(exited(0, out=b"/private/tmp/tmux-501/default %12 4242\noff\n"))
    _ = await terminals.make("work;", Path("/code"), ["claude"], {}, 100, 30)
    [asked] = children.asked
    # Each of its own commands named apart from the next by a ";" of its own.
    assert [argument for argument in asked.argv if argument.endswith(";")] == ["work\\;", ";", "work\\;", ";", ";"]
    assert terminals.ending("work;") == (str(TMUX), "kill-session", "-t", "=work\\;")


@pytest.mark.parametrize(
    ("answer", "ended"),
    [
        (exited(0), "ended"),
        (exited(1, err=b"can't find session: hands-brain-1\n"), "none"),
        (exited(1, err=b"no server running on /tmp/tmux-501/default\n"), "none"),
        (exited(1, err=b"error connecting to /tmp/tmux-501/default (No such file or directory)\n"), "none"),
        (
            exited(1, err=b"error connecting to /tmp/tmux-501/default (Permission denied)\n"),
            Unended("error connecting to /tmp/tmux-501/default (Permission denied)"),
        ),
        (exited(1, err=b"server exited\n"), "none"),
        (exited(1, err=b"server exited unexpectedly\n"), "none"),
    ],
)
async def test_a_session_is_ended_by_its_exact_name_none_where_tmux_says_it_holds_none_and_unended_in_its_words(
    answer: Ran, ended: str | Unended
) -> None:
    terminals, children = _tmux(answer)
    assert await terminals.end("hands-brain-1", {"PATH": "/opt"}) == ended
    [asked] = children.asked
    # In the server tmux picks, as `ending` hands a process that ends it at hands' end.
    assert (asked.argv, asked.env) == (terminals.ending("hands-brain-1"), {"PATH": "/opt"})
    assert asked.argv == (str(TMUX), "kill-session", "-t", "=hands-brain-1")


async def test_a_session_a_tmux_that_cannot_be_run_was_asked_to_end_is_unended_saying_why() -> None:
    terminals, _ = _tmux(NOT_THERE)
    match await terminals.end("hands-brain-1", {}):
        case Unended(reason=reason):
            assert reason.startswith("tmux could not be started: ")
        case other:
            pytest.fail(f"ended as {other!r}")
