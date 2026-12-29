"""Terminal process information used to diagnose a missing session registration."""

from pathlib import Path
from typing import override
from unittest import TestCase

from fakeprocesses import FakeProcesses, Running, processes

from hands.sessions.processes import ControllingTerminal, Process, terminal_processes


class ExitsAfterListing(FakeProcesses):
    @override
    def table(self) -> dict[int, Process]:
        observed = super().table()
        self.end(42)
        return observed


class Discovery(TestCase):
    def test_a_relative_invocation_uses_the_executable_reported_by_the_process_host(self) -> None:
        executable = Path("/tools/versions/1.2.3")
        worktree = Path("/project/worktree")
        invocation = Path("bin/claude")
        table = processes(
            Running(
                42, terminal=ControllingTerminal(7, foreground=True), path=executable, invoked_as=invocation, cwd=worktree
            )
        )
        [process] = terminal_processes(table).found

        assert (process.executable, process.cwd) == (executable, worktree)

    def test_a_process_that_exits_during_discovery_is_omitted_without_hiding_its_neighbor(self) -> None:
        terminal = ControllingTerminal(7, foreground=True)
        table = ExitsAfterListing({pid: Running(pid, terminal=terminal) for pid in (42, 43)})
        result = terminal_processes(table)

        assert [process.pid for process in result.found] == [42, 43]
        assert result.unread == []
