"""tests/drain.py: the work a test gives the process's serial threads ends inside that test. Its runs under pytest-timeout,
in a process of their own, are in tests/test_timeouts_contract_spawned.py."""

from dataclasses import dataclass

import drain


@dataclass
class Line:
    """A line the drain reads: busy until drained, and draining it gives the line it feeds work."""

    name: str
    busy: bool
    feeds: "Line | None" = None
    drains: int = 0

    def idle(self) -> bool:
        return not self.busy

    def drain(self) -> None:
        self.drains += 1
        self.busy = False
        if self.feeds is not None:
            self.feeds.busy = True


def test_a_drain_waits_out_the_work_a_line_it_drained_gave_another_and_names_each_it_waited_on() -> None:
    # As the Streaming line gives the MLX thread a piece per frame: the MLX thread idle as the drain begins.
    mlx = Line("MLX", busy=False)
    streaming, idle = Line("Streaming", busy=True, feeds=mlx), Line("idle", busy=False)
    assert drain.drained(lambda: [mlx, streaming, idle]) == ["Streaming", "MLX"]
    assert [(line.busy, line.drains) for line in (mlx, streaming, idle)] == [(False, 1), (False, 1), (False, 0)]


def test_a_drain_with_every_line_idle_waits_on_none() -> None:
    assert drain.drained(lambda: [Line("idle", busy=False)]) == []
