"""tests/drain.py: the work a test gives the process's serial threads ends inside that test. Its runs under pytest-timeout,
in a process of their own, are in tests/test_timeouts_contract_spawned.py."""

from dataclasses import dataclass, field

import drain
import pytest
from _pytest.outcomes import Failed


@dataclass
class Line:
    """A line the drain reads: busy until drained, and draining it gives the line it feeds work. Each of the bounds'
    firings it `breaks` with breaks off its next wait in turn, raised there, and leaves it busy."""

    name: str
    busy: bool
    feeds: "Line | None" = None
    breaks: list[Failed] = field(default_factory=list[Failed])
    drains: int = 0

    def idle(self) -> bool:
        return not self.busy

    def drain(self) -> None:
        self.drains += 1
        match self.breaks:
            case [fired, *rest]:
                self.breaks = rest
                raise fired
            case _:
                self.busy = False
                if self.feeds is not None:
                    self.feeds.busy = True


def test_a_drain_waits_out_the_work_a_line_it_drained_gave_another_and_names_each_it_waited_on() -> None:
    # As the Streaming line gives the MLX thread a piece per frame: the MLX thread idle as the drain begins.
    mlx = Line("MLX", busy=False)
    streaming, idle = Line("Streaming", busy=True, feeds=mlx), Line("idle", busy=False)
    assert list(drain.draining(lambda: [mlx, streaming, idle])) == ["Streaming", "MLX"]
    assert [(line.busy, line.drains) for line in (mlx, streaming, idle)] == [(False, 1), (False, 1), (False, 0)]


def test_a_drain_with_every_line_idle_waits_on_none() -> None:
    assert list(drain.draining(lambda: [Line("idle", busy=False)])) == []


def test_a_drain_whose_wait_the_tests_own_bound_ends_waits_on_past_that_firing() -> None:
    fired = pytest.fail.Exception("Timeout")
    mlx, waited = Line("MLX", busy=True, breaks=[fired]), list[str]()
    drain.waited_out(True, lambda: fired, waited, lambda: [mlx])
    assert (waited, mlx.busy, mlx.drains) == (["MLX", "MLX"], False, 2)


def test_a_drain_under_the_tests_own_bound_raises_a_failure_that_is_not_its_firing() -> None:
    failed = pytest.fail.Exception("failed")
    mlx, waited = Line("MLX", busy=True, breaks=[failed]), list[str]()
    with pytest.raises(Failed) as raised:
        drain.waited_out(True, lambda: None, waited, lambda: [mlx])
    assert (raised.value, waited, mlx.busy) == (failed, ["MLX"], True)


def test_a_drain_whose_wait_the_suites_bound_ends_raises_that_firing_and_names_the_line_it_left_busy() -> None:
    fired = pytest.fail.Exception("Timeout")
    mlx, waited = Line("MLX", busy=True, breaks=[fired]), list[str]()
    with pytest.raises(Failed) as raised:
        drain.waited_out(False, lambda: fired, waited, lambda: [mlx])
    assert (raised.value, waited, mlx.busy) == (fired, ["MLX"], True)


def test_a_drain_the_tests_own_bound_ends_and_then_the_suites_raises_the_suites_firing() -> None:
    # The own bound's firing armed the suite's, which breaks off the wait it goes on with too.
    first, second = pytest.fail.Exception("Timeout"), pytest.fail.Exception("Timeout again")
    mlx, waited = Line("MLX", busy=True, breaks=[first, second]), list[str]()
    with pytest.raises(Failed) as raised:
        drain.waited_out(True, lambda: first, waited, lambda: [mlx])
    assert (raised.value, waited, mlx.busy) == (second, ["MLX", "MLX"], True)
