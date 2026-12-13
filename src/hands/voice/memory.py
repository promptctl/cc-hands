"""The run's memory: the bound on what MLX keeps of the GPU memory its models free, and a sample of what the process
holds, once a period, as the run goes.

MLX keeps each Metal buffer an array frees in a cache, to hand to the next array of a size it fits, and by default lets
that cache grow to the GPU's whole recommended working set, 107 GB on this Mac. The streaming pair allocates arrays of a
new size with each chunk it takes, which a cached buffer seldom fits, so the cache only grows: fed 60 clips, the pair's
live arrays stayed at 2.6 GB and peaked at 3.0 GB while the cache held 11.3 GB more, all of it in the process's footprint
as IOAccelerator memory, and in the daemon the footprint went from 6.4 GB after its loads to 19 GB in eleven minutes
(promptctl-voice-i15t.uib). CACHE_LIMIT bounds it: the same 60 clips under limits of 0, 256 MB and 1 GB each held the
cache at its limit, with the live arrays and their peak unchanged, and decoded within the run-to-run spread of a GPU the
running daemon shared.

[LAW:nothing-unseen] the sample is a `memory.sampled` wide event: the footprint, and MLX's own split of the GPU memory it
holds, live and cached. It goes where every wide event goes, to the audit log and to the collector where one is set, so a
footprint that grows past its size after the loads shows in hands' own telemetry, and which of the two grew with it. The
split is read on the MLX thread, so the sample is that thread's pulse too: the work waiting there as it was taken, and
how long the thread took to answer, the event's own time; a thread that does not answer within SPLIT_SECONDS is said to
have not, so one that hangs is seen within a minute, and the footprint is never held up behind it.
"""

import asyncio
from collections.abc import Callable, Mapping

from hands import footprint
from hands.clock import Clock
from hands.sessions.audit import Record
from hands.sessions.wide import Fact, annotate, begun, unit
from hands.threads import Serving
from hands.voice import mlxthread
from hands.voice.mlxthread import OnMLX

# The most MLX keeps cached of the Metal buffers its arrays free, in bytes.
CACHE_LIMIT = 2**30
# How often `hands run` samples the memory.
SAMPLE_SECONDS = 60.0
# How long a sample waits for MLX's split behind the work the MLX thread has: one model's piece is a third of a second, a
# load a few seconds.
SPLIT_SECONDS = 10.0
SAMPLED = "memory.sampled"


def limit_cache(on: OnMLX) -> int:
    """Bound MLX's cache of freed buffers at CACHE_LIMIT, for every model the process runs on MLX, and say the bound
    it had before."""
    import mlx.core as mx

    return mx.set_cache_limit(CACHE_LIMIT)


def mlx_held(on: OnMLX) -> Mapping[str, float]:
    """MLX's split of the GPU memory it holds: its live arrays, and its cache of freed buffers."""
    import mlx.core as mx

    return {
        "mlx_active_mb": footprint.megabytes(mx.get_active_memory()),
        "mlx_cache_mb": footprint.megabytes(mx.get_cache_memory()),
    }


class Sampler:
    """The run's memory, sampled as one `memory.sampled` event at a time: the footprint and the MLX work waiting, now, and
    MLX's split, as the MLX thread reads it, or that it did not within SPLIT_SECONDS. A footprint the kernel refuses is on
    the event as `footprint_error`. A piece of MLX work still running that an earlier sample saw running has run at least
    since that sample, on this sampler's clock: `mlx_running_seconds`, so a hung piece shows its age within a sample. A split the thread has yet to answer is the one the next sample waits on, never asked
    for again, so the sampler keeps one piece of work waiting there at most, however long the thread is held; one the
    thread answers after its sample gave up is let go of, so every split an event says was read as that sample waited."""

    def __init__(
        self,
        clock: Clock,
        record: Record,
        read: Callable[[], int] = footprint.footprint,
        held: Callable[[OnMLX], Mapping[str, Fact]] = mlx_held,
        serving: Callable[[], Serving] = mlxthread.serving,
    ) -> None:
        self._clock = clock
        self._record = record
        self._read = read
        self._held = held
        self._serving = serving
        # The piece of MLX work running when a sample first saw it, by the count of pieces begun, and when.
        self._seen: tuple[int, float] | None = None
        # The split last asked of the MLX thread, until a sample has its answer.
        self._asked: asyncio.Future[Mapping[str, Fact]] | None = None

    async def keep_sampling(self) -> None:
        """Sample now and SAMPLE_SECONDS after each sample ends, until cancelled."""
        while True:
            await self.sample()
            await self._clock.sleep(SAMPLE_SECONDS)

    def _seen_running(self, serving: Serving) -> tuple[int, float] | None:
        """The piece running and when a sample first saw it: one an earlier sample saw has run at least since then, which
        the event says."""
        match self._seen, serving:
            case _, Serving(running=False):
                return None
            case (seen, since), Serving(begun=now) if seen == now:
                annotate(mlx_running_seconds=round(self._clock.now() - since, 3))
                return seen, since
            case _:
                return serving.begun, self._clock.now()

    async def sample(self) -> None:
        with unit(SAMPLED, self._record, begun(self._clock)):
            serving = self._serving()
            annotate(**footprint.size(footprint.measured(self._read)), mlx_waiting=serving.waiting)
            self._seen = self._seen_running(serving)
            if self._asked is not None and self._asked.done():
                # Answered after the sample that asked for it gave up: its split is old, so it is dropped and asked for
                # again, and a failure in it is this sample's.
                self._asked.result()
                self._asked = None
            if self._asked is None:
                self._asked = mlxthread.settles(self._held)
            bound = self._clock.timeout(SPLIT_SECONDS)
            try:
                async with bound:
                    # Shielded: the bound ends this sample's wait, and the split stays asked for the next.
                    split = await asyncio.shield(self._asked)
            except TimeoutError:
                annotate(mlx_split_error=f"the MLX thread did not answer in {SPLIT_SECONDS:g} s")
            else:
                self._asked = None
                annotate(**split)
