"""Which sessions are running, from their membership files and the OS: silence is never evidence."""

from collections.abc import Collection, Mapping

from loguru import logger

from hands.core.events import Attached, Died, MovedOn, Observed
from hands.core.session import Membership, SessionId
from hands.sessions.home import Home
from hands.sessions.membership import Recorded, Unreadable, holders, naming, recorded, remove_ended_membership, running
from hands.sessions.processes import Processes
from hands.sessions.registry import Sessions

# How late a session whose process died, or one that started unheard, is noticed.
SWEEP_SECONDS = 2.0

# Sessions listed while their files were missing at one sweep, which the next one may conclude have ended.
Unfiled = frozenset[SessionId]


async def sweep(processes: Processes, home: Home, sessions: Sessions, unfiled_before: Unfiled) -> Unfiled:
    """Apply what the files and the process table say now: a running session is attached, an ended one ends and its file goes."""
    # [LAW:no-ambient-temporal-coupling] taken before the directory is read: a session joins only after its shim
    # has written its file, so one that joins while the sweep runs is never taken for a session whose file is gone.
    listed = sessions.live_members()
    records, unreadable = recorded(home)
    for file in unreadable:
        _remove_unreadable(file)
    started = processes.starts({record.membership.pid for record in records})
    seen_all, unfiled = observations(listed, records, started, unfiled_before)
    for seen in seen_all:
        await sessions.apply(seen)
        match seen:
            case Died(membership=membership) | MovedOn(membership=membership):
                _ = remove_ended_membership(home, membership)
            case Attached():
                pass
    return unfiled


async def keep_sweeping(processes: Processes, home: Home, sessions: Sessions, period: float) -> None:
    """Sweep now and once a period after, until cancelled. The period is how late a closed terminal is heard."""
    unfiled: Unfiled = frozenset()
    while True:
        unfiled = await sweep(processes, home, sessions, unfiled)
        await sessions.clock.sleep(period)


def observed(processes: Processes, home: Home, membership: Membership) -> Observed:
    """What the files and the OS say of one session now, judged as a sweep judges it."""
    # [LAW:single-enforcer] the sweep's own judgement, of only the files naming the session's pid: they alone say which
    # session that process holds. Judged as a session already unfiled, so a file that is gone says so now.
    seen, _ = observations([membership], *naming(processes, home, membership.pid), frozenset({membership.id}))
    return next(observation for observation in seen if observation.membership.id == membership.id)


def live(processes: Processes, home: Home) -> tuple[list[Membership], list[Unreadable]]:
    """The sessions running now, and the membership files that do not parse; nothing is removed."""
    records, unreadable = recorded(home)
    # [LAW:single-enforcer] a session is running when the sweep would attach it, and by no other test.
    seen, _ = observations((), records, processes.starts({record.membership.pid for record in records}), frozenset())
    return [observed.membership for observed in seen if isinstance(observed, Attached)], unreadable


def observations(
    listed: Collection[Membership], records: Collection[Recorded], started: Mapping[int, float], unfiled_before: Unfiled
) -> tuple[list[Observed], Unfiled]:
    """What each file, and each listed session whose file stayed gone, says about its session; and which listed sessions have no file now."""
    # One process holds one session.
    held = holders(records, started)
    on_file = {record.membership.id for record in records}
    unfiled = [membership for membership in listed if membership.id not in on_file]
    return [
        # A file whose own process is not running holds nothing, even when a later session took its pid.
        *(
            _observed(record.membership, held.get(record.membership.pid) if running(record, started) else None)
            for record in records
        ),
        # The shim removes a session's file before it posts SessionEnd, so a listed session with no file has ended. It is
        # judged only once its file was also gone a sweep ago, so the end hook, which lands in milliseconds, says how.
        *(_observed(membership, held.get(membership.pid)) for membership in unfiled if membership.id in unfiled_before),
    ], frozenset(membership.id for membership in unfiled)


def _observed(membership: Membership, holder: Membership | None) -> Observed:
    match holder:
        case None:
            # No running process holds a session under this pid, so this session's process is gone.
            return Died(membership)
        case Membership(id=held) if held == membership.id:
            return Attached(membership)
        case Membership():
            return MovedOn(membership)


def _remove_unreadable(file: Unreadable) -> None:
    try:
        # A shim that rewrote the file since it was read wrote a good one, which stays.
        if file.path.read_bytes() != file.raw:
            return
    except FileNotFoundError:
        return
    # [LAW:no-silent-failure] said once, as it is removed, rather than every sweep.
    logger.error(f"removing the membership file {file.path}, which names no session hands can attach: {file.error}")
    file.path.unlink(missing_ok=True)
