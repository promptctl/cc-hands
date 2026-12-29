"""Which sessions are running, from their membership files and the OS: silence is never evidence."""

from asyncio import to_thread
from collections.abc import Callable, Collection, Mapping

from loguru import logger

from hands.core.events import Attached, Died, Joined, Located, MovedOn, Observed
from hands.core.session import Membership, SessionId
from hands.sessions.home import Home
from hands.sessions.membership import Recorded, Unreadable, holders, naming, recorded, remove_ended_membership, running
from hands.sessions.ordinary import current as ordinary_current
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.registry import Sessions

# How late a session whose process died, or one that started unheard, is noticed.
SWEEP_SECONDS = 2.0

# Sessions listed while their files were missing at one sweep, which the next one may conclude have ended.
Unfiled = frozenset[SessionId]


type Discover = Callable[[], list[Recorded]]


def _combined(
    processes: Processes, records: list[Recorded], ordinary: list[Recorded]
) -> tuple[list[Recorded], dict[int, float]]:
    started = processes.starts({item.membership.pid for item in (*records, *ordinary)})
    # [LAW:no-ambient-temporal-coupling] An app hook that arrived during discovery has priority over the ordinary observation.
    held = holders(records, started)
    known = {member.id for member in held.values()}
    extra: dict[SessionId, Recorded] = {}
    for item in sorted(ordinary, key=lambda record: record.written_at):
        member = item.membership
        if running(item, started) and member.pid not in held and member.id not in known:
            extra[member.id] = item
    return [*(item for item in records if item.membership.id not in extra), *extra.values()], started


async def sweep(
    processes: Processes, home: Home, sessions: Sessions, unfiled_before: Unfiled, discover: Discover | None = None
) -> Unfiled:
    """Apply what the files and the process table say now: a running session is attached, an ended one ends and its file goes."""
    # [LAW:no-ambient-temporal-coupling] taken before the directory is read: a session joins only after its shim
    # has written its file, so one that joins while the sweep runs is never taken for a session whose file is gone.
    listed = sessions.live_members()
    ordinary = await to_thread(discover) if discover else []
    records, unreadable = recorded(home)
    for file in unreadable:
        _remove_unreadable(file)
    combined, started = _combined(processes, records, ordinary)
    # A resumed ordinary session may have superseded a dead app record under the same ID.
    superseded = {item.membership.id for item in combined if item.membership.ordinary}
    for item in records:
        if item.membership.id in superseded:
            _ = remove_ended_membership(home, item.membership)
    seen_all, unfiled = observations(listed, combined, started, unfiled_before)
    for seen in seen_all:
        member = seen.membership
        if isinstance(seen, Attached) and member.ordinary is not None:
            current = sessions.live_session(member.id)
            if current is None or current.membership.pid != member.pid:
                await sessions.apply(Joined(member, "resume") if sessions.membership(member.id) else seen)
            elif current.membership.ordinary and current.membership.transcript != member.transcript:
                await sessions.apply(Located(member))
            continue
        await sessions.apply(seen)
        match seen:
            case Died(membership=membership) | MovedOn(membership=membership):
                if membership.ordinary is None:
                    _ = remove_ended_membership(home, membership)
            case Attached():
                pass
    return unfiled


async def keep_sweeping(
    processes: Processes, home: Home, sessions: Sessions, period: float, discover: Discover | None = None
) -> None:
    """Sweep now and once a period after, until cancelled. The period is how late a closed terminal is heard."""
    unfiled: Unfiled = frozenset()
    while True:
        unfiled = await sweep(processes, home, sessions, unfiled, discover)
        await sessions.clock.sleep(period)


def observed(processes: Processes, home: Home, membership: Membership) -> Observed:
    """What the files and the OS say of one session now, judged as a sweep judges it."""
    # [LAW:single-enforcer] the sweep's own judgement, of only the files naming the session's pid: they alone say which
    # session that process holds. Judged as a session already unfiled, so a file that is gone says so now.
    if membership.ordinary is not None:
        try:
            record = ordinary_current(membership, membership.ordinary)
        except Rejected as error:
            raise OSError("Claude Code has not finished reporting the current session.") from error
        holder = record.membership if record and running(record, processes.starts({membership.pid})) else None
        return _observed(membership, holder)
    seen, _ = observations([membership], *naming(processes, home, membership.pid), frozenset({membership.id}))
    return next(observation for observation in seen if observation.membership.id == membership.id)


def live(
    processes: Processes, home: Home, ordinary: list[Recorded] | None = None
) -> tuple[list[Membership], list[Unreadable]]:
    """The sessions running now, and the membership files that do not parse; nothing is removed."""
    records, unreadable = recorded(home)
    # [LAW:single-enforcer] a session is running when the sweep would attach it, and by no other test.
    records, started = _combined(processes, records, ordinary or [])
    seen, _ = observations((), records, started, frozenset())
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
