"""`hands enroll`, `hands unenroll`, and `hands join`: a hub admitting a host, ending its access, and a host joining
the hub whose enrollment printed its code."""

import sys
from collections.abc import Callable
from datetime import datetime

from hands.clock import Clock
from hands.daemon import exits, restart
from hands.sessions import heartbeat
from hands.sessions.enrollment import (
    HUB_PORT,
    Joined,
    enroll,
    hub_address,
    hub_identity,
    join_code,
    parsed_join_code,
    unenroll,
    write_joined,
)
from hands.sessions.home import Home
from hands.sessions.hostreport import HostName, host_name
from hands.sessions.liveness import SWEEP_SECONDS
from hands.sessions.payload import Rejected
from hands.sessions.processes import Processes
from hands.sessions.wide import annotate


def enroll_host(clock: Clock, home: Home, name: str, hub: str | None, own: HostName, hostname: str) -> exits.Exit:
    """Enroll the host `name`, and print the code it joins with: reached at `hub`, or at this machine's `hostname`."""
    try:
        host = host_name(name)
        address = hub_address(hub if hub is not None else f"{hostname}:{HUB_PORT}")
        # [LAW:no-ambient-temporal-coupling] the certificate is read before the token is placed, so a hub whose identity
        # cannot be read enrolls no host that no code was printed for.
        certificate = hub_identity(clock, home).certificate
        token = enroll(clock, home, host, own)
    except (Rejected, OSError) as error:
        return _refused(error)
    code = join_code(Joined(address, host, token, certificate))
    print(f"{host} is enrolled. On {host}, run `hands join` and paste this code:\n\n{code}\n")
    print(
        f"Then run `hands host` there. The code admits {host} to this hub, reached at {address}, until `hands unenroll {host}`; keep it to yourself."
    )
    return 0


def unenroll_host(home: Home, name: str) -> exits.Exit:
    try:
        host = host_name(name)
        removed = unenroll(home, host)
    except Rejected as error:
        return _refused(error)
    if not removed:
        return _refused(Rejected(f"{host} is not enrolled at this hub"))
    print(
        f"{host} is no longer enrolled: a hub that is running closes its connection within {SWEEP_SECONDS:.0f}s, and admits it no more."
    )
    return 0


def join_hub(
    home: Home, pasted: Callable[[], bytes], processes: Processes, now: Callable[[], datetime], wait: Callable[[], None]
) -> exits.Exit:
    """Join the hub whose join code `pasted` reads: never an argument, since every argument is on the command's event,
    in the shell's history, and in `ps`. A host's agent running here is started again onto it, waiting as `hands
    restart` waits (`now`, `wait`)."""
    try:
        joined = parsed_join_code(pasted())
        write_joined(home, joined)
    except (Rejected, OSError) as error:
        return _refused(error)
    print(f"This host joined the hub at {joined.address} as {joined.host}.")
    match heartbeat.look(processes, home.status, now()):
        case (
            heartbeat.Up(status=heartbeat.Status(writer=heartbeat.Run(), pid=pid))
            | heartbeat.Unresponsive(status=heartbeat.Status(writer=heartbeat.Run(), pid=pid))
        ):
            # The home is a hub's while hands runs on it: a host's agent starts only on a home no hands holds.
            print(
                f"hands holds this home as pid {pid}, and a host's agent runs only where no hands does: once it stops, run `hands host` here to report this host's sessions to the hub."
            )
            return 0
        # [LAW:one-source-of-truth] an agent reads the hub this home joined as it starts, and holds it: one running here
        # is started again, so the hub it reports to is the one just written, its token among it. A heartbeat that cannot
        # be read is never taken for none running: the restart refuses it, and what to do is said.
        case (
            heartbeat.Up(status=heartbeat.Status(writer=heartbeat.HostAgent()))
            | heartbeat.Unresponsive(status=heartbeat.Status(writer=heartbeat.HostAgent()))
            | heartbeat.Unreadable()
        ):
            outcome = restart.restart(processes, home, now, wait)
            annotate(restart=outcome)
            line = restart.said(outcome, now())
            match outcome:
                case restart.Restarted():
                    print(line)
                    return 0
                case restart.NotRunning() | restart.NotBack():
                    why = f"{line} Until it starts again it may report to the hub joined before: `hands restart` here once it runs, or `hands host` if it does not."
                    print(f"hands: {why}", file=sys.stderr)
                    return exits.Failed(1, why)
        case _:
            print("Run `hands host` here to report its sessions to it.")
            return 0


def pasted_code() -> bytes:
    """The join code, as pasted at this terminal or piped in: its bytes, which `parsed_join_code` reads."""
    if sys.stdin.isatty():
        print("Paste the code `hands enroll` printed on the hub, then press Return:", file=sys.stderr)
        return sys.stdin.buffer.readline()
    return sys.stdin.buffer.read()


def _refused(error: Rejected | OSError) -> exits.Exit:
    # [LAW:no-silent-failure] a home that cannot be read or written is said as a refusal is, never as a traceback.
    match error:
        case Rejected():
            why = str(error)
        case OSError():
            why = f"{type(error).__name__}: {error}"
    print(f"hands: {why}", file=sys.stderr)
    return exits.Failed(1, why)
