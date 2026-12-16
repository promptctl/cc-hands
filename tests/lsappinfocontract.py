"""What hands relies on of lsappinfo, as LaunchServices' read asks it, as one contract held to two parties: every recorded
answer front()'s tests run on (fakelsappinfo.py), in `make check` (test_lsappinfo_contract.py), and the Mac's own
lsappinfo, outside (test_lsappinfo_contract_mac.py). The cases are written once, here, and each of those modules runs them
against its own `world`, so an answer recorded that the real lsappinfo no longer gives fails the outside run, and it is
recorded again."""

from typing import Protocol

import pytest

from hands.core.front import FrontUnread
from hands.sessions.child import Children
from hands.sessions.launchservices import Launched, launched_as, launched_in_front

# A serial LaunchServices gives no app: counter 0. lsappinfo reads a serial by its counter, so ASN:0x0-0x1: reads as
# loginwindow's ASN:0x0-0x1001:, and an arbitrary serial may name an app that is running.
UNKNOWN = "ASN:0x0-0x0:"


class World(Protocol):
    @property
    def children(self) -> Children:
        """What runs lsappinfo."""
        ...

    def known(self, pid: int) -> tuple[str | None, str | None] | None:
        """The bundle id and name a second reader of LaunchServices knows the app running as `pid` by; none where it
        knows of no app running as `pid`."""
        ...


class LsappinfoContract:
    async def test_the_app_read_in_front_is_the_app_a_second_reader_knows_by_its_pid(self, world: World) -> None:
        # Held by the pid read, so the front changing between the two reads changes nothing.
        match await launched_in_front(world.children):
            case Launched(pid=pid, bundle=bundle, name=name):
                assert world.known(pid) == (bundle, name), f"the app read in front runs as pid {pid}"
            case unread:
                pytest.fail(f"nothing read in front: {unread}")

    async def test_a_serial_no_app_has_is_read_as_no_app(self, world: World) -> None:
        match await launched_as(world.children, UNKNOWN):
            case FrontUnread(reason=reason):
                assert reason.startswith(f"lsappinfo did not say which app {UNKNOWN} is: ")
            case read:
                pytest.fail(f"read as {read}")
