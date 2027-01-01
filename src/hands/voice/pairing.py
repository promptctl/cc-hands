"""One outstanding invitation or one paired browser, owned by the running listener."""

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from hands.clock import Clock
from hands.core.bearer import bears
from hands.voice.phoneaddress import address_with_token

VALID_FOR = timedelta(minutes=5)
RESCAN = "This code is no longer available. On your Mac, choose Connect phone for a fresh code."
REDEEM = "/phone/join"
JOIN_PREFIX = "join."
GRANT_PREFIX = "phone."


@dataclass(frozen=True)
class Invitation:
    reference: str
    address: str
    expires: datetime
    code: str = field(repr=False)
    alternatives: tuple[str, ...] = ()

    @property
    def links(self) -> tuple[str, ...]:
        return tuple(address_with_token(url + "/", self.code) for url in (self.address, *self.alternatives))

    @property
    def link(self) -> str:
        return self.links[0]


@dataclass(frozen=True)
class Paired:
    reference: str


@dataclass(eq=False)
class Grant:
    """An offer or a call holds this object through negotiation and peer cleanup."""

    token: str = field(repr=False)
    active: bool = True


class Pairing:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.current: Invitation | Paired | None = None
        self.grant: Grant | None = None

    def invite(self, address: str, *alternatives: str) -> Invitation | Paired:
        current = self.current
        if isinstance(current, Paired):
            return current
        now = self.clock.wall()
        # [LAW:no-ambient-temporal-coupling] Adding a second route must not retire the QR already on screen.
        if current and now < current.expires and not {current.address, *current.alternatives}.isdisjoint((address, *alternatives)):
            self.current = replace(current, address=address, alternatives=alternatives)
            return self.current
        self.current = Invitation(
            self.clock.token(12), address, now + VALID_FOR, JOIN_PREFIX + self.clock.token(24), alternatives,
        )
        return self.current

    def redeem(self, authorization: str) -> Grant | None:
        invitation = self.current
        if not isinstance(invitation, Invitation) or self.clock.wall() >= invitation.expires:
            return None
        if not bears(authorization, invitation.code):
            return None
        # [LAW:no-ambient-temporal-coupling] The reference follows the scan. A button pressed as the
        # phone joins can withdraw that invitation and the access it just gave, never a later one.
        self.current = Paired(invitation.reference)
        self.grant = Grant(GRANT_PREFIX + self.clock.token(24))
        return self.grant

    def revoke(self, reference: str) -> Grant | None:
        if self.current is None or self.current.reference != reference:
            raise ValueError(RESCAN)
        self.current = None
        grant, self.grant = self.grant, None
        if grant is not None:
            grant.active = False
        return grant
