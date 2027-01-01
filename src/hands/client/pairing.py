"""A pasted talk-page link becomes a pairing only once the hub can accept its credential."""

import ssl
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

import aiohttp

from hands.clock import Clock
from hands.core.bearer import bearer
from hands.voice.pairing import GRANT_PREFIX, JOIN_PREFIX, REDEEM

_FRESH_LINK = (
    "On the Mac running the hub, choose Connect phone. Disconnect the existing pairing if shown, "
    "then copy a fresh link into Pair with Hub."
)


@dataclass(frozen=True)
class Pairing:
    origin: str
    token: str = field(repr=False)

    @staticmethod
    def read(link: str) -> "Pairing":
        """Read a saved pairing or the direct link used by the call diagnostic."""
        parsed = read_link(link)
        if isinstance(parsed, InvitationLink):
            raise ValueError(f"This link contains an invitation that still needs to be paired. {_FRESH_LINK}")
        return parsed

    @property
    def recovery(self) -> str | None:
        if self.token.startswith(GRANT_PREFIX):
            return f"The hub no longer recognizes this pairing. {_FRESH_LINK}"
        return None


@dataclass(frozen=True)
class InvitationLink:
    origin: str
    code: str = field(repr=False)


type PairingLink = Pairing | InvitationLink


def read_link(link: str) -> PairingLink:
    value = link.strip()
    try:
        url = urlsplit(value)
        port = url.port
        host = url.hostname
    except ValueError:
        raise ValueError("Paste the HTTPS talk-page link printed by hands phone.") from None
    if (
        url.scheme != "https"
        or not host
        or port == 0
        or url.username is not None
        or url.password is not None
        or url.query
        or url.path not in ("", "/")
        or not url.fragment
        or not url.fragment.isascii()
        or any(ord(c) < 33 or ord(c) == 127 for c in value)
        or "\\" in value
    ):
        raise ValueError("Paste the HTTPS talk-page link, including its private fragment, from hands phone.")
    origin = f"https://{url.netloc}"
    if url.fragment.startswith(JOIN_PREFIX):
        return InvitationLink(origin, url.fragment)
    return Pairing(origin, url.fragment)


def hub_trust(authority: Path) -> ssl.SSLContext:
    trusted = ssl.create_default_context()
    if authority.is_file():
        trusted.load_verify_locations(cafile=authority)
    return trusted


class _Reply(Protocol):
    def text(self) -> Awaitable[str]: ...


async def _redeemed(link: InvitationLink, trusted: ssl.SSLContext, clock: Clock) -> Pairing:
    try:
        async with (
            clock.timeout(15),
            aiohttp.ClientSession() as client,
            client.post(
                link.origin + REDEEM, ssl=trusted, allow_redirects=False,
                headers={"Authorization": bearer(link.code)},
            ) as response,
        ):
            if response.status == 401:
                raise ValueError(f"The invitation is no longer available. {_FRESH_LINK}")
            if response.status != 200:
                raise RuntimeError(f"The hub refused the invitation (HTTP {response.status}). {_FRESH_LINK}")
            reply: _Reply = response
            token = (await reply.text()).strip()
    except (TimeoutError, aiohttp.ClientError) as error:
        raise RuntimeError(f"Couldn't finish pairing with {link.origin}. {_FRESH_LINK}") from error
    if not token.startswith(GRANT_PREFIX) or len(token) == len(GRANT_PREFIX) or not token.isascii() or any(
        ord(char) < 33 or ord(char) == 127 for char in token
    ):
        raise RuntimeError(f"The hub did not return a pairing credential. {_FRESH_LINK}")
    return Pairing(link.origin, token)


async def save_pairing(
    link: PairingLink, save: Callable[[Pairing], None], authority: Path, clock: Clock,
) -> Pairing:
    """Save a direct pairing or redeem the invitation before touching the existing pairing."""
    if isinstance(link, Pairing):
        save(link)
        return link
    pairing = await _redeemed(link, hub_trust(authority), clock)
    try:
        save(pairing)
    except (RuntimeError, OSError) as error:
        raise RuntimeError(f"The hub paired successfully, but Hands Client couldn't save it. {error} {_FRESH_LINK}") from error
    return pairing
