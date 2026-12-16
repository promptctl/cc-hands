"""The installed hand's private code and the live listener that can withdraw it."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import segno

from hands.daemon.diagnostics import Inspection
from hands.daemon.guidance import Page
from hands.daemon.service import Observed
from hands.voice.pairing import Invitation, Paired


@dataclass(frozen=True, kw_only=True)
class Code(Inspection):
    image: bytes = field(repr=False)
    expires: datetime


def qr(link: str) -> bytes:
    return segno.make(link, error="m").png_data_uri(scale=6).split(",", 1)[1].encode("ascii")


def page(
    owner: Observed, result: Invitation | Paired | None, back: Callable[[], Page],
    again: Callable[[], Page], withdraw: Callable[[str], Page], *, index: int = 0,
) -> Inspection:
    if result is None:
        return Inspection(
            "Phone disconnected", "The old link and its access have ended.", "Show new code", again,
            ("Back to Hands", back), owner=owner,
        )

    def revoke() -> Page:
        return withdraw(result.reference)

    if isinstance(result, Paired):
        return Inspection(
            "Phone paired",
            "Tap Connect in the paired tab to talk. Close that tab to return audio to the Mac. "
            "To switch phones, change Wi-Fi or replace a closed tab, disconnect and scan a new code.",
            "Back to Hands", back, ("Disconnect and revoke", revoke), owner=owner,
        )

    def next_address() -> Page:
        return page(owner, result, back, again, withdraw, index=index + 1)

    links = result.links
    more = index + 1 < len(links)
    return Code(
        "Scan with your phone’s camera",
        f"Scan once before {result.expires.astimezone():%X}, then tap Connect. Use the same Wi-Fi or Tailscale "
        "and keep your Mac awake with sessions open.\n\nAnyone with the link can talk to your sessions. "
        "Close this window before sharing your screen. Closing leaves access in place.",
        "Try another address" if more else "Hide code", next_address if more else back, ("Disconnect and revoke", revoke),
        owner=owner, image=qr(links[index]), expires=result.expires,
    )
