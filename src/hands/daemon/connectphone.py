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
    again: Callable[[], Page], withdraw: Callable[[str], Page],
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
    return Code(
        "Scan with your phone’s camera",
        f"Scan once before {result.expires.astimezone():%X}, then tap Connect. Keep both devices on the same Wi-Fi "
        "and your Mac awake with sessions open.\n\nAnyone with the link can talk to your sessions. "
        "Hide the code before sharing your screen. Hiding leaves access in place.",
        "Hide code", back, ("Disconnect and revoke", revoke),
        owner=owner, image=qr(result.link), expires=result.expires,
    )
