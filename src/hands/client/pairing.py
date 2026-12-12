"""A talk-page link becomes a private credential and a separate HTTPS origin."""

from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Pairing:
    origin: str
    token: str = field(repr=False)

    @classmethod
    def read(cls, link: str) -> "Pairing":
        try:
            url = urlsplit(link.strip())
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
            or any(ord(c) < 33 or ord(c) == 127 for c in link.strip())
            or "\\" in link
        ):
            raise ValueError("Paste the HTTPS talk-page link, including its private fragment, from hands phone.")
        return cls(f"https://{url.netloc}", url.fragment)
