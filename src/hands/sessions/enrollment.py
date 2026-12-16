"""Which hosts a hub admits, the identity its hosts know it by, and the code a host joins it with.

A hub enrolls a host by name (`hands enroll`), which makes the token that host is admitted on and prints a join code:
the hub's address, the host's name and token, and the hub's certificate. The host joins with the code (`hands join`) and
trusts that certificate alone, so it reaches the hub at any address it can, on the LAN or a tailnet, and no other
machine can pose as the hub to it.
"""

import base64
import binascii
import datetime
import ipaddress
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.types import PublicKeyTypes
from cryptography.x509.oid import NameOID

from hands.clock import Clock
from hands.sessions.authority import signed
from hands.sessions.connect import host_port
from hands.sessions.files import place_new, replace_whole
from hands.sessions.home import HUB_PORT as HUB_PORT, Home
from hands.sessions.hostreport import HostName, host_name
from hands.sessions.payload import Payload, Rejected

# Where the hub listens for its hosts: every interface, of every address family, so every address a join code can name,
# an IPv6 one among them, is one it is heard at; on the port beside the display route's 47615 and the phone's 47616.
HUB_HOST = None
# Where a host connects to its hub, under its own name.
HOSTS_ROUTE = "/hands/hosts/{name}"
# The header a host names each connection by, so the hub's event of it and the host's own carry one id.
CONNECTION_HEADER = "Hands-Connection"
# How long the hub's identity lasts: every host that joined trusts it alone, so a new one is every host joined again.
IDENTITY_DAYS = 3653
# How long before it is made the hub's identity is valid from, for a host whose clock is behind the hub's.
_IDENTITY_EARLY = datetime.timedelta(days=1)

# The token a host is admitted on, as the hub's store holds it and a join code carries it.
Token = NewType("Token", str)


def own_host(hostname: str) -> HostName:
    """The name a hub's own host goes by, from the machine's hostname: its first label, made one a hub enrolls. Never
    refused, since `hands run` starts whatever its machine is called."""
    label = re.sub(r"[^a-z0-9-]+", "-", hostname.split(".")[0].lower()).strip("-")[:63].strip("-")
    return host_name(label or "hub")


def _token_file(home: Home, host: HostName) -> Path:
    return home.hosts / f"{host}.token"


def enroll(clock: Clock, home: Home, host: HostName, own: HostName) -> Token:
    """Enroll `host`, and the token it is admitted on; raises Rejected for the hub's own name, or one enrolled already."""
    if host == own:
        raise Rejected(f"{host} is this hub's own name, and its own sessions reach it already")
    token = Token(clock.token(32))
    if not place_new(_token_file(home, host), token, 0o600):
        raise Rejected(
            f"{host} is enrolled already: `hands unenroll {host}` ends its access, and it can be enrolled again after"
        )
    return token


def unenroll(home: Home, host: HostName) -> bool:
    """End `host`'s access: whether it was enrolled. A hub that is running closes its connection within a sweep. Raises
    Rejected for an enrollment that cannot be removed, which stands as it was."""
    path = _token_file(home, host)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise Rejected(
            f"cannot remove {host}'s enrollment at {path}, which stands as it was: {type(error).__name__}: {error}"
        ) from error
    return True


@dataclass(frozen=True)
class NotEnrolled:
    """The hub's store holds no enrollment of the host."""


@dataclass(frozen=True)
class UnreadEnrollment:
    """The hub's store holds an enrollment of the host it cannot read, and why: the hub's fault, which admits no one."""

    why: str


Enrollment = Token | NotEnrolled | UnreadEnrollment


def enrolled(home: Home) -> Callable[[HostName], Enrollment]:
    """The token each host is enrolled with, read from the hub's store as it is asked."""

    def enrollment(host: HostName) -> Enrollment:
        path = _token_file(home, host)
        try:
            held = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return NotEnrolled()
        except (OSError, UnicodeDecodeError) as error:
            return UnreadEnrollment(f"{path}: {error}")
        # [LAW:parse-dont-validate] a blank token would admit a host that carries none.
        return Token(held) if held else UnreadEnrollment(f"{path} holds no token")

    return enrollment


@dataclass(frozen=True)
class HubIdentity:
    """The hub's identity, read whole: the file its hosts' server is shown by, holding a certificate and the key it was
    made with, and the certificate alone, which a join code carries."""

    path: Path
    certificate: str  # PEM


def hub_identity(clock: Clock, home: Home) -> HubIdentity:
    """The hub's certificate, and the key it is shown with, in one file: made once, by whichever of `hands run` and
    `hands enroll` asks first, and kept for IDENTITY_DAYS. Apart from the phone's, which is made again before it ends.

    [LAW:parse-dont-validate] read once, here, for every reader: raises Rejected for a file that holds no certificate
    and the key it was made with, so no code is printed for a hub that cannot be shown by it."""
    path = home.hosts / "hub.pem"
    try:
        # Of two made at once, or one made where one is already, the first stands, its key and its certificate together.
        _ = place_new(path, _made(clock), 0o600)
        held = path.read_bytes()
        certificate = x509.load_pem_x509_certificate(held)
        key = serialization.load_pem_private_key(held, password=None)
    except OSError as error:
        raise Rejected(f"{path} cannot be made or read: {error}") from error
    except (ValueError, TypeError) as error:
        raise Rejected(f"{path} holds no certificate and key the hub can be known by: {error}; {_REMADE}") from error
    if _public(key.public_key()) != _public(certificate.public_key()):
        raise Rejected(f"{path} holds a key that is not its certificate's, so the hub cannot be known by it; {_REMADE}")
    return HubIdentity(path, certificate.public_bytes(serialization.Encoding.PEM).decode())


# What mends an identity that is no certificate and its key, said with it to whichever command read it.
_REMADE = "once it is removed, the hub makes one anew, and every host joins again"


def _public(key: PublicKeyTypes) -> bytes:
    return key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def _made(clock: Clock) -> str:
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "hands hub")])
    made = signed(
        clock, name, private.public_key(), name, private, (), _IDENTITY_EARLY, datetime.timedelta(days=IDENTITY_DAYS)
    )
    # The certificate first, so a reader of the first PEM block reads it; the key after it, for the server's chain.
    return (
        made.public_bytes(serialization.Encoding.PEM)
        + private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    ).decode()


@dataclass(frozen=True)
class HubAddress:
    """Where a host reaches its hub: a name or an address, an IPv6 one bare, and a port."""

    host: str
    port: int

    def __str__(self) -> str:
        return host_port(self.host, self.port)


def hub_address(text: str, *, default_port: int = HUB_PORT) -> HubAddress:
    """[LAW:parse-dont-validate] a hub's address as host:port or [IPv6]:port, or a host or an IPv6 address alone at
    the hub’s own port."""
    host, port = _split(text, default_port)
    if not host:
        raise Rejected(f"a hub's address names its host: {text!r}")
    try:
        number = int(port)
    except ValueError:
        raise Rejected(f"a hub's port is a number: {text!r}") from None
    if not 0 < number < 65536:
        raise Rejected(f"a hub's port is between 1 and 65535: {text!r}")
    return HubAddress(host, number)


def _split(text: str, default_port: int) -> tuple[str, str]:
    """The host and the port `text` names, an IPv6 address out of its brackets, and the supplied port where it names none."""
    if text.startswith("["):
        inside, bracket, after = text[1:].partition("]")
        if not bracket or (after and not after.startswith(":")):
            raise Rejected(f"an IPv6 address in brackets is followed by its port alone: {text!r}")
        return _ipv6(inside, text), after[1:] if after else str(default_port)
    if text.count(":") > 1:
        # Written without brackets, an IPv6 address names no port.
        return _ipv6(text, text), str(default_port)
    host, colon, port = text.partition(":")
    return host, port if colon else str(default_port)


def _ipv6(host: str, text: str) -> str:
    try:
        _ = ipaddress.IPv6Address(host)
    except ValueError as error:
        raise Rejected(f"a hub's address names no IPv6 address: {text!r}: {error}") from None
    return host


@dataclass(frozen=True)
class Joined:
    """The hub a host joined: where the host reaches it, the host's name and token there, and the certificate the hub
    is known by."""

    address: HubAddress
    host: HostName
    token: Token
    certificate: str  # PEM


def join_code(joined: Joined) -> str:
    """The code a host joins with, as `hands enroll` prints it: one line, nothing in it the shell reads."""
    return base64.urlsafe_b64encode(json.dumps(_fields(joined)).encode()).decode().rstrip("=")


def parsed_join_code(code: bytes) -> Joined:
    """[LAW:parse-dont-validate] the code as it arrives, bytes and all: what is not the ASCII a code is written in is
    refused here, as the rest is."""
    try:
        stripped = code.decode("ascii").strip()
        raw = base64.urlsafe_b64decode(stripped + "=" * (-len(stripped) % 4))
    except (binascii.Error, ValueError) as error:
        raise Rejected(f"not a join code: {error}") from error
    return _joined(Payload.parse(raw))


def write_joined(home: Home, joined: Joined) -> None:
    # Readable by the user alone: it holds the token the hub admits this host on.
    replace_whole(home.hub, json.dumps(_fields(joined)), 0o600)


def read_joined(home: Home) -> Joined | None:
    """The hub this host joined, or None where it joined none; raises Rejected for a file that cannot be read or does not
    parse."""
    try:
        raw = home.hub.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise Rejected(f"{home.hub} cannot be read: {error}") from error
    try:
        return _joined(Payload.parse(raw))
    except Rejected as error:
        raise Rejected(f"{home.hub} names no hub hands can reach: {error}") from error


def _fields(joined: Joined) -> dict[str, object]:
    return {
        "address": str(joined.address),
        "host": joined.host,
        "token": joined.token,
        "certificate": joined.certificate,
    }


def _joined(fields: Payload) -> Joined:
    token = fields.text("token")
    if not token:
        raise Rejected("a join code carries the token the hub admits the host on")
    certificate = fields.text("certificate")
    try:
        _ = x509.load_pem_x509_certificate(certificate.encode())
    except ValueError as error:
        raise Rejected(f"a join code carries the hub's certificate: {error}") from error
    return Joined(hub_address(fields.text("address")), host_name(fields.text("host")), Token(token), certificate)
