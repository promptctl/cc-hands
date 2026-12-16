"""Where a phone reaches hands' page, and what it is reached with: this machine's tailnet name and LAN addresses, the
certificate shown under each, and the phone's token.

The phone's token is a secret kept in the home and carried in the fragment of the page's address, which a browser never
sends with the page's request.
"""

import contextlib
import datetime
import ipaddress
import json
import os
import shutil
import ssl
from dataclasses import dataclass
from pathlib import Path

import ifaddr
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from hands.clock import Clock
from hands.sessions import child, waitstatus
from hands.sessions.authority import signed
from hands.sessions.child import Children
from hands.sessions.files import place_new
from hands.sessions.home import PHONE_PORT as PHONE_PORT, Home
from hands.sessions.payload import Rejected

# All of this machine's IPv4 addresses, the LAN's and the tailnet's alike.
PHONE_HOST = "0.0.0.0"
# How long `tailscale` may take to say this machine's name and renew its certificate, which it does online when due.
TAILSCALE_TIMEOUT_SECONDS = 30.0
# Finder starts with only the bundled runtime and system tools. Scope this lookup to Tailscale.
APP_TAILSCALE_PATH = "/usr/local/bin:/opt/homebrew/bin"
# hands' own certificate is made again at a start this close to its end, rather than shown once it has ended.
RENEW_DAYS = 30


@dataclass(frozen=True)
class Tailnet:
    """This machine's name on the tailnet, and the certificate Tailscale issued for it, loaded: the context a phone
    asking for that name is shown, and the time that certificate ends."""

    name: str
    context: ssl.SSLContext
    not_after: datetime.datetime


@dataclass(frozen=True)
class Untailed:
    """Why hands has no tailnet name to serve the page under, in Tailscale's words or the certificate's."""

    reason: str
    disconnected: bool = False


async def tailnet_name(children: Children) -> str | Untailed:
    return await _tailnet_name(children, None)


async def _tailnet_name(children: Children, path: str | None) -> str | Untailed:
    """This machine's name on the tailnet, as Tailscale's own command says it."""
    status = await _tailscale(children, "status", "--json", path=path)
    match status:
        case Untailed():
            return status
        case bytes():
            pass
    try:
        described: object = json.loads(status)
    except ValueError as error:
        return Untailed(f"tailscale status said something that is not JSON: {error}")
    # [LAW:no-silent-failure] a certificate name is read only off a Tailscale connected to the tailnet; one that is not
    # says its state, whatever names it still lists.
    match described:
        case {"BackendState": "Running", "CertDomains": [str(name), *_]}:  # (the first name is all that is read)
            return name
        case {"BackendState": "Running"}:
            return Untailed("the tailnet has HTTPS certificates turned off, so Tailscale issues none for this machine")
        case {"BackendState": str(state)}:
            return Untailed(f"Tailscale is not connected to the tailnet: its state is {state}", disconnected=True)
        case _:
            return Untailed(f"tailscale status said no state of its own: {status[:200].decode(errors='replace')}")


async def tailnet(children: Children, home: Home) -> Tailnet | Untailed:
    """This machine's tailnet name and a current certificate for it, from Tailscale's own command."""
    path = APP_TAILSCALE_PATH if home.application else None
    name = await _tailnet_name(children, path)
    match name:
        case Untailed():
            return name
        case str():
            pass
    cert, key = home.phone / "tailnet.crt", home.phone / "tailnet.key"
    home.phone.mkdir(parents=True, exist_ok=True)
    # Tailscale keeps the certificate and renews it when it is due, so asking again is cheap.
    issued = await _tailscale(children, "cert", "--cert-file", str(cert), "--key-file", str(key), name, path=path)
    match issued:
        case Untailed():
            return issued
        case bytes():
            pass
    # [LAW:parse-dont-validate] a Tailnet is a pair that has loaded: one Tailscale wrote torn, or out of step, is Untailed.
    # Tailscale writes these files only when hands asks it to, so the chain loaded and the one read are the same.
    try:
        context = server_context(cert, key)
        ends = not_after(cert.read_bytes())
    except (OSError, ValueError) as error:
        return Untailed(f"the certificate tailscale cert wrote does not load: {error}")
    return Tailnet(name, context, ends)


def server_context(cert: Path, key: Path) -> ssl.SSLContext:
    """[LAW:one-source-of-truth] the one making of the context a phone's handshake is answered with."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def not_after(cert: bytes) -> datetime.datetime:
    """[LAW:one-source-of-truth] the one reading of when a PEM certificate ends."""
    return x509.load_pem_x509_certificate(cert).not_valid_after_utc


async def _tailscale(children: Children, subcommand: str, *arguments: str, path: str | None) -> bytes | Untailed:
    """What `tailscale subcommand` said, or why it said nothing."""
    # [LAW:one-source-of-truth] the one place the command is found: every asking runs the same tailscale.
    command = shutil.which("tailscale", path=path)
    if command is None:
        return Untailed("the tailscale command is not on the PATH")
    asked = f"tailscale {subcommand}"
    ran = await children.run(command, subcommand, *arguments, limit=TAILSCALE_TIMEOUT_SECONDS)
    match ran:
        case child.Ran(ending=waitstatus.Exited(code=0), out=out):
            return out.data
        case child.Ran() | child.NeverStarted() | child.Unreaped() | child.Lost():
            return Untailed(f"{asked} {child.said(ran)}")


def _private(clock: Clock, path: Path, data: bytes) -> Path:
    """`data` written whole to a new file beside `path`, readable by the user alone, for a rename or a link to put in
    place: a file of the phone's is never seen half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written = path.with_name(f".{path.name}.{clock.token(4)}")
    with os.fdopen(os.open(written, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(data)
    return written


def own_certificate(clock: Clock, home: Home) -> tuple[Path, Path]:
    """The certificate hands shows under any address but its tailnet name: made once, kept in the home, and made
    again at a start that finds it within RENEW_DAYS of its end."""
    cert, key = home.phone / "own.crt", home.phone / "own.key"
    now = clock.wall()
    if cert.exists() and key.exists():
        ends = not_after(cert.read_bytes())
        if ends - now > datetime.timedelta(days=RENEW_DAYS):
            return cert, key
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "hands")])
    made = signed(
        clock,
        name,
        private.public_key(),
        name,
        private,
        (
            (
                x509.SubjectAlternativeName(
                    [x509.DNSName("hands"), x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]
                ),
                False,
            ),
        ),
        datetime.timedelta(days=1),
        # As long as a browser lets a certificate it was asked to accept live; a new one is a new prompt on the phone.
        datetime.timedelta(days=397),
    )
    # The key goes in first: a start stopped between the two leaves the old certificate, near its end, which the next
    # start makes again, key and all.
    os.replace(
        _private(
            clock,
            key,
            private.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            ),
        ),
        key,
    )
    os.replace(_private(clock, cert, made.public_bytes(serialization.Encoding.PEM)), cert)
    return cert, key


def phone_token(clock: Clock, home: Home) -> str:
    """The phone's token: made once, by whichever of hands and `hands phone` asks first, kept in the home, readable by the
    user alone; raises Rejected where the file holds none."""
    path = home.phone / "token"
    # [LAW:no-mode-explosion] exception: a hands from before the token had its name kept it as `key`, and a phone paired
    # then carries it; it is moved to its name once, so that phone still connects. promptctl-voice-oalb.jny deletes this.
    older = home.phone / "key"
    if not path.exists() and older.exists():
        # The other of hands and `hands phone`, asking at once, may have moved it already.
        with contextlib.suppress(FileExistsError, FileNotFoundError):
            os.link(older, path)
        older.unlink(missing_ok=True)
    # Of two tokens made at once, or one made where one is already, the first stands.
    _ = place_new(path, clock.token(24), 0o600)
    # [LAW:parse-dont-validate] a blank token would let in an offer that carries none.
    match path.read_text().strip():
        case "":
            raise Rejected(f"{path} holds no token; delete it, and hands makes a new one")
        case token:
            return token


def lan_addresses() -> list[str]:
    """This machine's IPv4 addresses on its Ethernet and Wi-Fi, which macOS names en0, en1, and on: a VPN's tunnel, the
    tailnet's among them, is no address a phone on the LAN reaches; the page is reached on the tailnet by name."""
    return [
        str(ip.ip)
        for adapter in ifaddr.get_adapters()
        if adapter.name.startswith("en")
        for ip in adapter.ips
        if ip.is_IPv4 and not ipaddress.IPv4Address(str(ip.ip)).is_link_local
    ]


def address_with_token(address: str, token: str) -> str:
    """`address` carrying the phone's token, in the fragment, which a browser never sends: each page reads it there and
    sends it with its requests (hands.js)."""
    return f"{address}#{token}"


def page_addresses(name: str | None, lan: list[str], port: int) -> list[str]:
    """[LAW:one-source-of-truth] The phone reaches the same listener by tailnet name or local IP."""
    hosts = [name, *lan] if name else lan
    return [f"https://{host}:{port}" for host in hosts]


def page_urls(name: str | Untailed, lan: list[str], token: str) -> list[str]:
    addresses = page_addresses(name if isinstance(name, str) else None, lan, PHONE_PORT)
    return [address_with_token(address + "/", token) for address in addresses]
