"""Publish a phone address and sign the Mac's request. Runs on the DNS operator's server, never on a user's Mac."""

import asyncio
import datetime
import json
import os
import subprocess
import tempfile
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import dns.exception
import dns.name
import dns.query
import dns.rcode
import dns.tsigkeyring
import dns.update
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from hands.voice.wifiname import Network, renew_at, requested_name


@dataclass(frozen=True)
class Order:
    network: Network
    host: str
    csr: x509.CertificateSigningRequest
    issue: bool


def order(zone: str, data: object) -> Order:
    if not isinstance(data, dict):
        raise ValueError("Expected a DNS registration.")
    named: dict[str, object] = data
    match named:
        case {"csr": str(pem), "addresses": list() as addresses, "issue": bool(issue)} if addresses:
            request = x509.load_pem_x509_csr(pem.encode())
            wildcard = requested_name(zone, request)
            entries: list[object] = addresses
            ips = [ip for ip in entries if isinstance(ip, str)]
            if len(ips) != len(entries):
                raise ValueError("Invalid addresses.")
            network = Network.wired_or_wifi(ips)
            return Order(network, network.host(wildcard), request, issue)
        case _:
            raise ValueError("Expected a CSR and the Mac’s network addresses.")


@dataclass(frozen=True)
class Provider:
    zone: str
    credentials: Path
    state: Path
    email: str
    directory: str
    propagation: int = 60

    def register(self, request: Order) -> str:
        config = ConfigParser(interpolation=None)
        config.read_string("[dns]\n" + self.credentials.read_text())
        dns_settings = config["dns"]
        name = dns_settings["dns_rfc2136_name"]
        keys = dns.tsigkeyring.from_text({name: dns_settings["dns_rfc2136_secret"]})
        update = dns.update.Update(
            self.zone + ".", keyring=keys, keyname=dns.name.from_text(name), keyalgorithm=dns_settings["dns_rfc2136_algorithm"].lower(),
        )
        update.replace(request.host + ".", 60, "A", *request.network.addresses)
        result = dns.query.tcp(
            update, dns_settings["dns_rfc2136_server"], port=dns_settings.getint("dns_rfc2136_port", 53), timeout=10,
        )
        if result.rcode() != dns.rcode.NOERROR:
            raise OSError(dns.rcode.to_text(result.rcode()))
        return self.certificate(request) if request.issue else ""

    def certificate(self, request: Order) -> str:
        # DNS can be slow to propagate. A retry must not consume another issuance for the same key.
        saved = self.state / (request.host.split(".", 1)[1] + ".pem")
        if saved.exists():
            pem = saved.read_text()
            leaf = x509.load_pem_x509_certificate(pem.encode())
            if datetime.datetime.now(datetime.UTC) < renew_at(leaf):
                return pem
        with tempfile.TemporaryDirectory(dir=self.state) as temp:
            path = Path(temp)
            _ = (path / "request.pem").write_bytes(request.csr.public_bytes(serialization.Encoding.PEM))
            _ = subprocess.run(
                [
                    "certbot", "certonly", "--non-interactive", "--agree-tos", "--email", self.email,
                    "--server", self.directory, "--config-dir", str(self.state / "acme"),
                    "--work-dir", str(path / "work"), "--logs-dir", str(self.state / "logs"),
                    "--dns-rfc2136", "--dns-rfc2136-credentials", str(self.credentials),
                    "--dns-rfc2136-propagation-seconds", str(self.propagation),
                    "--csr", "request.pem", "--cert-path", "leaf.pem", "--chain-path", "chain.pem",
                    "--fullchain-path", "full.pem",
                ],
                cwd=path, timeout=100, check=True,
            )
            chain = path / "full.pem"
            pem = chain.read_text()
            _ = chain.replace(saved)
            return pem


Register = Callable[[Order], str]


class Body(Protocol):
    def read(self) -> Awaitable[bytes]: ...


def registration(
    zone: str, submit: Callable[[Order], Awaitable[str]],
) -> Callable[[Body], Awaitable[web.Response]]:
    busy = asyncio.Lock()

    async def address(body: Body) -> web.Response:
        try:
            data: object = json.loads(await body.read())
            offer = order(zone, data)
        except (ValueError, TypeError, x509.ExtensionNotFound):
            return web.Response(status=400, text="Invalid Wi-Fi address request.")
        # Certbot owns one account directory. A second Mac should retry instead of waiting on an unknown queue.
        if busy.locked():
            return web.Response(status=429)
        async with busy:
            try:
                chain = await submit(offer)
            except (OSError, ValueError, dns.exception.DNSException, subprocess.SubprocessError) as error:
                print(f"Phone registration failed ({type(error).__name__})", flush=True)
                return web.Response(status=503)
        return web.Response(text=chain)

    return address


def application(zone: str, register: Register) -> web.Application:
    def submit(request: Order) -> Awaitable[str]:
        return to_thread(register, request)

    app = web.Application()
    handler = registration(zone, submit)
    _ = app.router.add_post("/v1/address", handler)
    return app


if __name__ == "__main__":
    provider = Provider(
        os.environ["HANDS_PHONE_ZONE"], Path(os.environ["DNS_CREDENTIALS"]).resolve(),
        Path(os.environ["STATE_DIRECTORY"]).resolve(), os.environ["ACME_EMAIL"], os.environ["ACME_DIRECTORY"],
    )
    web.run_app(application(provider.zone, provider.register), host="127.0.0.1", port=8041)
