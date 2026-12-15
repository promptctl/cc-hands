"""Where a server of hands' own listens: each address its sites bound, as the OS named the socket."""

from aiohttp import web


class PortBusy(RuntimeError):
    """Another listener already holds the requested port."""


def bound(runner: web.BaseRunner) -> list[tuple[str, int]]:
    """[LAW:parse-dont-validate] The host and port of each socket `runner`'s sites bound, in the order they bound them, an
    IPv6 socket's flow and scope left off."""
    named: list[object] = runner.addresses
    return [_host_port(address) for address in named]


def _host_port(address: object) -> tuple[str, int]:
    match address:
        case (str(host), int(port), *_):
            return host, port
        case _:
            raise ValueError(f"a socket bound at {address!r}, which names no host and port")
