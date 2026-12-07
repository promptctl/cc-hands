"""The environment that routes the brain through hands' proxy, and how what the brain starts is given its own back.

hands gives the brain its proxy and the certificates to trust in the variables every HTTP client reads, so the brain's
Claude Code reaches the API through hands' proxy (hands.sessions.proxy). Every process the brain starts inherits them.
So `through` marks what it set, and keeps what each variable held before, and everything that starts on the brain's
behalf - the claude shim, a session hands starts, hands' own proxy, a brain hands starts again - is given back what the
environment held before hands set it (`restored`, and `restore_script` for sh).
"""

import shlex
from collections.abc import Mapping

# The variable Claude Code reads the certificates it trusts besides its own from.
TRUST = "NODE_EXTRA_CA_CERTS"

# What `through` sets: its proxy in each proxy variable, the hosts it exempts in each NO_PROXY, and in TRUST the file of
# certificates that holds the proxy's authority.
PROXIES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
EXEMPT = ("NO_PROXY", "no_proxy")
REPLACED = (*PROXIES, *EXEMPT, TRUST)

# The base URL a Claude Code reaches in the API's place, a gateway's.
BASE_URL = "ANTHROPIC_BASE_URL"

# [LAW:one-source-of-truth] what decides where a Claude Code's requests to the API go, each by what it would do set over
# the way hands gives the brain: its proxy and the certificates it trusts, which `through` replaces, and the base URL it
# would reach in the API's place.
ROUTING: dict[str, str] = {
    **dict.fromkeys(PROXIES, "would send the brain's requests around hands' proxy"),
    **dict.fromkeys(EXEMPT, "would override which hosts skip hands' proxy"),
    TRUST: "would replace the trust hands gives the brain, its proxy's authority among it",
    BASE_URL: "would make Claude Code a gateway's client in place of Anthropic's API's",
}

# The mark: the proxy `through` set, so a proxy set again since is told apart from it, and each replaced variable's
# earlier value. Not HANDS_*, which hands refuses at its start as a setting it does not read.
MARK = "PROXIED_THROUGH"


def _outer(name: str) -> str:
    return f"PROXIED_OUTER_{name}"


# Never left behind, routed or not, so earlier values are never given back to an environment they were not taken from.
KEPT = (MARK, *map(_outer, REPLACED))


def routed(environ: Mapping[str, str]) -> bool:
    """Whether environ is routed through the proxy `through` set: a proxy set again since is the one it was set to."""
    return bool(address := environ.get(MARK)) and environ.get("HTTPS_PROXY") == address


def through(environ: Mapping[str, str], proxy: str, trust: str, exempt: str) -> dict[str, str]:
    """What a client started from `environ` is given to reach the world through the proxy at `proxy`, trusting the file
    `trust`, every host `exempt` names reached directly, marked so `restored` and `restore_script` give what the client
    starts what `environ` held before."""
    given = {**dict.fromkeys(PROXIES, proxy), **dict.fromkeys(EXEMPT, exempt), TRUST: trust}
    return {MARK: proxy, **given, **{_outer(name): environ[name] for name in REPLACED if name in environ}}


def restored(environ: Mapping[str, str]) -> dict[str, str]:
    """environ with what `through` replaced given back, and the mark gone."""
    kept = {name: value for name, value in environ.items() if name not in KEPT}
    if not routed(environ):
        return kept
    return {name: value for name, value in kept.items() if name not in REPLACED} | {
        name: environ[_outer(name)] for name in REPLACED if _outer(name) in environ
    }


def restore_script() -> str:
    """`restored`, as sh run in the environment to give back."""
    # [LAW:one-source-of-truth] `routed` and `restored` again, from the same names: tests/test_proxyenv.py runs both on
    # each case and holds them equal.
    given = "".join(
        f'  if [ -n "${{{_outer(name)}+x}}" ]; then export {name}="${_outer(name)}"; else unset {name}; fi\n'
        for name in REPLACED
    )
    return (
        f'if [ -n "${{{MARK}-}}" ] && [ "${{HTTPS_PROXY-}}" = "${MARK}" ]; then\n{given}fi\nunset {shlex.join(KEPT)}\n'
    )
