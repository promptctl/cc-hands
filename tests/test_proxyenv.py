"""Giving back what routing the brain through hands' proxy replaced: the one rule, read the same in Python and in sh."""

import os
import subprocess

import pytest

from hands.sessions.proxyenv import KEPT, MARK, REPLACED, TRUST, restore_script, restored, routed, through

PROXY = "http://127.0.0.1:50000"
# hands' own environment, with an outer proxy, an empty NO_PROXY, and certificates of its own named.
HANDS = {
    "HOME": "/home/a",
    "HTTPS_PROXY": "http://corp:3128",
    "no_proxy": "",
    "NODE_EXTRA_CA_CERTS": "/home/a/corp.pem",
    "PATH": "/usr/bin:/bin",
}
# The brain's: hands' proxy as every proxy, loopback exempt, hands' authority trusted.
BRAIN = HANDS | through(HANDS, PROXY, "/tmp/hands/trusted.pem", "127.0.0.1,localhost")

CASES = {
    "routed": BRAIN,
    "routed with nothing replaced that was set": HANDS | through({}, PROXY, "/tmp/hands/trusted.pem", ""),
    "a proxy set again since": {**BRAIN, "HTTPS_PROXY": "http://other:8080"},
    "not routed": HANDS,
    # The proxy unset since: what the mark kept of an earlier one is not given back to it.
    "a mark's leavings": {
        "HOME": "/home/a",
        MARK: PROXY,
        "PROXIED_OUTER_HTTPS_PROXY": "http://corp:3128",
        "https_proxy": PROXY,
    },
}


def test_what_the_brain_starts_is_given_the_environment_hands_was_started_in_back() -> None:
    assert routed(BRAIN)
    assert {name: BRAIN[name] for name in REPLACED} == {
        **dict.fromkeys(("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"), PROXY),
        **dict.fromkeys(("NO_PROXY", "no_proxy"), "127.0.0.1,localhost"),
        TRUST: "/tmp/hands/trusted.pem",
    }
    assert restored(BRAIN) == HANDS
    assert not routed(restored(BRAIN))


def test_a_proxy_set_again_since_is_kept_and_the_mark_dropped() -> None:
    assert restored(CASES["a proxy set again since"]) == {
        name: value for name, value in CASES["a proxy set again since"].items() if name not in KEPT
    }


def test_a_mark_s_leavings_are_gone_whether_or_not_the_environment_is_still_routed() -> None:
    assert restored(CASES["a mark's leavings"]) == {"HOME": "/home/a", "https_proxy": PROXY}


@pytest.mark.outside
@pytest.mark.parametrize("environ", CASES.values(), ids=CASES.keys())
def test_sh_gives_back_what_python_does(environ: dict[str, str]) -> None:
    # The case, on top of the test's environment, which carries no proxy.
    given = {**os.environ, **environ}
    printed = subprocess.run(
        ["/bin/sh", "-c", restore_script() + "env -0"], env=given, capture_output=True, text=True, check=True
    ).stdout
    after = dict(entry.split("=", 1) for entry in printed.split("\0") if entry)
    watched = {*given, *REPLACED, *KEPT}
    assert {name: value for name, value in after.items() if name in watched} == restored(given)
