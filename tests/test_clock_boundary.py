"""Only the Clock adapter reads the machine's time, sleeps on it, schedules on it, or mints ids and randomness from it."""

import ast
from pathlib import Path

from clockscan import METHODS, UNTYPED, WAITS, offenders, reached

import hands

# The composition roots, each binding the machine's clock for its process and reaching nothing else of the machine's time:
# every hands command's, and the hook shim's, a process of its own that must not import the CLI in Claude Code's path.
ROOTS = ("daemon/cli.py", "sessions/shim.py")


def test_only_the_clock_adapter_reaches_real_time_and_randomness() -> None:
    assert {name: found for name, found in offenders().items() if name not in ROOTS} == {}


def test_only_a_composition_root_names_the_machines_clock_and_it_reaches_nothing_else() -> None:
    assert {name: found for name, found in offenders().items() if name in ROOTS} == {
        root: {"hands.clock.SYSTEM"} for root in ROOTS
    }


def test_each_composition_root_binds_the_machines_clock_once() -> None:
    root = Path(hands.__file__).parent
    uses = {
        name: sum(
            isinstance(node, ast.Name) and node.id == "SYSTEM"
            for node in ast.walk(ast.parse((root / name).read_text()))
        )
        for name in ROOTS
    }
    assert uses == dict.fromkeys(ROOTS, 1)


def test_the_check_catches_each_way_of_reaching_the_machines_time() -> None:
    source = (
        "import time\nfrom uuid import uuid4\nimport secrets as s\nfrom random import choice\n"
        "import asyncio as aio\nimport datetime as d\nfrom datetime import datetime as dt\nimport os, threading, queue\n"
        "from asyncio import sleep, timeout as limit\nfrom hands.clock import SYSTEM\nfrom hands import clock as clocks\n"
        "from hands.clock import SystemClock\n"
        "dt.now(UTC)\nd.datetime.now(d.UTC)\nd.date.today()\naio.sleep(1)\naio.timeout(2)\naio.wait_for(f, 3)\nsleep(1)\n"
        "limit(2)\nrun(SYSTEM)\nclocks.SYSTEM.now()\nSystemClock()\n"
        "aio.wait(fs, timeout=5)\nlane.queue.get(timeout=6)\nthread.join(timeout=7)\nos.urandom(8)\nthreading.Timer(9, f)\n"
        "loop.call_at(4, f)\naio.get_running_loop().time()\nself._clockwork.call_later(1, f)\n"
        "clock.now()\nclock.timeout(2)\nself._clock.call_at(4, f)\naio.wait(fs)\nqueue.get()\n', '.join(parts)\nd.get(k, 1)\n"
    )
    assert reached(source) == {
        "time", "uuid", "secrets", "random", "hands.clock.SYSTEM", "hands.clock.SystemClock", "datetime.datetime.now",
        "datetime.date.today", "asyncio.sleep", "asyncio.timeout", "asyncio.wait_for", "asyncio.wait", ".get", ".join",
        "os.urandom", "threading.Timer", ".call_at", ".time", ".call_later",
    }  # fmt: skip


def test_the_check_passes_a_bare_yield_and_catches_a_lock_acquired_on_seconds() -> None:
    assert reached(
        "import asyncio\nasyncio.sleep(0)\nlock.acquire(True, 2)\nlock.acquire(timeout=3)\nlock.acquire()\n"
    ) == {".acquire"}


def test_the_check_catches_a_wait_by_its_seconds_and_code_written_for_another_interpreter() -> None:
    source = (
        "import asyncio\nfut.result(timeout=1)\nev.wait(1)\nasyncio.wait(fs)\nasyncio.sleep(0.0)\nasyncio.sleep(delay=0)\n"
        "t.join(0.05)\nfut.result(1)\n', '.join(parts)\n"
        'pytester.makepyfile("import time\\ntime.sleep(1.3)\\n")\nrun([sys.executable, "-c", "import secrets"])\n'
        'f"import datetime\\ndatetime.datetime.now({n})"\ndedent("""\\n    import uuid\\n""")\n'
        "from threading import *\nfrom os import *\nfrom hands.clock import *\n"
    )
    assert reached(source) == {
        ".result",
        ".wait",
        ".join",
        "time",
        "time.sleep",
        "secrets",
        "datetime.datetime.now",
        "uuid",
        "threading.*",
        "os.*",
        "hands.clock.*",
    }


def test_a_wait_handed_none_or_no_seconds_is_none_and_one_handed_what_the_scan_cannot_read_or_any_deadline_may_wait() -> (
    None
):
    none = (
        "import asyncio, threading\nasyncio.sleep(False)\nasyncio.sleep(-1)\nasyncio.wait_for(f, None)\nasyncio.timeout(0)\n"
        "asyncio.timeout_at(None)\nthreading.Timer(0, f)\nt.join(0)\nev.wait(timeout=None)\nd.get(k, 1)\n', '.join(parts)\n"
        # Through its class, a method is handed its instance first.
        "threading.Event.wait(ev)\nthreading.Thread.join(t, 0)\nthreading.Semaphore.acquire(s, True)\n"
    )
    assert reached(none) == set()
    may = (
        "import asyncio, threading\nasyncio.timeout(seconds)\nasyncio.sleep(**delay)\nasyncio.wait_for(*waited)\n"
        "asyncio.timeout_at(0)\nthreading.Event.wait(ev, 5)\nev.wait(t)\nfut.result(**o)\nt.join(*a)\n"
    )
    assert reached(may) == {
        "asyncio.timeout",
        "asyncio.sleep",
        "asyncio.wait_for",
        "asyncio.timeout_at",
        "threading.Event.wait",
        ".wait",
        ".result",
        ".join",
    }


def test_a_wait_read_by_its_method_name_alone_is_read_where_each_row_of_that_name_is_handed_its_seconds() -> None:
    assert {
        facility for facility in METHODS if UNTYPED.get(facility.rpartition(".")[2], WAITS[facility]) != WAITS[facility]
    } == set()


def test_the_check_reads_a_relative_import_a_named_wait_and_an_f_string_sleep_of_a_hole() -> None:
    source = (
        "from .clock import SYSTEM\nfrom . import clock as c\nc.SYSTEM\nt.join(TIMEOUT)\nev.wait(BOUND_SECONDS)\n"
        'f"import asyncio\\nasyncio.sleep({DELAY})\\n"\n'
    )
    assert reached(source) == {"hands.clock.SYSTEM", ".join", ".wait", "asyncio.sleep"}


def test_code_written_out_with_a_hole_where_a_name_goes_is_still_read() -> None:
    assert reached('f"import time\\n{m}.sleep(1)\\ntime.sleep({seconds})\\n"\n') == {"time", "time.sleep"}


def test_a_string_too_deep_to_parse_is_no_code() -> None:
    assert reached(repr("import os\n" + "1+" * 100000 + "1")) == set()


def test_a_relative_import_climbs_from_the_package_the_module_is_in() -> None:
    assert reached("from ..clock import SYSTEM\nSYSTEM\n", "hands.voice") == {"hands.clock.SYSTEM"}
    assert reached("from .clock import SYSTEM\nSYSTEM\n", "hands.voice") == set()
