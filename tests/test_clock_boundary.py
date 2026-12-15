"""Only the Clock adapter reads the machine's time, sleeps on it, schedules on it, or mints ids and randomness from it."""

import ast
import importlib
from collections.abc import Mapping
from pathlib import Path

import clockscan
from clockscan import ADAPTERS, METHODS, UNTYPED, WAITS, offenders, reached
from imports import imported, package, qualified

import hands
from hands import clock

# The composition roots, each binding the machine's clock for its process where the process starts, and reaching nothing
# else of the machine's time: the daemon commands, the standalone native client, the desktop app, and the speech check it
# runs in a process of its own.
ROOTS = ("daemon/cli.py", "client/app.py", "daemon/desktop.py", "daemon/speechcheck.py")


def test_only_the_clock_adapter_reaches_real_time_and_randomness() -> None:
    assert {name: found for name, found in offenders().items() if name not in ROOTS} == {}


def test_a_composition_root_that_reaches_the_clock_only_binds_system_once() -> None:
    root = Path(hands.__file__).parent
    # [LAW:behavior-not-structure] Check the bindings the scan found. A permitted module need not use the clock.
    bindings = offenders()
    for name in bindings.keys() & set(ROOTS):
        assert bindings[name] == {"hands.clock.SYSTEM"}
        module = root / name
        tree = ast.parse(module.read_text())
        aliases = imported(tree, package(root, module))
        uses = (node for node in ast.walk(tree) if isinstance(node, (ast.Name, ast.Attribute)))
        assert sum(qualified(node, aliases) == "hands.clock.SYSTEM" for node in uses) == 1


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


def test_a_facility_handed_on_as_a_value_is_reached_as_one_called_is() -> None:
    assert reached(
        "import asyncio\nfrom datetime import datetime\nfrom functools import partial\n"
        "AuditLog(p, clock=datetime.now)\npartial(asyncio.sleep, 1)\nasyncio.sleep(0)\n"
    ) == {"datetime.datetime.now", "asyncio.sleep"}
    assert reached("import time\nfrom functools import partial\npartial(time.sleep, 1)\n") == {"time", "time.sleep"}
    assert reached("import asyncio\nasyncio.sleep(0)\n', '.join(parts)\nrun(ev.wait)\n") == set()


def test_a_name_read_is_a_reach_and_one_bound_is_none() -> None:
    assert (
        reached("import asyncio\nfrom datetime import datetime\nasyncio.sleep = fake\ndatetime.now = fake\n") == set()
    )


def test_no_module_hands_on_the_machines_clock_by_a_name_but_its_own() -> None:
    """[LAW:one-source-of-truth] hands' clock is reached by its own name or through no module of hands: the scan charges every
    module but the adapters and the roots that names or imports it, and none of those binds it where its importers see it
    under another."""
    bound: set[str] = set()
    for path in (*ADAPTERS, *ROOTS):
        module = importlib.import_module(f"hands.{path.removesuffix('.py').replace('/', '.')}")
        # What an importer of the module sees, by name.
        names: Mapping[str, object] = vars(module)
        bound |= {
            f"{module.__name__}.{name}"
            for name, value in names.items()
            if value is clock.SYSTEM or value is clock.SystemClock
        }
    assert bound == clockscan.SYSTEM


def test_importing_the_machines_clock_is_a_reach_used_or_not() -> None:
    assert reached("from hands.clock import SYSTEM\n") == {"hands.clock.SYSTEM"}
    assert reached("from .clock import SystemClock as Clocks\n") == {"hands.clock.SystemClock"}
    assert reached("from hands.clock import Clock\nfrom hands import clock\n") == set()


def test_a_wait_named_as_a_type_is_none_and_one_handed_on_is_a_reach() -> None:
    typed = (
        "import threading\ndef f(t: threading.Timer) -> threading.Timer:\n    x: threading.Timer = t\n    return x\n"
        "type Waits = threading.Timer\nisinstance(t, threading.Timer) or issubclass(k, (threading.Timer, object))\n"
    )
    assert reached(typed) == set()
    assert reached("import threading\nmake(threading.Timer)\n") == {"threading.Timer"}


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
        # A condition waited on until a predicate holds, with no seconds; and hands' clock's own wait, by its own name.
        "held.wait_for(ready)\nheld.wait_for(ready, None)\nclock.wait_on(held, ready, 5)\n"
    )
    assert reached(none) == set()
    may = (
        "import asyncio, threading\nasyncio.timeout(seconds)\nasyncio.sleep(**delay)\nasyncio.wait_for(*waited)\n"
        "asyncio.timeout_at(0)\nthreading.Event.wait(ev, 5)\nev.wait(t)\nfut.result(**o)\nt.join(*a)\n"
        "held.wait_for(ready, 5)\n"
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
        ".wait_for",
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
