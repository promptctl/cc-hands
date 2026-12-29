"""hands reaches the Mac's processes through `hands.sessions.kernel`, and only a composition root reaches that, handing it on
as `Processes`: so every other module, and every test of one, runs on whatever table it is given. A call that reaches
another process past it is in an adapter, or marked as the exception it is."""

from pathlib import Path

from effectscan import EXCEPTION, INDICATOR, KERNEL, hands_effects, scan


def test_only_a_composition_root_reaches_the_kernels_processes() -> None:
    assert hands_effects().importers[KERNEL] <= {"hands.daemon.cli"}


def test_only_the_root_that_builds_the_run_reaches_the_indicators_process() -> None:
    assert hands_effects().importers[INDICATOR] <= {"hands.daemon.cli"}


def test_every_other_reach_of_another_process_is_in_an_adapter_or_marked_as_an_exception() -> None:
    assert hands_effects().unmarked_process_reaches == []


def test_the_reach_check_finds_each_reach_left_unmarked(tmp_path: Path) -> None:
    root = tmp_path / "hands"
    (root / "sessions").mkdir(parents=True)
    for name, source in {
        "bare.py": "import os\nos.kill(1, 0)\n",
        "named.py": "from os import killpg\nkillpg(1, 9)\n",
        "aliased.py": "from hands.darwin import libproc as lp\nlp.proc_pidinfo(1, 3, 0, None, 0)\n",
        "marked.py": f"import os\n# {EXCEPTION}: why.\nos.getuid()\n",
        "enclosing.py": f"import os\n# {EXCEPTION}: why.\nwith open('x'):\n    os.killpg(1, 9)\n",
        "table.py": "from hands.darwin import libc\nlibc.sysctl(None, 0, None, None, None, 0)\n",
        "kernel.py": "import os\nos.kill(1, 0)\n",
        "own.py": "import os\nos.getpid()\n",
    }.items():
        (root / "sessions" / name).write_text(source)
    (root / "darwin.py").write_text(
        "import ctypes\nlibproc = ctypes.CDLL('libproc')\nlibproc.proc_pidinfo(1, 3, 0, None, 0)\n"
    )
    assert scan(root).unmarked_process_reaches == [
        "sessions/aliased.py:2",
        "sessions/bare.py:2",
        "sessions/named.py:2",
        "sessions/table.py:2",
    ]


def test_the_check_finds_each_way_of_reaching_the_kernel(tmp_path: Path) -> None:
    root = tmp_path / "hands"
    (root / "sessions").mkdir(parents=True)
    for name, source in {
        "named.py": "from hands.sessions.kernel import KERNEL\n",
        "module.py": "from hands.sessions import kernel\n",
        "whole.py": "import hands.sessions.kernel\nhands.sessions.kernel.KERNEL.table()\n",
        "relative.py": "from .kernel import KERNEL\n",
        "unrelated.py": "from hands.sessions.processes import Processes\n",
    }.items():
        (root / "sessions" / name).write_text(source)
    assert scan(root).importers[KERNEL] == {
        "hands.sessions.module",
        "hands.sessions.named",
        "hands.sessions.relative",
        "hands.sessions.whole",
    }


def test_the_scan_sees_a_change_to_its_source_fixture(tmp_path: Path) -> None:
    module = tmp_path / "runner.py"
    module.write_text("import os\nos.getpid()\n")
    assert scan(tmp_path).unmarked_process_reaches == []

    module.write_text("import os\nos.getuid()\n")
    assert scan(tmp_path).unmarked_process_reaches == ["runner.py:2"]
