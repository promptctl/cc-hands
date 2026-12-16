# Testing

Where a test belongs, and why, is `laws:testing`: the layers, and the seams that let a test sit at the lowest one. This is
how they fall here.

## The unit layer

A test is in the unit layer when it passes with everything outside the process refused by the OS. `pytest --layer=unit`
runs every test not marked `@pytest.mark.outside` inside a macOS sandbox (tests/offline.py, tests/unit.sb) that refuses a
process start, a socket bound or connected (loopback and local ones too), a read of any other process, a read of the
speech models' weights the run fetched, and a lookup of any system service over mach (coreaudiod among them) but Metal's
shader compiler, which the GPU work MLX does in a unit test needs wherever the Mac's shader cache lacks a kernel. A test that
depends on a file, a socket or a process fails with the OS's `PermissionError`, naming the path or the address, and says
what to do: mark it `outside`, or take the reach out. A fixture that does it fails every test that uses it. A refused
lookup raises nothing: a test that depends on a system service gets what its library makes of the refusal, and fails on
that. CoreAudio lists no audio device and says nothing failed, so a test of the Mac's devices fails where it finds none
(tests/test_coreaudio.py).

What code under test makes of a refusal is its own. `PermissionError` is an `OSError`, so a function that answers "absent"
or "unknown" on one answers it here, and a test whose verdict holds on that answer does not need the outside: it is a unit
test. The same holds for a system service's answer to a refused lookup. The hold is what makes an unmarked test unit, and
it is checked on every `make check`.

Everything else is marked `outside` (a module's `pytestmark` or a test's decorator). The mark names what the test needs,
not a layer: whether an outside test proves an adapter, a contract or the assembled system is not this mark's to say. CI's
workflows (below) are cut by what a run costs, not by those layers.

A wait the OS cannot refuse, a `time.sleep` or a timer the loop runs out, stays in the unit layer. `tests/clockwatch.py`
owns it, and its docstring says what it charges to whom: a run fails if it charges a module in neither its `TO_MOVE` nor
its `PERMANENT` a reach of the machine's time, and its summary names what it saw reached as no test's own work, which is
outside what it proves. Each entry lists the facilities its module's source reaches, by the code scan's names
(`tests/clockscan.py`), and what its run reaches is held whole. So a held module whose source reaches one more fails
any run, and so does an entry that lists one its source no longer reaches. One in `TO_MOVE` comes off it by moving onto
a `VirtualClock`: struck off, its tests, `outside` ones too, run alone with nothing skipped or deselected and pass. One
in `PERMANENT` tests hands against a real party that runs on the machine's time, or is how the suite reaches one, with
its reason, and a run that collects a test of it not marked `outside` fails. An entry held for its run alone that the
watch charged nothing fails only a run of the whole suite, which no make target is. Every other run says in its summary
that it did not check, and why. A child process's run is outside what the watch sees: the scan charges the code under
`tests/` a child runs, but not what that code reaches through hands or a library as it runs.

A test that waits on state another party owns (a sink the code under test fills, a file a child writes, a process that
exits, a tmux session) is rung by that party and never polls: `ASYNC110` forbids the loop, and a poll is a bet on how long
the party takes. `tests/doorbell.py` is the one primitive. A `Doorbell` is rung by whoever changes the state (`after(sink)`
rings once the sink has run) and `until(check)` looks again only on a ring. A `Watch` (the `watch` fixture) is a doorbell
the kernel rings for changes under a directory, and for a process's exit (`exited(pid)`). `tests/tmuxevents.py` rings one
from a tmux server's own notifications. A wait that never ends is ended by the suite's timeout, not by a deadline of its own.

## The real pair, and its recordings

`Stream` reads the streaming pair only through `streaming.Session`, so its logic runs in the unit layer on a recording of
what the pair decoded (tests/recordings.py, tests/fixtures/decodes). Each such test takes the `session` fixture and runs
twice with the same assertions: `recorded`, in `make check`, and `real`, the pair, `outside`. The two-people case adds
to `real` the check of when each word starts, which a recording does not keep. The `real` case is what holds a recording
to the pair: one the pair no longer decodes as fails there, and one fed other audio (checked at each close) or in other
feeds than it was made from fails `recorded`, naming it. A recording is made one way: `pytest tests/test_streaming.py -k
real --record-decodes` writes the recording of each run a passing `real` case made. Run it after a pin bump or an edit to the
pair's code, and commit what it changes; the diff is what the pair now decodes differently.

## The brain's terminal, and its one smoke test

hands' decisions about what Claude Code does (a dialog held, a stop, a turn opened by a background task) are asserted in the
unit layer: a `Brain` built of fakes and `BrainStage` on a `VirtualClock`, Claude Code's turns played from tests/turns.py. What hands
relies on of Claude Code's own terminal is a contract, tests/terminalcontract.py, written once and run by two modules: against
the fake Claude Code (tests/claudescreen.py) in `make check` (test_terminal_contract.py), and against the pinned Claude Code in
a terminal of hands' own, with the mock of Anthropic's API as its model, in outside.yml's jobs (test_terminal_contract_pinned.py).
A claim the pin stops keeping fails the second, and the fake is changed to match. tests/test_pinned_brain.py is the brain's one
smoke test, the happy path through hands' proxy, and tests/test_session_contract_pinned.py pins the order of a /clear's and a
/resume's end, start and first request that the brain follows. The rig the three pinned modules share is tests/pinnedbrain.py.

## The Mac's processes

The daemon, its sessions and the brain's pane read and signal other processes through `Processes`
(hands.sessions.processes), whose one real adapter, hands.sessions.kernel's `KERNEL`, only a composition root imports (tests/test_processes_boundary.py). A test of
what hands makes of the process table gives its code a fake table, tests/fakeprocesses.py, whose rows hold the facts the
kernel answers from: which file each process has open as its stdin and stdout, and which call the kernel refuses about it.
What hands relies on of a process's exit and a signal to its group is a contract, tests/processescontract.py, run
against the fake in `make check` (test_processes_contract.py) and against `KERNEL` `outside`
(test_processes_contract_kernel.py).
The `hands check` diagnostic uses this host's terminal processes to find Claude runs that may have missed registration.
Registered sessions are identified by the session ID reported by their hooks. In `tests/test_process_discovery.py` the
process host supplies the executable for a relative invocation, and a process can exit between listing and inspection.
Session readiness, pane routing, liveness and close-session tests cover how those callers use process information.

The programs hands runs, it runs through `Children` (hands.sessions.child), whose real adapter is `SpawnedChildren`, named
in hands.daemon.cli alone (test_children_boundary.py): `cli.main` is given what makes each command's children, on its
clock, and a test gives it tests/fakechildren.py's `Programs` through tests/fakeparties.py's `main_on_fakes`. A test of
what hands makes of a run gives its code a FakeChildren, the programs it stands in for as values, kept in `asked`: a run
of a program it was not given is the test's mistake, raised, so no test passes on a run it never meant, and a program the
test means to be missing is `NOT_THERE`. What hands relies on of a run is a contract, tests/childrencontract.py, run
against the fake in `make check` (test_children_contract.py) and against SpawnedChildren, on scripts the test writes,
`outside` (test_children_contract_spawned.py). An `outside` test hands its code SpawnedChildren itself, or conftest's
`spawned_on`. A program run on a terminal of hands' own, the lifeline of the brain's session and the smoke test's claude, is
started through `Pseudoterminals` (hands.sessions.pseudoterminal), whose real adapter `SpawnedPseudoterminals` is named where
SpawnedChildren is: tests give `main_on_fakes` tests/fakepseudoterminals.py, and tests/pseudoterminalcontract.py holds it
to `SpawnedPseudoterminals`, on real terminals, `outside`. The menu-bar indicator each run shows is started
and ended through `Indicators` (hands.daemon.indicatorprocess), apart from Children since it outlives the restart's exec;
tests hand `cli.main` tests/fakeindicators.py, and test_restart.py holds the real one to real processes. The countdown a
run's watchdog ends it on is a `WatchdogTimer` (hands.daemon.watchdog), faulthandler's, bound by `parties_on`: tests hand
`cli.main` tests/fakewatchdogtimer.py, which keeps what the run did with its countdown and never ends anything, and
test_watchdog_faulthandler.py holds the real one to a process whose worker holds the GIL, `outside`.

## The user's terminals and the Mac's screen

The daemon reads and types into the user's tmux panes through `Terminals`, types into fritters through `Fritters` (both
hands.sessions.terminals), and reads which app is in front through `Screen` (hands.sessions.screen). Their real
adapters, hands.sessions.tmux's `TmuxTerminals`, hands.sessions.typing's `FritterSockets` and
hands.sessions.launchservices' `LaunchServices`, only a composition root imports (tests/test_terminals_boundary.py); the
brain makes, reads and ends its own tmux session through `Terminals` too, and its typing into its own fritter is the
exception left, until promptctl-testing-c3u.fhu.
Which servers may hold a session's pane, and which pane it is, is hands' own logic over Terminals and Processes
(hands.sessions.panes), tested on tests/faketerminals.py: tmux servers, their panes and clients as values, and what a
session's program read of what was typed into it. What hands relies on of tmux and fritter is a contract,
tests/terminalscontract.py, run against the fake in `make check` (test_terminals_contract.py) and against a tmux server of
the test's own and the fritter this checkout carries, `outside` (test_terminals_contract_tmux.py).

`LaunchServices` is hands' own logic over two parties it is given: lsappinfo, run through `Children`, and the app in
front's AppleScript, run through `AppleScript` (hands.sessions.applescript), whose real adapter,
hands.sessions.nsapplescript's `NSAppleScripts`, only a composition root imports. tests/test_launchservices.py reads what
is in front from lsappinfo's recorded answers (tests/fakelsappinfo.py) and tests/fakeapplescript.py. What hands relies on
of lsappinfo is a contract, tests/lsappinfocontract.py, run against every recording in `make check`
(test_lsappinfo_contract.py) and against the Mac's own lsappinfo `outside` (test_lsappinfo_contract_mac.py).
`NSAppleScripts` is tested `outside` (test_nsapplescript.py), on scripts that address no app, which holds the fake's
recorded answer to a `missing value` result: what iTerm2 and Terminal answer their own scripts would need the user's
consent to ask, so no run holds it. `FakeScreen` (tests/faketerminals.py) answers the value its test builds it with, for
tests of what is read on top of the screen.

## The phone's pages

tests/test_pages.py runs each phone page's own code in the installed Google Chrome, driven by Playwright, against
`phonepage.phone_pages`, the routes hands serves the phone, on the route tests' fakes. Chrome must be installed, as it is
on GitHub's macos-15 runner image, which outside.yml's jobs run on: one that is missing fails the test. Every page test ends by failing on any uncaught error or `console.error`
its pages made, whether the test passed or not.

A page test that needs speech as the microphone is tests/test_phonewakepage.py's kind. An init script makes the microphone the
page hears a node of the page's own AudioContext, and the test plays a recording of speech into it (`tests/speech.py`'s
`spoken(text)`, 16 kHz, the same synthesis the wake word's other tests use) when it means the page to hear it, and silence
otherwise. It is played on the page's own audio clock, so a stall of the page's audio holds up what is being said with it. A
microphone played in a context of its own and carried to the page's by a MediaStream loses what plays while the page's audio
is stalled, as a loaded machine's can be, and the page misses the word (promptctl-testing-px1f.1nl). What the page sends is written down where it leaves, on the call's data channel. The Mac's half is the real clip owner
and `LatencyObserver` fed from the phone's audio, so what the page is told of a turn is what hands says of it. A page test that
holds a fetch, or fails one, does it with Playwright's `route`, not a fake in the page.

## The commands

- `make check`: the unit layer (`make check-unit`) and the type checks, `pyrefly` and wake-training's (`make check-types`). Run it on every turn.
- `make outside-plan`: the `outside` tests planned into outside.yml's jobs (tests/outsideplan.py), each job printed with
  what it holds and what it was packed at. It collects only, and names each test that alone is more than half a job:
  each runs in a job of its own, and fails the run's verdict until it is made cheaper.
- `make outside-job PLAN=<plan> JOB=<k>`: the tests of the plan's kth job, with no hold, as outside.yml runs it, ending at
  the plan's deadline after `STARTED`, in seconds since the epoch: when GitHub started the job, or the make, unless given.
- `make check-subprojects`: fritter's Go tests and wake-training's suite.
- `make audit`: the `outside` tests under the same hold, each expected to be refused. One that is not does not need its
  mark; run it when a test moves down.

## Where CI runs the suite

Every job of either workflow ends inside 5 minutes, and a Free plan runs 5 macOS jobs at once, shared by every PR, the
merge queue and master. So the suite is on two paths, and each cuts its tests across jobs from one price list,
tests/prices.json: each test's call and teardown, each module's setup in a job that holds any of its tests, and what an
outside job spends around its tests, each the median of what recent complete runs measured (tests/prices.py), and each
layer's from its own jobs: a module of unit and outside tests sets up for each only what that layer's tests ask for.
`uv run python tests/prices.py > tests/prices.json` recomputes it from the runs' jobs: their logs, where tests/costs.py
prints what each test cost and when the job's tests ran, and their steps. It is never edited by hand and keeps no maximum,
so a test made cheaper is priced cheaper by the next recomputation. A stale list loses no test: it unbalances the cut. A
test its job's deadline stopped is priced at least what it spent before the stop, so one the deadline stops run after run,
as a new test too dear for its job is, is planned alone by the next recomputation, and named if it is more than half a job.

For each PR and merge queue entry, `.github/workflows/test.yml` runs four `make check-unit` shards and one
`make check-types` job. Together they fit on five macOS runners.
Each shard is `pytest --shard=K/N` (tests/shards.py): the tests the Kth of N holds, packed to equal seconds, the same cut in
every job. Each prints what it was packed at beside what it cost, and the slow tests and setups the list does not name.
Each also records a digest of the test ids it collected, and the check `test` passes when all of the jobs did and the
shards' digests are one: a test is in exactly one shard when they collected the same.

`.github/workflows/outside.yml`, daily and on request, runs what `test` leaves out. Its plan job collects the tests marked
`outside` and packs them into jobs (tests/outsideplan.py), each to half the window a typical job leaves its tests, so a
runner whose tests run up to twice as slow as typical, and its steps before them as typical, still fits. Each job's tests
end at the plan's deadline, counted from the job's start as GitHub records it, as its limit is (tests/timeouts.py): the
test running then is stopped and said to be unfinished, not failed, and none after it
starts, so a slower runner is named rather than cancelled at the limit. A test says which speech models it loads with
`@pytest.mark.loads` (tests/marks.py): a run fetches only the models its tests load, and a job restores only those, each
model's cache kept by a fill job before any test job restores it (tests/caches.py). A test that loads a model its marks do
not name passes on a Mac whose cache holds it and fails on CI, whose job has no copy of it. fritter's Go tests and wake-training's
suite run in a job of their own, and the installed Linux hub in another, its models' cache kept by a fill job of its own
too (scripts/fill-linux-hub-cache.sh). The check `outside` passes when no job failed and
every test of the plan passed in exactly one of them (tests/agreement.py), which names each test that did not, by the job
the plan gave it: with no outcome, not started because its job stopped at its deadline before it, with two, failed,
unfinished at its job's deadline, or cut off where its job's report log ends. A job collects only the modules that hold its
tests. A test it collects that no job's share holds, since the plan was made from a collection without it, it reports
first as in no job's plan, and the check names that test with every job that reported it. It is not on the path a merge
waits on: its jobs are many times the five runners.

## Placing a new test

Write it as a unit test: in process, on fakes, on a virtual clock. If `make check` says the unit layer refused it, ask
whether the behavior can be proven without the process, the socket, the weights or the system service; usually it can,
behind a port you own. When it cannot, because the test is about the process, the socket, the models or the service, mark
it `outside`.
