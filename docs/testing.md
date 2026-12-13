# Testing

Where a test belongs, and why, is `laws:testing`: the layers, and the seams that let a test sit at the lowest one. This is
how they fall here.

## The unit layer

A test is in the unit layer when it passes with everything outside the process refused by the OS. `pytest --layer=unit`
runs every test not marked `@pytest.mark.outside` inside a macOS sandbox (tests/offline.py, tests/unit.sb) that refuses a
process start, a socket bound or connected (loopback and local ones too), a read of any other process, and a read of the
speech models' weights the run fetched. A test that depends on one fails with the OS's `PermissionError`, naming the path or the address, and says
what to do: mark it `outside`, or take the reach out. A fixture that does it fails every test that uses it.

What code under test makes of a refusal is its own. `PermissionError` is an `OSError`, so a function that answers "absent"
or "unknown" on one answers it here, and a test whose verdict holds on that answer does not need the outside: it is a unit
test. The hold is what makes an unmarked test unit, and it is checked on every `make check`.

Everything else is marked `outside` (a module's `pytestmark` or a test's decorator). The mark names what the test needs,
not a layer: whether an outside test proves an adapter, a contract or the assembled system is not this mark's to say. CI's
workflows (below) are cut by what a run costs, not by those layers.

A wait the OS cannot refuse, a `time.sleep` or a timer the loop runs out, stays in the unit layer. `tests/clockwatch.py`
owns it, and its docstring says what it charges to whom: a run fails if it charges a module in neither its `TO_MOVE` nor
its `PERMANENT` a reach of the machine's time, and its summary names what it saw reached as no test's own work, which is
outside what it proves. One in `TO_MOVE` comes off it by moving onto a `VirtualClock`: struck off, its tests, `outside`
ones too, run alone with nothing skipped or deselected and pass. One in `PERMANENT` tests hands against a real party that
runs on the machine's time, or is how the suite reaches one, with its reason, and a run that collects a test of it not
marked `outside` fails. An entry the watch charged nothing fails only a run of the whole suite, which no make target is.

A test that waits on state another party owns (a sink the code under test fills, a file a child writes, a process that
exits, a tmux session) is rung by that party and never polls: `ASYNC110` forbids the loop, and a poll is a bet on how long
the party takes. `tests/doorbell.py` is the one primitive. A `Doorbell` is rung by whoever changes the state (`after(sink)`
rings once the sink has run) and `until(check)` looks again only on a ring. A `Watch` (the `watch` fixture) is a doorbell
the kernel rings for changes under a directory, and for a process's exit (`exited(pid)`). `tests/tmuxevents.py` rings one
from a tmux server's own notifications. A wait that never ends is ended by the suite's timeout, not by a deadline of its own.

## The real pair, and its recordings

`Stream` reads the streaming pair only through `streaming.Session`, so hands' logic over what the pair decodes runs on a
recording of it (tests/recordings.py, tests/fixtures/decodes). A test takes the `pair_session` fixture, and each run it names
is served what the pair decoded for that run, with the tokens mlx-audio dated in it, which the echo harness dates words by
(tests/echoscore.py). Such a test runs in the layer the rest of it needs and loads no pair: the reading and AMI cases in
`make check`; the desk's takes `outside`, for the echo canceller's model that cleans them; talking over hands `outside`, for
Silero and Smart Turn.

A recording is served only to the run it was made from: a run fed other audio (checked at each close, by the loudness of each
tenth of a second fed since the last, so a canceller that cleans a take otherwise is caught) or in other feeds fails, naming
it. The check allows the drift of the canceller's floats from one OS to the next (tests/recordings.py `DRIFT`): an exact hash
of the audio failed every desk recording on a Mac whose OS update moved TFLite's output. And only under the key it was made under: the pair's
pins, the versions uv.lock pins of mlx, mlx-metal and mlx-audio, and the preset, look-ahead and hangover hands makes the
session with. A recording made under another key fails, naming what moved. `pytest --record-decodes` makes them: it runs
only the tests that take `pair_session`, each on the real pair, and writes the recording of every run of one that passes.
Run it on a Mac after anything the key or the audio holds moves, and commit what it changes; the diff is what the pair now
decodes differently.

The outside layer holds hands' session of the pair, which reaches into mlx-audio's internals, to the real pair on a runner,
in the tests that take `real`: each word's speaker and each clip's closed speakers, a clip's last word kept by its close, the
diarizer's steps against `steps`, and the harness's dating of words by token.

## The brain's terminal, and its one smoke test

hands' decisions about what Claude Code does (a dialog held, a stop, a turn opened by a background task) are asserted in the
unit layer: a `Brain` built of fakes and `BrainStage` on a `VirtualClock`, Claude Code's turns played from tests/turns.py. What hands
relies on of Claude Code's own terminal is a contract, tests/terminalcontract.py, written once and run by two modules: against
the fake Claude Code (tests/claudescreen.py) in `make check` (test_terminal_contract.py), and against the pinned Claude Code in
a terminal of hands' own, with the mock of Anthropic's API as its model, in `make check-outside` (test_terminal_contract_pinned.py).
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
tests hand `cli.main` tests/fakeindicators.py, and test_restart.py holds the real one to real processes.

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

## The phone's pages

tests/test_pages.py runs each phone page's own code in the installed Google Chrome, driven by Playwright, against
`phonepage.phone_pages`, the routes hands serves the phone, on the route tests' fakes. Chrome must be installed, as it is
on GitHub's macos-15 runner image, which outside.yml's jobs run on: one that is missing fails the test. Every page test ends by failing on any uncaught error or `console.error`
its pages made, whether the test passed or not.

A page test that needs speech as the microphone is tests/test_phonewakepage.py's kind. The page's `getUserMedia` is replaced by an
init script that hands it a Web Audio destination, and the test plays a recording of speech into it (`tests/speech.py`'s
`spoken(text)`, 16 kHz, the same synthesis the wake word's other tests use) when it means the page to hear it, and silence
otherwise. What the page sends is written down where it leaves, on the call's data channel. The Mac's half is the real clip owner
and `LatencyObserver` fed from the phone's audio, so what the page is told of a turn is what hands says of it. A page test that
holds a fetch, or fails one, does it with Playwright's `route`, not a fake in the page.

## The commands

- `make check`: the unit layer (`make check-unit`) and the type checks, `pyrefly` and wake-training's (`make check-types`). Run it on every turn.
- `make check-outside`: every `outside` test, with no hold. `WEIGHTS=` and `SHARD=K/N` run a part of it, as outside.yml's jobs do:
  `WEIGHTS=whisper,smart_turn` the tests that load exactly those groups of weights (the `weights` marks; hands/voice/hub.py names
  the groups), none of them for `WEIGHTS=none`. Given neither, it fetches every group and runs every test.
- `make check-fritter` and `make check-wake-training`: fritter's Go tests and wake-training's suite.
- `make audit`: the `outside` tests under the same hold, each expected to be refused. One that is not does not need its
  mark; run it when a test moves down.

## Where CI runs the suite

A job's 5 minutes hold about 100 s of tests: a macOS job spends 95 s before its first test, on the runner, the tools, the
locked environment and pytest's collection, and a job that loads the speech models up to a minute more restoring them. A
Free plan runs 5 macOS jobs at once, shared by every PR, the merge queue and master. So the suite is on two paths.

For each PR and merge queue entry, `.github/workflows/test.yml` runs four `make check-unit` shards and one
`make check-types` job. Together they fit on five macOS runners.
Each shard is `pytest --shard=K/N` (tests/shards.py): the tests the Kth of N holds, packed to equal seconds from what each test cost on CI (tests/shard-costs.json), the same cut in every job. The
cost file is made from the jobs' logs, which print each test's cost (tests/costs.py); tests/shards.py says how. A stale file
loses no test: it unbalances the shards, and each prints what it was packed at beside what it cost, and the slow tests and
setups the file does not name. Each also records a digest of the test ids it collected, and the check `test` passes when all
of the jobs did and the shards' digests are one: a test is in exactly one shard when they collected the same.

`.github/workflows/outside.yml`, daily and on request, runs what `test` leaves out: the tests marked `outside`, as shards of
`make check-outside`, and fritter's Go tests and wake-training's suite, a job each. Every job ends inside 5 minutes: a job that
does not fit is a slow job to make faster, not a limit to raise. The run's first job, `plan` (`make outside-plan`), collects
the suite as an outside session that loads no weights, which collects every outside test with the groups of weights it loads,
and cuts them into the jobs they need from tests/shard-costs-outside.json (tests/outside_jobs.py): the workflow holds no list
of jobs that could part from the suite, and a test too long for a job alone stops the plan by name. The session's fetches
fill the caches every test job restores, and a test job fetches nothing: cold, building the mock alone took 22 s. A shard holds tests that load the same groups
of weights (src/hands/voice/hub.py), from the modules its entry names and no others, and its job restores those weights and no
others, from the cache a `weights` job has filled first. Its tests run inside a pytest session that ends at a moment on the
job's own clock, `ENDING` after its first step (`--job-started`; tests/timeouts.py holds every test's setup and call to it, and
its teardown to `RELEASE` past it): whatever its steps took on that runner, the session has all the job's limit leaves. A test
still running as the session runs out fails saying so, the shard's summary names each
test that ran past its price, and the job still prints what each finished test cost, where a cancellation would name nothing. The check `outside` passes when every job did and the shards'
digests are one; it is on no path a merge waits on.

A job pays for more than its tests, and what it pays is measured on dispatched runs, each fixed cost the median over the
43 test jobs of runs 49155556398 and 49160007811 (`gh api repos/{owner}/{repo}/actions/runs/<run>/jobs` for the step times, each
job's log for the lines inside its step):

| cost (tests/outside_jobs.py) | measured | from |
|---|---|---|
| `SETTING_UP` | 1 s | the job's start to its first step, which reads the job's clock |
| `BEFORE` | 66 s | the first step to the first weights step: the checkout, `prepare`, `testbed` and the small caches |
| `RESTORING` | streaming 38.5 s, whisper 30 s, voiceprint 2 s, smart_turn 1.5 s | each group's weights step |
| `STARTING` | 24.2 s | `make check-outside`'s start to pytest's header, where the session's time starts to run: uv and the suite's imports |
| `COLLECTING` | 4.1 s | the header to the shard's line: the session's fetches and the collection of the job's own modules |
| `RELEASE` (tests/timeouts.py) | 20 s, a bound | the session's end to the end of the stopped test's teardown, which measured 12 s (47826708031); a teardown that hung past it held a job until its limit cancelled it (48015765232) |
| `EXITING` | 25 s | the stopped test's release to the job's end: pytest's summary, the process's exit, the cost report and the post steps (47826708031; 11.6 s and 24.1 s in the two stopped sessions of 49155556398 and 49160007811) |

A session ends `ENDING` after the job's first step: what the 5 minutes leave once `SETTING_UP` and `EXITING` are paid at
`MARGIN`, and `RELEASE`. The plan packs a job's tests into the session a runner slow at every step before it would leave
them: the slowest of those 43 jobs paid 1.23 times the medians before its session, so `MARGIN`, 1.25, applies to every fixed
cost but `RELEASE`, which is a bound. A test, and a module's setup, are priced at the most a run of these jobs measured, and a
job's session still ran up to 1.36 times the seconds it was packed at (48012571705), so `SLOWER`, 1.4, applies to them. One
runner of 49160007811 loaded the real pair in 57 s where 14 others took 14.6 to 27.5 s, and its four-clip case was stopped at
its session's end. On a runner the streaming pair is about ten times slower than on a Mac, and a streaming job's session holds
about 85 s, the pair's load among them: one desk take on the real pair alone needed more (47826708031). So what hands does
with the pair's answers runs on their recordings ("The real pair, and its recordings" above), and the streaming jobs hold the
cases of its adapter's contract.

| outside.yml | test jobs | macOS runner minutes | first test job ends | the run ends |
|---|---|---|---|---|
| before: `pair` and `rest`, 40 and 30 minutes (master, 45565455590 and the 4 daily runs after it) | 2 | 36–47 | 13–22 min | 20–36 min: 3 of 5 cancelled at `rest`'s limit, 1 red, 1 green |
| 5 minutes, packed at 1.25 times every cost (47809739124, 2 or 3 runners free) | 42 | 145 | 4.6 min | 63 min: 2 cancelled at the limit and 2 stopped at the session's bound, all streaming jobs, and 1 red on master's own test_shim |
| 5 minutes, the real pair's variants on recordings, warm (48009869165) | 18 | 54 | 5.4 min | 15.8 min, green; the longest job 256 s |
| the same at 14 jobs priced by that run, cold: every weights cache evicted (48012571705) | 14 | 45 | 7.0 min | 16.8 min: the one streaming job stopped at its session's bound on its last test, inside 5 minutes; its prices, folded in, ask for 15 jobs |

## Placing a new test

Write it as a unit test: in process, on fakes, on a virtual clock. If `make check` says the unit layer refused it, ask
whether the behavior can be proven without the process, the socket or the weights; usually it can, behind a port you own.
When it cannot, because the test is about the process, the socket or the models, mark it `outside`.
