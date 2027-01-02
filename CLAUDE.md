## HARD RULES

- NO WORK PROCEEDS WITHOUT A LIT TICKET.  ALL TICKETS MUST BE IN AN EPIC
- NO WORK PROCEEDS WHEN THERE ARE FAILING TESTS.   Create a ticket and fix the tests first.
- Running the tests over and over, or with every CPU busy, is load testing and is not allowed: what it finds depends on the machine, and its passes are confidence nothing earned. A race is proven by forcing its interleaving in the test (a delay or gate in a fake at that step), never by a run of greens.
- A test that fails and then passes on a re-run is a flake: it is never re-run until green. Quarantine it as docs/flakes.md says.
- No work proceeds except on a fresh work tree.  the work tree is cleaned up when the ticket is finished.
- Tests must never read project Markdown or assert that a particular file exists in the repository. Reading sample data from test fixtures is fine.
- master merges through a merge queue: merge a PR with `scripts/merge-pr.sh <pr>`, and its ticket closes only on that command's exit 0.
- No test anywhere may require a human to log into Anthropic as part of an automated test suite.  Tests use appropriate mocks and APIs.
- HANDS NEVER STARTS A CLAUDE CODE PROCESS TO GET WHAT THE RUNNING BRAIN ALREADY GIVES IT.  hands is a realtime voice application, and every Claude Code started on the way to an answer is latency the user hears.  What the brain's Claude Code can do, hands gets without starting another: a request of its own through the proxy, completely consistent with the requests Claude Code itself sends (a shorthand for running the command inside Claude Code, the same in principle); a change to the brain's request that piggybacks on it; an API response the brain receives, written or rewritten by hands; a command sent to the brain's stdin; or some other way.  hands may write and rewrite the brain's requests and the API responses the brain receives.  A separate Claude Code started for each side question is this mistake.  One-shot `claude` CLI checks at startup are fine; repeated `claude` CLI commands for anything that can be done another way are not.  Effort spent on a design that breaks this is wasted, and someone has to clean it up later.

- NO NEW RUFF SUPPRESSION.  No new `# noqa`, no new entry in `ignore` or `per-file-ignores`, no rule dropped from `select`, no new `extend-exclude` of code, no `--fix` accepted without reading what it removed.  The suppressions already in `pyproject.toml` and the code stay as they are; a new finding is fixed in the code.  When a rule's advice does not fit the code, the code is in the wrong shape for it: reshape it.  `ruff check .` is clean on every commit.

Follow the [Hands backward compatibility policy](AGENTS.md#backward-compatibility). External helper binaries such as Fritter are the exception.

## Tests

`make check` runs the unit layer, the tests that pass with everything outside the process refused by the OS, plus the type checks: it is the run to make on every turn, and it takes about a minute. Green on it is not green on CI, whose PR run is the unit layer in shards and the type checks, every job inside 5 minutes (test.yml), and whose `outside` run (daily, outside.yml) runs the rest: `make check-pair`, and `make check-rest` (the other tests that need the outside, fritter's Go tests and wake-training's suite among them). A test that needs a process, a socket, the speech models or a system service is marked `@pytest.mark.outside`; docs/testing.md has the layers and where a new test belongs.

<!-- BEGIN LIT INTEGRATION -->
## lit Agent-Native Workflow

This repository uses `lit` for agent-native issue tracking.

Start by running `lit quickstart` to load the workflow instructions. It prints how tickets are found, created, updated, and closed here, so running it first means the rest of your work follows the conventions this repo expects. It's a quick, read-only command — no need to check in before running it.

As you work a ticket, record its phase at each move: `lit phase <id> --to impl` when you start writing code, `lit phase <id> --to review` when its PR opens, `lit phase <id> --to merge` when review is done and the merge is under way. `lit start` puts it in `plan`, and `lit done <id>` ends it.

<!-- END LIT INTEGRATION -->
