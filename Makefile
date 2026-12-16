.PHONY: check check-unit check-types outside-plan outside-job check-subprojects audit

# Each target below that runs pytest writes the report log `.pytest_cache/<target>-log.jsonl`: a run of one does not replace
# another's, and CI's cost report reads the log of the target its job ran (tests/costs.py).

# The unit layer, held to nothing outside the process by the OS (docs/testing.md), and the type checks: what an agent runs
# on every turn.
check: check-unit check-types

# The unit layer. SHARD=K/N runs the Kth of N shards of it (tests/shards.py): test.yml's `unit` jobs each run one, and a run that
# names none is the 1st of 1.
SHARD ?= 1/1
check-unit:
	uv run pytest --layer=unit --shard=$(SHARD) --report-log=.pytest_cache/$@-log.jsonl

# test.yml's `types` job.
check-types:
	uv run pyrefly check
	cd wake-training && uv run --locked pyrefly check

# The tests marked `outside`, planned into outside.yml's jobs (tests/outsideplan.py): it prints each job, and stops naming a
# test that alone is more than half a job. With `check` and `check-subprojects`, the whole suite: `check` runs the tests not
# marked `outside`, and the plan's jobs together the ones that are.
PLAN ?= .pytest_cache/outside-plan.json
outside-plan:
	uv run pytest -m outside --collect-only -q --plan-to=$(PLAN)

# The JOBth job of the plan at PLAN, as outside.yml's jobs each run one: its tests end at the plan's deadline after STARTED,
# in seconds since the epoch: the job's start as GitHub records it, which outside.yml's job reads in its first step, and
# a run here reads as it starts.
STARTED ?= $(shell date +%s)
outside-job:
	uv run pytest -m outside --job=$(PLAN):$(JOB) --job-started=$(STARTED) --report-log=.pytest_cache/$@-log.jsonl

# fritter's Go tests and wake-training's suite: outside.yml's job of the two.
check-subprojects:
	cd fritter && go test -race ./...
	cd wake-training && uv run --locked pytest

# The tests marked `outside` under the unit layer's hold, each expected to be refused: one that is not does not need its
# mark. Run it when a test moves down.
audit:
	uv run pytest --layer=audit --report-log=.pytest_cache/$@-log.jsonl
