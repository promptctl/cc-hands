.PHONY: check check-unit check-types check-outside check-fritter check-wake-training outside-plan fetch-weights audit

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

# The tests marked `outside`, with no hold: the speech models, the pinned Claude Code, a Chrome page. outside.yml's jobs each run
# one shard (SHARD=K/N) of the tests of the modules PATHS names (space-separated) that load exactly the groups of weights WEIGHTS
# names (hands/voice/hub.py, comma-separated, or `none`), its session ending where the limit of a job whose first step ran at
# STARTED (seconds since the epoch) leaves it (tests/outside_jobs.py); with none of them the run takes every test and fetches
# every group, as a developer's whole run does.
check-outside:
	uv run pytest $(PATHS) --layer=outside --shard=$(SHARD) $(if $(WEIGHTS),--weights=$(WEIGHTS)) $(if $(STARTED),--job-started=$(STARTED)) --report-log=.pytest_cache/$@-log.jsonl

# outside.yml's `plan` job: the outside jobs the tree's outside tests and their costs ask for (tests/outside_jobs.py), appended to
# PLAN as GITHUB_OUTPUT takes them, from the collection of an outside session that loads no weights, whose fetches before it
# fill the caches every test job restores.
outside-plan:
	PYTHONPATH=tests uv run pytest --layer=outside --weights=none --collect-only -qq -p outside_jobs --outside-plan=$(PLAN)

# outside.yml's `weights` job: the weights of the groups GROUP names, comma-separated, into the hub's cache, which the job saves
# for the jobs that restore them.
fetch-weights:
	uv run python tests/fetches.py --weights=$(GROUP)

# fritter's Go tests and wake-training's suite, each a job of outside.yml. With `check` and `check-outside`, the whole suite.
check-fritter:
	cd fritter && go test -race ./...

check-wake-training:
	cd wake-training && uv run --locked pytest

# The tests marked `outside` under the unit layer's hold, each expected to be refused: one that is not does not need its
# mark. Run it when a test moves down.
audit:
	uv run pytest --layer=audit --report-log=.pytest_cache/$@-log.jsonl
