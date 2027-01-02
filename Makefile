.PHONY: check check-mini-player check-unit check-types check-discovery check-portable check-contracts check-linux-adapters check-pair check-rest check-native-adapters audit

# Each pytest target writes its own report log under `.pytest_cache` for `tests/costs.py`.

# The unit layer, held to nothing outside the process by the OS (docs/testing.md), and the type checks: what an agent runs
# on every turn.
check: check-unit check-types check-contracts

ifeq ($(shell uname -s),Darwin)
check check-native-adapters: check-mini-player
endif

# The presentation tests run with no application or window server. Compile the AppKit adapter only.
check-mini-player:
	clang -fobjc-arc -Werror -fsyntax-only mac-app/setup.m
	@mkdir -p build
	clang -fobjc-arc -Werror -framework Foundation -o build/check-mini-player scripts/verify-mini-player.m
	build/check-mini-player

# The native unit layer. SHARD=K/N runs the Kth of N shards (tests/shards.py).
SHARD ?= 1/1
check-unit:
	uv run pytest --layer=unit --shard=$(SHARD) --report-log=.pytest_cache/$@-log.jsonl

# Type checks against the desktop environment and the Darwin-only wake-training lock.
check-types:
	uv run pyrefly check
	cd wake-training && uv run --locked pyrefly check

# The discovery behavior runs straight from source on a Python 3.12+ interpreter.
check-discovery:
	PYTHONPATH=src:tests python3 -S -m unittest -v test_process_discovery

# [LAW:locality-or-seam] The contracts, domain behavior, parsers and concurrency cases here carry their own fixtures.
check-portable:
	PYTHONPATH=tests uv run --locked pytest --noconftest -p ci_reports --report-log=.pytest_cache/$@-log.jsonl \
		tests/test_bearer.py tests/test_channel_contract.py tests/test_children_contract.py \
		tests/test_listen_contract.py tests/test_pseudoterminals_contract.py tests/test_processes_contract.py \
		tests/test_terminal_contract.py tests/test_terminals_contract.py \
		tests/test_phone_wire.py tests/test_session_overview.py tests/test_naming.py tests/test_permissions.py \
		tests/test_reducer.py tests/test_drafts.py tests/test_pending.py tests/test_reach.py \
		tests/test_summarytree.py tests/test_context.py tests/test_steps.py tests/test_questions.py \
		tests/test_wire.py tests/test_screen.py tests/test_backfill.py tests/test_claudestate.py tests/test_membership.py \
		tests/test_clock.py tests/test_longpoll.py tests/test_tasks.py tests/test_thread_ownership.py \
		tests/test_macpkg.py tests/test_release_draft.py tests/test_release_notes.py

# The phone consumer uses the same interactions as the portable provider.
check-contracts:
	node --test tests/phone-*.test.mjs

# The Linux transport, process and hub tests use their own fixtures.
check-linux-adapters:
	PYTHONPATH=tests uv run --locked pytest --noconftest -p ci_reports --report-log=.pytest_cache/$@-log.jsonl \
		tests/test_native_call.py tests/test_headless_hub.py tests/test_processes_contract_kernel.py \
		tests/test_spoolreader.py tests/test_brain_eval.py::test_the_prompt_names_no_tool_the_daemon_does_not_give

# The native streaming pair's real speech-model cases.
check-pair:
	uv run pytest -m outside tests/test_streaming.py --report-log=.pytest_cache/$@-log.jsonl

# The other Python native outside cases, then the component suites.
check-rest:
	uv run pytest -m outside --ignore=tests/test_streaming.py --report-log=.pytest_cache/$@-log.jsonl
	$(MAKE) check-native-adapters

# Component behavior and adapter checks on the signing Mac.
check-native-adapters:
	cd fritter && go test -race ./...
	cd wake-training && uv run --locked pytest

# The tests marked `outside` under the unit layer's hold, each expected to be refused: one that is not does not need its
# mark. Run it when a test moves down.
audit:
	uv run pytest --layer=audit --report-log=.pytest_cache/$@-log.jsonl
