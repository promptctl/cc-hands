# Type checks

pyrefly checks two Python projects: the root `hands` project (`src`, `tests`, `scripts`) and `wake-training`
(`src`, `tests`). `make check-types` runs both: `uv run pyrefly check` at the root, and
`uv run --locked pyrefly check` in `wake-training/`.

## Tool

Each project's dev group depends on `pyrefly>=1.5.0`. The root venv runs 1.5.0.

## Configuration

Each project's `[tool.pyrefly]` in its `pyproject.toml` sets `preset = "strict"`, and `[tool.pyrefly.errors]` sets
each kind the design wants to `"error"`.

- `enabled-ignores = ["pyrefly"]`: only `# pyrefly: ignore[code]` suppresses.
- Decision: `unused-parameter = "error"`.
- Scripts: `[[tool.pyrefly.sub-config]]` with `matches = "scripts"` turns off nine Any-family kinds for `scripts/`:
  `unknown-attribute-type`, `unknown-from-error`, `unknown-attribute-access`, `implicit-any-type-argument`,
  `unknown-variable-type`, `implicit-any-parameter`, `unknown-argument-type`, `unknown-return-type`,
  `implicit-any-lambda`.

## Suppression

The goal is none: no `# type: ignore`, no `# pyrefly: ignore`, no `# noqa` in the code. Two `# noqa` remain:

- `scripts/record_turns.py:44`: `# noqa: E402`
- `wake-training/src/wake_training/recipe.py:87`: `# noqa: E402`

Seven `# type: ignore` comments are removed, in `tests/test_catch_up.py`, `tests/test_clock.py`, `tests/test_ptt.py`,
and `wake-training/tests/test_recipe.py`.

## Any

The config makes these kinds errors: `explicit-any`, `explicit-any-use`, `implicit-any`, `no-any-return`,
`partially-unknown-type`, `unannotated-return`, and the `unknown-*` kinds. `Any` is not used: data that is unknown is
typed as `object` or as a model, then narrowed at the boundary.

## Absent from 1.5.0

Twelve kinds are not in pyrefly 1.5.0. The installed 1.5.0 binary rejects each one in config. They are left out of
`[tool.pyrefly.errors]`:

- `ignore-without-code`
- `invalid-ignore-comment`
- `any-function-decorator`
- `untyped-import-no-stubs`
- `redundant-type-check`
- `unnecessary-type-var`
- `possibly-unsolved-type-var`
- `bad-override-descriptor`
- `bad-descriptor-inheritance`
- `property-type-mismatch`
- `unsafe-multiple-inheritance`
- `import-cycle`

They will be supported in a future pyrefly release. When an installed release supports one, add it to
`[tool.pyrefly.errors]` in both projects as `"error"`.

Outstanding: check these names against the repo's 1.5.0 tag (`facebook/pyrefly`, tag `1.5.0`).

## Status

Counts from `pyrefly check` on the working tree, with the configuration above.

Root project: 10,332 errors. wake-training: 85 errors.

| Kind | Root | wake-training |
| --- | ---: | ---: |
| partially-unknown-type | 6,531 | 7 |
| unused-call-result | 1,655 | 29 |
| explicit-any-use | 992 | 40 |
| unused-parameter | 325 | 2 |
| protected-access | 199 | 0 |
| explicit-any | 127 | 1 |
| not-callable | 120 | 0 |
| missing-attribute | 94 | 0 |
| bad-argument-type | 69 | 1 |
| implicit-reexport | 45 | 0 |
| method-assign | 29 | 1 |
| implicit-any-empty-container | 27 | 0 |
| no-any-return-explicit | 25 | 0 |
| untyped-function-decorator | 12 | 0 |
| untyped-import | 10 | 3 |
| unknown-argument-type | 10 | 0 |
| implicit-any-lambda | 7 | 0 |
| bad-assignment | 6 | 1 |
| unknown-attribute-access | 5 | 0 |
| missing-super-call | 5 | 0 |
| implicitly-defined-attribute | 4 | 0 |
| bad-return | 4 | 0 |
| missing-module-attribute | 4 | 0 |
| unknown-variable-type | 4 | 0 |
| unannotated-return | 3 | 0 |
| bad-index | 3 | 0 |
| not-iterable | 3 | 0 |
| unknown-return-type | 2 | 0 |
| bad-override | 2 | 0 |
| implicit-any-parameter | 2 | 0 |
| non-exhaustive-match-open-type | 1 | 0 |
| no-matching-overload | 1 | 0 |
| unsupported-operation | 1 | 0 |
| deprecated | 1 | 0 |
| uninitialized-instance-variable | 1 | 0 |
| unnecessary-comparison | 1 | 0 |
| unused-import | 1 | 0 |
| implicit-any-attribute | 1 | 0 |

## Burn-down order

1. Mechanical kinds first: `unused-import`, `unannotated-return`, `unused-parameter`, `implicit-reexport`,
   `missing-super-call`, `uninitialized-instance-variable`.
2. The Any family, from the leaves of the import graph inward: `partially-unknown-type`, `explicit-any-use`,
   `explicit-any`, `no-any-return-explicit`, `implicit-any-empty-container`, and the `unknown-*` kinds.
