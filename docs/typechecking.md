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

The goal is none: no `# type: ignore`, no `# pyrefly: ignore`, no `# noqa` in the code.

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


ion above.

## Burn-down order

1. Mechanical kinds first: `unused-import`, `unannotated-return`, `unused-parameter`, `implicit-reexport`,
   `missing-super-call`, `uninitialized-instance-variable`.
2. The Any family, from the leaves of the import graph inward: `partially-unknown-type`, `explicit-any-use`,
   `explicit-any`, `no-any-return-explicit`, `implicit-any-empty-container`, and the `unknown-*` kinds.
