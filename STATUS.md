# EBAIF — status

_Last verified: 2026-12-27_

**State: LIBRARY GREEN / WORK PARKED.** The framework's local test suite passes. The
outcome-fitness + game-bridge changes from the December 18 IronHaven evolution work were
sitting uncommitted in this checkout; they are now committed on a local WIP branch so they
cannot be lost. That bridge is parked and not authorised for release (see `../docs/` and
`../integration/STATUS.md`).

## Git

- Branch: `wip/outcome-fitness-2026-12-27` (created from `main` @ `b884072`).
- Commit: the Dec 18 source/test changes were committed as a WIP: `agent.py`,
  `behavior_genome/evaluator.py`, three updated test files, new `consensus/protocol.py`,
  `consensus/reputation.py`, `outcome_fitness.py`, and two new outcome-fitness tests.
  The commit also includes the regenerated tracked `.pyc` files and a new root `conftest.py`.
- `main` is untouched at `b884072` (original upstream merge). No push was done.

## Verified 2026-12-27

| Check | Result |
| --- | --- |
| `python -m pytest EBAIF/tests -q` (from workspace root) | **18 passed in 3.05 s** |
| same suite run from inside `EBAIF/` | **18 passed in 2.69 s** |

`EBAIF/conftest.py` was added so the suite finds both `ebaif` (in `src/`) and `src.ebaif`
no matter which directory pytest is started from.

## What this project is

Emergent Behavior AI Framework — an experimental Python agent/behaviour-evolution library:
behaviour genomes, consensus validation, emergent agents, outcome-based fitness.
`README.md`, `PROJECT_STATUS.md`, `DEPLOYMENT_GUIDE.md`, examples and benchmarks are in this folder.

## Honest state of the claims

The README/PROJECT_STATUS language ("revolutionary", "production ready", "distributed consensus")
is original project copy, not an independent validation. What is actually verified now: the
18 local tests pass and imports work. Do not treat it as production-ready evidence without
a fresh review.

## Open / next

- Parked: playable in-game IronHaven↔EBAIF demo, dashboard UI, Postgres migration — see
  `../docs/implementation-checklist.md` and `../integration/STATUS.md`.
- Decide whether the WIP branch should be merged, rebased, or discarded.

## Deployable package (2026-12-27)

- Built `dist/ebaif-0.1.0-py3-none-any.whl` (79 KB) with `python -m pip wheel . --no-deps --no-build-isolation -w dist`; installed into a temp target and imported `ebaif.behavior_genome.genome.BehaviorGenome` OK. Tests still 18/18. Do not run from an old wheel — rebuild after source changes.

