# EBAIF — status record

> **Historical record — not the workspace's current-state board.** Current state and next steps
> live only in the [workspace README](../README.md). This file keeps the dated build and
> verification evidence from 27–28 December 2026.

_Last verified in this record: 2026-12-28 (pushed to main)._

**Recorded outcome: LIBRARY GREEN / WORK PARKED.** The framework's local test suite passes. The
outcome-fitness + game-bridge changes from the December 18 IronHaven evolution work were
sitting uncommitted in this checkout; they were committed and pushed on 28 December. That
bridge is still parked and not authorised for release (see `../docs/` and
`../integration/STATUS.md`). Current repository state is intentionally not recorded here.

## Git history recorded on 28 December

- On 2026-12-28 (after the user's "push all to main"), `main` was pushed to `origin/main` with
  the 18 December outcome-fitness and bridge changes. The last tip recorded in that pass was
  **`062534a`**. The repo had been archived/read-only; it was unarchived as the owner to accept
  the push.
- The old `wip/outcome-fitness-2026-12-27` branch points at the same code tip. Its changes are
  already on `main`; there is no merge/rebase decision left for that work. Any later docs-only
  commits are tracked only in the [workspace README](../README.md).
- Commit: the Dec 18 source/test changes were committed as a WIP: `agent.py`,
  `behavior_genome/evaluator.py`, three updated test files, new `consensus/protocol.py`,
  `consensus/reputation.py`, `outcome_fitness.py`, and two new outcome-fitness tests.
  The commit also includes the regenerated tracked `.pyc` files and a new root `conftest.py`.
- History: `b884072` (original upstream merge) → WIP `8d31fc8` → docs `2ab9197` → deploy `d6b7b31`
  → doc fix `fbee6db` → status docs `062534a`.

## Verification record (2026-12-27)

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

## Open work notes (as of 28 December 2026)

- Parked: playable in-game IronHaven↔EBAIF demo, dashboard UI, Postgres migration — see
  `../docs/implementation-checklist.md` and `../integration/STATUS.md`.
- No merge/rebase decision remains for the Dec 18 WIP: it is already on `main`. The old
  same-tip WIP branch is optional cleanup only.
- Resume work only on the user's request; current state and next steps are in the
  [workspace README](../README.md).

## Deployable package (2026-12-27)

- Built `dist/ebaif-0.1.0-py3-none-any.whl` (79 KB) with `python -m pip wheel . --no-deps --no-build-isolation -w dist`; installed into a temp target and imported `ebaif.behavior_genome.genome.BehaviorGenome` OK. Tests still 18/18. Do not run from an old wheel — rebuild after source changes.
