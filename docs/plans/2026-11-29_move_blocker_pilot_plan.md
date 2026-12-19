# `move_blocker` pilot — can the missing W2 primitive be learned, and where does it stall?

> Written 2026-11-29 by Mehmet P. with Claude Code. A pilot, not H-7b: nothing is frozen or registered
> (`--no-freeze`), the spec in `scripts/h7_nodes.py` is unchanged, and the budget below is not H-7b's.
> Prepares the W2 plan and the A5 follow-up ([A5 probe](2026-11-29_A5_transfer_probe_plan.md)).

## Run

`{0,5} move_blocker` (goal: door approach clear and hand empty; hook: carrying key with p 0.5, random
pose), env BlockedUnlockPickup, PPO, seeds 42–44, budget 600,000 env steps, `eval_every` 20,000,
8 envs, same stopping rule as every primitive. Measured speed: 2,353 steps/s, about 4.5 min a run.
Output: `runs/v2/move_blocker_pilot_s{42,43,44}.json` and `.log`.

## Recorded

Steps to STABLE or the last stopping evaluation, held-out score (50 seeds), learning curve.
Held-out failures split by start (key in hand / empty hand) with a label (`loop` / `timeout` / `env_ended`)
by the same rule as the system observation.

## Predictions (before the run)

- Empty-hand starts are learned, key-in-hand starts stall (it must drop the key, then pick up and
  place the ball: the same multi-object pattern as `pickup_box`).
- Not STABLE within 600,000 on at least 2 of 3 seeds; held-out 0.5–0.8.
- Failures are loops.

## Reading

STABLE on ≥ 2 of 3 seeds: `move_blocker` is learnable at this spec, W2 proceeds to the rebuild question
raised by the A5 probe. Otherwise it stalls, and the split by start says where.

## Result (2026-11-29)

`runs/v2/move_blocker_pilot_s{42,43,44}.json` and `.log`; 2.0–2.5 min each, nothing frozen.

| Seed | STABLE at (env steps) | Held-out (50) |
|---|---|---|
| 42 | 360,000 | 48/50 (0.96) |
| 43 | 300,000 | 46/50 (0.92) |
| 44 | 380,000 | 48/50 (0.96) |

Reading: **STABLE on 3 of 3 seeds**, so `move_blocker` is learnable at this spec. The predictions were
wrong: it did not stall, and it needed 300–380k of the 600k, with the curve rising from about 100k.

Not done: the split of failures by start (key in hand / empty hand) and by label was planned under
"Recorded" but the training script does not write it, and the held-out failures are only 2–4 per
seed. The prediction about key-in-hand starts is therefore untested, not refuted.
