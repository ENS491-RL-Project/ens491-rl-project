# `get_key_b` — option 1 of decision 0017, stage 1: a `get_key` trained on the real handoff

> Written 2026-11-29 by Mehmet P. with Claude Code, before the run. [0017](../kb/decisions/0017-w2-reuse-with-a-ball.md)
> stays `Proposed`; this is the experiment it names for option 1 after
> [option 2 failed](2026-11-29_move_blocker_b_plan.md). Nothing is frozen or registered (`--no-freeze`).

## What is trained

`{0,11} get_key_b`: `{0,1} get_key`'s goal (`carrying:key`), initiation and timeout, env
BlockedUnlockPickup only. Reset hook, a mixture with probability 0.5 each (as pickup_box spec 3):
- **handoff:** the learned `move_blocker` (pilot seed 42 checkpoint, argmax, TRAINING) runs inside the
  reset on the real start; the episode is kept only if it left door approach clear, hand empty;
- **start:** `randomize_agent_pose(anchor="key")` on the unmodified layout (ball at the door).

PPO, seeds 42–44, budget 600,000, `eval_every` 20,000, 8 envs, same stopping rule, `--no-freeze`.

## Rows (env seeds 83000–83499, argmax, unchanged frozen `open_door`)

For each `get_key_b` seed and each of the three pilot `move_blocker` checkpoints as handoff maker
(seed 42 = the one it trained on, 43 and 44 = handoffs it never saw), no reset hook:

| Row | Node | Started after |
|---|---|---|
| G1 | `get_key_b` | `move_blocker` |
| G2 | `open_door` | `move_blocker`, `get_key_b` |

Retention: **G3** `get_key_b` on Unlock with `get_key`'s own hook, held-out seeds (frozen `get_key`: 1.00).
Self-check: each loaded `get_key_b` reproduces its recorded held-out score under its training hook.

## Predictions (before the run)

- STABLE on 3 of 3 seeds, within 200k–450k steps (`get_key` took 180k).
- G1 ≥ 0.90 with the seed-42 handoff; ≥ 0.80 but at least 0.05 lower with seeds 43 and 44.
- G2 ≥ 0.90.
- G3 between 0.90 and 0.98 (a copy trained on another start distribution loses a little at home).

## Reading (fixed before the run)

Stage 1 passes if G1 ≥ 0.90 for every `get_key_b` seed and every handoff maker, and G3 ≥ 0.90 on every
seed. Then stage 2 (`unlock_door_b`, `unlock_pickup_b`, retrained selectors over `get_key_b`) is the
next experiment. If G1 passes only with the seed-42 maker, the node learned one handoff, not the ball
state; if G3 fails, it traded the home task for the new one (a cost for C2).

## Caveats

- Stage 1 does not show T9a/T9b work; the composites above `get_key` would be new nodes.
- The pilot `move_blocker` is TRAINING, not registered (0017's reading uses the same checkpoints).
- Trained on the code of the commit that follows `a6e62b6` (termination flags as in that commit).

## Result (2026-11-29)

`runs/v2/get_key_b_pilot_s{42,43,44}.json` (training), `runs/v2/get_key_b_rows.json`
(`scripts/eval_get_key_b.py`); each checkpoint reproduced its recorded held-out score. Nothing frozen.
G1 and G2 are conditional (episodes where the prefix reached its goal), as in the A5 plans.

Training: **STABLE on 1 of 3 seeds** (44, at 480,000 steps). Seed 43 peaked at 0.92 and sat at 0.90
(Wilson lower bound 0.786, under 0.80) to the end; seed 42 plateaued near 0.78. Held-out 39/50, 43/50, 46/50.

| `get_key_b` seed | G1 maker 42 | G1 maker 43 | G1 maker 44 | G2 (`open_door`) makers 42 / 43 / 44 | G3 Unlock |
|---|---|---|---|---|---|
| 42 | 0.767 | 0.621 | 0.474 | 0.384 / 0.510 / 0.637 | 37/50 (0.74) |
| 43 | 0.934 | 0.933 | 0.922 | 0.574 / 0.413 / 0.536 | 40/50 (0.80) |
| 44 | 0.949 | 0.933 | 0.916 | 0.637 / 0.492 / 0.579 | 39/50 (0.78) |

(frozen `get_key` at home on Unlock: 1.00.) Failures in G1 are all `loop:{0,11} get_key_b`.

Reading (as fixed above): **stage 1 does not pass.** G1 ≥ 0.90 holds for seeds 43 and 44 with all three
handoff makers but not for seed 42, and G3 is 0.74–0.80 on every seed, under 0.90. Option 1 as specified
(a BlockedUnlockPickup-only `get_key_b`) is rejected: it buys the handoff state with the home task, and
the chain after it still breaks (the frozen `open_door` scores 0.41–0.64 once `get_key_b` has run).

Predictions: G1 on the training maker ≥ 0.90: right for 2 of 3 seeds. STABLE 3 of 3 within 200–450k:
wrong (1 of 3, 480k). "Unseen makers ≥ 0.05 lower": wrong (the seed-43 and seed-44 nodes score the same on
unseen makers, within 0.02). "G2 ≥ 0.90": wrong (0.38–0.64). "G3 between 0.90 and 0.98": wrong (0.74–0.80,
below the range).

What it leaves open: the ball state is learnable for `get_key` (0.92–0.95 on two seeds, on handoffs from
`move_blocker` checkpoints it never saw), so the failure is not "a ball cannot be handled". The costs
are elsewhere: home retention (a node trained on BlockedUnlockPickup only) and the next skill in the
chain. An untested variant fixes the first by construction: train on a mixture that includes
Unlock/DoorKey starts (as `get_key` itself does), and give `open_door` the same treatment. That is
option 3 of 0017 done as new nodes, not a fix to this node.
