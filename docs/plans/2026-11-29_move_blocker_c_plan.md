# `move_blocker_c` — does a ball left ≥ 2 cells from the agent restore reuse? (0017, option 2, strict)

> Written 2026-11-29 by Mehmet P. with Claude Code, before the run. [0017](../kb/decisions/0017-w2-reuse-with-a-ball.md)
> stays `Proposed`. Nothing is frozen or registered (`--no-freeze`); `{0,5} move_blocker` and
> `{0,10} move_blocker_b` are unchanged.

## What changes

`{0,13} move_blocker_c` has `{0,5} move_blocker`'s env, hook, initiation and timeout. Its goal is
`door:approach_clear ∧ carrying:none ∧ ball:away_from_agent:2`: no ball within the agent's 3×3
neighbourhood (Chebyshev distance ≥ 2), a new predicate `ball_away_from_agent(2)`.
`move_blocker_b` (ball not in the front cell) left the ball beside the agent; this rules that out too.

## Run

As the `move_blocker_b` plan: PPO, BlockedUnlockPickup, seeds 42–44, budget 600,000, `eval_every`
20,000, `--no-freeze`. Then `scripts/eval_a5_handoff.py --spec move_blocker_c --prefix
move_blocker_c_pilot --out a5_learned_handoff_c.json` (rows H0–H6, env seeds 82000–82499, frozen
Unlock skills unchanged).

## Predictions (before the run)

- STABLE on ≥ 2 of 3 seeds; more steps than `move_blocker_b` (260–360k), since it must also walk away.
- **Reuse is not restored: H5 < 0.90 on at least 2 of 3 seeds.** Reason against this option, stated up
  front: in the oracle probe the ball lay on a random reachable cell away from the door, mostly not
  next to the agent, and `get_key` still scored only 0.402. The front-cell pickup explains the ≈ 0.00
  after the learned handoff, not all of the oracle's 0.40.
- H1 above `move_blocker_b`'s 0.16–0.25, between 0.30 and 0.80.

## Reading (fixed before the run)

As 0017: option 2-strict stands if H2 and H5 ≥ 0.90 on all three seeds; then 0017 gets a recommendation
for it and W2 (T9a/T9b) can reuse the frozen Unlock skills. Otherwise option 2 is closed in both forms,
and the next step is the failure analysis by ball–agent–key geometry (`get_key_b_rows.json`,
`robust_skills/key_s*_gates.json`, this run). If `move_blocker_c` is not STABLE in the budget, it says
nothing about reuse.

## Caveats

- One frozen `get_key`; whether the ball's object id or its position triggers it stays untested.
- Trained on the code of `b77c581` and later (termination flags of 0020, Proposed).

## Result (2026-11-29)

`runs/v2/move_blocker_c_pilot_s{42,43,44}.json` (training), `runs/v2/a5_learned_handoff_c.json`; each
checkpoint reproduced its held-out score (46/50, 46/50, 47/50) before the rows were read. Nothing frozen.

Training: **STABLE on 3 of 3 seeds** at 500,000 / 460,000 / 520,000 env steps.

| Row (conditional; H5 unconditional) | seed 42 | seed 43 | seed 44 | `move_blocker_b` | `move_blocker` |
|---|---|---|---|---|---|
| H0 `move_blocker_c` (of 500) | 0.946 | 0.922 | 0.940 | 0.93–0.96 | 0.96–0.99 |
| H1 `get_key` | 0.626 | 0.577 | 0.436 | 0.17–0.27 | ≈ 0.00 |
| H2 `unlock_door` | 0.609 | 0.551 | 0.170 | 0.16–0.23 | ≈ 0.00 |
| H3 `drop_held` | 0.622 | 0.650 | 0.838 | 0.77–0.87 | — |
| H4 `pickup_box` | 0.905 | 0.873 | 0.851 | 0.86–0.90 | — |
| H5 `unlock_pickup`, unconditional | **0.324** | **0.288** | **0.114** | 0.10–0.17 | ≈ 0.00 |

Failures are all loops: `get_key` 177 / 195 / 265, `drop_held` 109 / 89 / 13, `open_door` 8 / 12 / **125**,
`pickup_box` 17 / 21 / 10. `move_blocker_c` itself, key-in-hand vs empty-hand starts: 0.966 / 0.923 /
0.974 vs 0.955 / 0.948 / 0.940.

Reading (as fixed above): **option 2-strict does not stand** (H5 0.11–0.32, H2 0.17–0.61, under 0.90 on
every seed). Option 2 is closed in both forms. Next: failure analysis by ball–agent–key geometry.

Predictions: STABLE ≥ 2 of 3: right. More steps than `move_blocker_b`: right (460–520k vs 260–360k).
H5 < 0.90 on ≥ 2 of 3: right (3 of 3). H1 in 0.30–0.80: right (0.44–0.63).

What it adds: moving the ball further from the agent helps `get_key` step by step (≈ 0.00 → 0.16–0.25 →
0.44–0.63) but does not approach 0.90, and the damage moves down the chain (`drop_held` 0.62–0.65 on two
seeds, `open_door` on the third). The frozen Unlock skills are not robust to a ball anywhere in the room,
which matches the oracle's 0.40. Changing what the handoff leaves cannot fix that; a ball-aware Unlock
library (0017 option 3, with its C2 cost) is what remains.
