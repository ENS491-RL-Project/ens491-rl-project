# `move_blocker_b` — does a ball that is not in the front cell restore reuse? (decision 0017, option 2)

> Written 2026-11-29 by Mehmet P. with Claude Code, before the run. [0017](../kb/decisions/0017-w2-reuse-with-a-ball.md)
> stays `Proposed`: this is the experiment it names, not its implementation. Nothing is frozen or
> registered (`--no-freeze`); `{0,5} move_blocker` is unchanged.

## What changes

`{0,10} move_blocker_b` has `{0,5} move_blocker`'s env, hook, initiation and timeout. Its goal adds one
conjunct: `door:approach_clear ∧ carrying:none ∧ front:not:ball`. A new predicate `front_not("ball")`
reads `StateView.front_type`. Nothing else differs (new node id, hence a new `spec_hash`).

## Run

PPO, BlockedUnlockPickup, seeds 42–44, budget 600,000, `eval_every` 20,000, same stopping rule as the
pilot, `--no-freeze`. Then `scripts/eval_a5_handoff.py --spec move_blocker_b` (rows H0–H6 as in the
[learned-handoff plan](2026-11-29_A5_learned_handoff_plan.md), env seeds 82000–82499, unchanged
`get_key`, `unlock_door`, `unlock_pickup`).

## Predictions (before the run)

- `move_blocker_b` reaches STABLE on ≥ 2 of 3 seeds, in more steps than the pilot's 300–380k (a harder goal).
- It does **not** restore reuse: H5 < 0.90 on at least 2 of 3 seeds. Reason: the agent can drop the
  ball and turn 90°; the ball then lies next to it, and `get_key` picks up what is in front of it
  after its own turns. H1 between 0.10 and 0.70.
- It may help partly (H1 above the learned handoff's ≈ 0.00 on all three seeds).

## Reading (fixed before the run)

Per 0017: option 2 stands if H2 and H5 ≥ 0.90 on all three seeds. Otherwise option 2 as specified is
rejected and `get_key_b` (option 1) is the next experiment. If `move_blocker_b` is not STABLE within the
budget, the result is "not learnable at this budget" and says nothing about reuse.

## Caveats

- Not the same as "ball far from the agent": a stricter goal (distance ≥ 2) is another spec.
- One frozen `get_key`; the cause of its pickup (object id or position in view) stays untested.
- Trained on the code of the commit that follows `a6e62b6` (termination flags as in that commit).

## Result (2026-11-29)

`runs/v2/move_blocker_b_pilot_s{42,43,44}.json` (training), `runs/v2/a5_learned_handoff_b.json`
(`scripts/eval_a5_handoff.py --spec move_blocker_b`); each checkpoint reproduced its held-out score
(45/50, 41/50, 44/50) before the rows were read. Nothing frozen.

Training: **STABLE on 3 of 3 seeds** at 260,000 / 300,000 / 360,000 env steps (pilot `move_blocker`:
360,000 / 300,000 / 380,000).

Rows, env seeds 82000–82499, unconditional (over all 500); `move_blocker` from the
[learned-handoff plan](2026-11-29_A5_learned_handoff_plan.md) in brackets:

| Row | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| H0 `move_blocker_b` | 479/500 (0.958) [493] | 463/500 (0.926) [480] | 465/500 (0.930) [483] |
| H1 `get_key` | 81 (0.162) [0] | 127 (0.254) [2] | 103 (0.206) [1] |
| H2 `unlock_door` | 77 (0.154) [0] | 108 (0.216) [2] | 77 (0.154) [1] |
| H3 `drop_held`, conditional | 59/77 (0.766) | 94/108 (0.870) | 65/77 (0.844) |
| H4 `pickup_box`, conditional | 51/59 (0.864) | 85/94 (0.904) | 58/65 (0.892) |
| H5 `unlock_pickup` | 51 (0.102) [0] | 85 (0.170) [2] | 58 (0.116) [1] |

Failures: `get_key` loops dominate (398 / 336 / 362 of the H0 successes); `open_door` loops 4 / 19 / 26,
`drop_held` 18 / 14 / 12, `pickup_box` 8 / 9 / 7. Key-in-hand starts of `move_blocker_b` itself: 0.910 /
0.910 / 0.953; empty-hand starts higher in two of three seeds.

Reading (as fixed above): **option 2 as specified does not stand.** H2 and H5 are 0.15–0.22 and
0.10–0.17, far under 0.90, on all three seeds. It helps partly: `get_key` after the handoff goes from
≈ 0.00 to 0.16–0.25. `get_key_b` (option 1) is the next experiment in 0017.

Predictions: STABLE ≥ 2 of 3 seeds: right. "H5 < 0.90 on at least 2 of 3": right (all 3). H1 in
0.10–0.70: right (0.16–0.25). "Partly helps": right. "More steps than the pilot": wrong (260–360k, the
pilot 300–380k). Not predicted: the chain after `get_key` is now also damaged (`drop_held` 0.77–0.87,
`open_door` loops), so a ball left beside the agent is a problem for more than one frozen skill.
