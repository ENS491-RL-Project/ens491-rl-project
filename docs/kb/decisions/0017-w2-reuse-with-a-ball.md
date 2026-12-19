# 0017 — How W2 reuses the Unlock skills when a ball lies in the room

Status: Closed 2026-12-19 — no option passed its gate; not pursued under [0021](0021-mvp-scope.md)
Date: 2026-11-29   Approved by: Emir   Source: A5 probes, 2026-11-29 ([oracle](../../plans/2026-11-29_A5_transfer_probe_plan.md), [learned handoff](../../plans/2026-11-29_A5_learned_handoff_plan.md))
Reviewed by Emir: yes — 2026-12-19, accepted on the advisor chat's recommendation (Emir delegated the call)

## Problem
The frozen `get_key` (and so `unlock_door`, `unlock_pickup`) fails once a ball lies in the room:
0.402 with the ball moved by an oracle, 0.00 after a learned `move_blocker` (0/493, 2/480, 1/483), against
0.98 with the ball removed. After the learned handoff the ball is in the cell in front of the agent and
`get_key` picks it up and loops on `pickup`. W2 (T9a vs T9b) cannot start from the nodes as they are.
Nothing below is decided or implemented.

## Options
1. **A new `get_key` on the BlockedUnlockPickup start** (a copy node, e.g. `get_key_b`, trained with the
   learned handoff or the oracle as its reset hook), with `unlock_door_b` and `unlock_pickup_b` above it.
   Leaves frozen nodes untouched; adds a node per ball-affected skill (C2 cost: nodes per task).
2. **Change what `move_blocker` leaves**: a new `move_blocker` whose goal also needs the ball out of the
   agent's front cell or far from it. Reuses every Unlock skill unchanged; a new spec and hash, and it
   fits only this handoff.
3. **Retrain the Unlock skills with balls in their reset distribution.** Fixes it at the source but
   touches nodes that are FROZEN and never retrained (CLAUDE.md); it would be new nodes anyway.

## Evidence
The experiment that settles it, not an argument:
- Train option 2 first (cheapest: one primitive, ~4 minutes a seed): `move_blocker_b` with goal
  `door approach clear ∧ hand empty ∧ ball not in the front cell`, seeds 42–44, same budget and stopping
  rule as the pilot. Then rerun `scripts/eval_a5_handoff.py` rows H1, H2, H5 on its checkpoints.
  Option 2 stands if H2 and H5 ≥ 0.90 on all three seeds.
- If not, train `get_key_b` (option 1) on the same handoff and score H1 and, for retention, `get_key`'s
  home row (Unlock, 0.98). Whichever option reaches H5 ≥ 0.90 at the lowest total env steps is the
  cost point for C2.
- Open: whether the ball's object id or its position in the view makes `get_key` pick it up (one frozen
  checkpoint, one pilot seed). A swapped-colour ball probe would say; it does not change the options.

## Result so far (2026-11-29, status stays Proposed)
Option 2 as specified ("ball not in the front cell") was run: `move_blocker_b` STABLE on 3 of 3 seeds, but
H2 / H5 after its handoff are 0.15–0.22 / 0.10–0.17, far under the 0.90 bar; `get_key` rises from ≈ 0.00 to
0.16–0.25 and `drop_held` / `pickup_box` also lose ground ([plan and result](../../plans/2026-11-29_move_blocker_b_plan.md),
[`results.md`](../results.md)). A stricter variant of option 2 (the ball at distance ≥ 2) is untested. Next: option 1,
`get_key_b`.

Option 1, stage 1 (`get_key_b` only, 2026-11-29): STABLE on 1 of 3 seeds; after the handoff 0.92–0.95 on two seeds
(handoffs it never trained on included), but Unlock retention 0.74–0.80 and the frozen `open_door` after it
0.41–0.64, so it does not pass either ([plan and result](../../plans/2026-11-29_get_key_b_plan.md)). Untested:
a mixture that includes Unlock/DoorKey starts, with `open_door` treated the same (option 3 as new nodes).

Option 2-strict (`move_blocker_c`, no ball in the agent's 3×3 neighbourhood, 2026-11-29): STABLE 3 of 3, but
`get_key` 0.44–0.63 and `unlock_pickup` 0.11–0.32 after its handoff, with `drop_held` and `open_door` failing too
([plan and result](../../plans/2026-11-29_move_blocker_c_plan.md)). Option 2 is closed. The other agent's mixture
candidate `get_key_robust` (option 3, key only) keeps the home task (Unlock 0.90–0.97) but reaches 0.63–0.88
after the handoff ([report](../../plans/2026-11-29_development_execution_report.md) §1). Remaining: option 3 as a
ball-aware Unlock library (key, door, drop, and the selectors above them), costed as new nodes for C2.

Scope decision (user, 2026-12-07): W2 is closed as a negative result for the existing library; option 3 as a
ball-aware library is not built. No candidate reached H2 / H5 ≥ 0.90 on all three maker seeds (best H5 0.32 over 500,
0.34 given a successful maker). Full table with sources: [W2 close-out](../../plans/2026-12-08_W2_closeout.md).
Closed 2026-12-19 under [0021](0021-mvp-scope.md); the options and results above stay as the record of a negative result.

## Affects
W2 ([open-questions](../open-questions.md), Does reuse pay?); the `move_blocker` spec in
`scripts/h7_nodes.py` (a new spec string, not a change to `{0,5} move_blocker`); C2.
