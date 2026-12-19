# A5 with the learned `move_blocker` — do the frozen Unlock skills survive its real handoff?

> Written 2026-11-29 by Mehmet P. with Claude Code. Evaluation only: the three pilot checkpoints
> ([pilot](2026-11-29_move_blocker_pilot_plan.md)) are loaded from `runs/training/` as TRAINING nodes;
> nothing is frozen, registered or retrained. Follows the [A5 oracle probe](2026-11-29_A5_transfer_probe_plan.md),
> whose caveat was that a learned `move_blocker` leaves the agent next to the ball, not at its start pose.

## Rows

Env BlockedUnlockPickup, no reset hook (the real start: ball on the door's approach cell, empty hand),
env seeds 82000–82499, argmax, through the `Executor`, one block per pilot seed (42, 43, 44):

| Row | Node | Started after |
|---|---|---|
| H0 | `move_blocker` | episode start |
| H1 | `get_key` | `move_blocker` |
| H2 | `unlock_door` | `move_blocker` |
| H3 | `drop_held` | `move_blocker`, `unlock_door` |
| H4 | `pickup_box` | `move_blocker`, `unlock_door`, `drop_held` |
| H5 | `unlock_pickup` | `move_blocker` |

Plus **H6**: `move_blocker` under its own training hook (key in hand with p 0.5, random pose), 500 seeds,
split by what the hand holds at the start. This is the split the pilot did not record.

Each row is reported twice: conditional (episodes where the prefix reached its goal) and
unconditional (over all 500). Failure labels as in the A5 probe (`_InvocationCycle`).

Self-check: each loaded `move_blocker` reproduces its pilot held-out score (48/50, 46/50, 48/50) on the
held-out seeds under its own hook.

## Predictions (before the run)

- H0 ≥ 0.95 on all three seeds.
- Learned handoff is better than the oracle's but still broken: H1 0.5–0.9 (oracle 0.40, removed 0.98),
  because the ball still lies on the floor of the room. H5 unconditional ≤ 0.6.
- If the learned handoff were as good as a removed ball (H1 ≥ 0.95), the oracle probe overstated the problem.
- H6: key-in-hand starts are lower than empty-hand starts by ≥ 0.05.
- The three seeds differ by ≥ 0.10 on H1 or H5 (where the ball is put down differs by seed).

## Readings (fixed before the run)

- **Reuse branch**, same rule as the A5 plan, on the unconditional score and per seed: T9b transferred
  if H5 ≥ 0.90; T9a transferred if H2 ≥ 0.90 and H4 conditional ≥ 0.90. A branch counts as transferred
  only if it holds on all three `move_blocker` seeds.
- **Oracle vs learned**: learned minus oracle on H1, H2, H5 (oracle 0.402, 0.320, 0.264).

## Caveats

- The pilot's three nodes are TRAINING, not frozen, and no one of them is registered; a result here
  does not choose which to freeze.
- 500 seeds each, one checkpoint per node; the final test seeds (0015) are not used.

## Result (2026-11-29)

`runs/v2/a5_learned_handoff.json`, `scripts/eval_a5_handoff.py`; each pilot checkpoint reproduced its
recorded held-out score (48/50, 46/50, 48/50). 8 min on CPU.

| Row (after the learned `move_blocker`) | seed 42 | seed 43 | seed 44 | oracle (A5) |
|---|---|---|---|---|
| H0 `move_blocker` from the real start | 493/500 | 480/500 | 483/500 | — |
| H1 `get_key` (of H0 successes) | 0/493 | 2/480 | 1/483 | 201/500 (0.402) |
| H2 `unlock_door` | 0/493 | 2/480 | 1/483 | 160/500 (0.320) |
| H5 `unlock_pickup` | 0/493 | 2/480 | 1/483 | 132/500 (0.264) |
| H3, H4 | no episode reached them (0, 2, 1 episodes) | | | |

Every failure is `loop:{0,1} get_key`. H6 (own hook): key in hand 0.961 / 0.936 / 0.961, empty hand
0.989 / 0.940 / 0.970.

Readings (as fixed above):
- **Reuse: rebuild for both T9a and T9b, on all three seeds.** H2 and H5 are ≈ 0.00, far below 0.90.
- **Learned minus oracle:** H1 ≈ 0.00 vs 0.402 (about −0.40); H2 and H5 likewise (oracle 0.320, 0.264).
- **H6 prediction (key-in-hand ≥ 0.05 lower than empty-hand) not met:** empty minus key is 0.027,
  0.005 and 0.009 for seeds 42, 43, 44. `move_blocker` handles both starts alike.

Predictions: H0 right. H1 (0.5–0.9) and "H5 ≤ 0.6" wrong in size (H1 ≈ 0.00); the seed-spread
prediction (≥ 0.10) wrong (the three seeds agree). The H6 split prediction wrong.

Exploratory (not a planned row; seed 42, first 40 seeds, 39 successful handoffs):
- the learned `move_blocker` leaves the ball **on the cell directly in front of the agent** (39/39,
  distance 1);
- `get_key`'s first action is `pickup` in 42 of the first-three-action slots, and after 12 steps
  **38 of 39 agents hold the ball** (1 nothing), then repeat `pickup`: with a full hand `pickup` does
  nothing, so it loops. The key is never reached.

The oracle put the ball at a random cell away from the agent, which is why `get_key` managed 0.40 there.
So the fragility is not "an unseen object somewhere in the room" but "a ball in the cell in front of the
agent": `get_key` picks up whatever is in front of it. Whether it is the ball's object id or its position
in the view that triggers it is not established (one pilot seed, one frozen `get_key`).
