# A5 transfer probe — do the frozen Unlock skills work on BlockedUnlockPickup once the ball is moved?

> Written 2026-11-29 by Mehmet P. with Claude Code. Evaluation only: nothing is trained, frozen or
> registered, and no file under `src/` changes. Rows, seeds, predictions and readings are fixed here
> before the run. It prepares W2 (T9a vs T9b); it is not W2.

## Why

W2 builds T9a `(move_blocker, unlock_door, pickup_box)` and T9b `(move_blocker, unlock_pickup)` on
BlockedUnlockPickup. Both reuse frozen nodes in a state none of them has seen: a ball on the floor of
the left room (H-7 plan, V7). The H-7 pre-flight planned these rows as "A5" and gated on them
(transferred vs rebuilt, `eval_h7_preflight.py --stage blocked`), but they need `{0,5} move_blocker`,
which is not trained, so they never ran. Here an oracle stands in for `move_blocker`: the
`relocate_blocker()` reset hook moves the ball to a reachable cell away from the door, as a working
`move_blocker` would. If the frozen nodes break here, W2 stalls on reuse, whatever `move_blocker`
learns.

## Rows

Env `MiniGrid-BlockedUnlockPickup-v0`, env seeds 81000–81499 (500, not used before), argmax (the
registered mode), through the `Executor`. Every row runs twice on the same layouts:

- **moved**: hook `relocate_blocker`, the ball lies elsewhere in the left room.
- **removed**: hook `relocate_blocker + clear_blocker`, same layout and RNG draws, ball deleted.
  BlockedUnlockPickup without its ball is the UnlockPickup layout, so this is the home control.

| Row | Node | Started after (prefix) |
|---|---|---|
| R1 | `{0,1} get_key` | episode start |
| R2 | `{0,2} open_door` | `get_key` |
| R3 | `{1,1} unlock_door` | episode start |
| R4 | `{0,9} drop_held` | `unlock_door` |
| R5 | `{0,4} pickup_box` (spec 3, seed 45) | `unlock_door`, `drop_held` |
| R6 | `{2,2} unlock_pickup` (seed 43) | episode start |

A row with a prefix is scored only on episodes where every prefix node reached its own goal; the
prefix success count is reported with it.

## Recorded

Per row and variant: success with Wilson bounds, env steps on success, prefix successes, and for each
failure one label (as the system observation): `env_ended` · `loop:<node>` · `timeout:<node>`.

Self-check: `unlock_door` on Unlock and `unlock_pickup` on UnlockPickup reproduce
`runs/v2/regression.json` on the 50 held-out seeds.

## Predictions (written before the run)

- R1, R2: ≥ 0.95 in both variants.
- R3 moved: 0.85–0.95.
- R5: moved < 0.90, removed ≥ 0.95. Reason: W1a-D showed a dropped key on the floor is what makes
  `pickup_box` time out at the handoff; the ball is a second floor object.
- R6 moved < 0.90, mostly through R5's failures.
- Failures are mostly `loop:<primitive>`, as in every earlier diagnostic.

## Readings (fixed before the run)

- **Ball effect** on a row: removed − moved ≥ 0.05.
- **Reuse branch** (the pre-flight's A5 rule, threshold 0.90 on the moved variant):
  - T9b `transferred` if R6 ≥ 0.90; otherwise `unlock_pickup` needs a rebuild for W2.
  - T9a `transferred` if R3 ≥ 0.90 and R5 ≥ 0.90; otherwise the failing child needs a rebuild
    (or, for `pickup_box`, a handoff row on the ball state under 0014).
- **Control**: if a removed row is < 0.95, the layout or the seed range differs from home, not the
  ball; that row's ball effect is not read.

## Caveats

- The oracle leaves the agent at its start pose and the ball on a cell drawn uniformly; a learned
  `move_blocker` leaves the agent next to wherever it dropped the ball. The real handoff will differ;
  this measures the ball, not the handoff pose.
- 500 seeds, one checkpoint per node. No final test seeds (0015) are used.

## Result (2026-11-29)

`runs/v2/a5_transfer_probe.json`, `scripts/eval_a5_transfer.py`; self-check passed; 2.5 min on CPU.

| Row | Node | moved | removed | Ball effect |
|---|---|---|---|---|
| R1 | `get_key` | 201/500 (0.402) | 491/500 (0.982) | **0.58** |
| R2 | `open_door` after `get_key` | 160/201 (0.796) | 491/491 (1.000) | **0.20** |
| R3 | `unlock_door` | 160/500 (0.320) | 491/500 (0.982) | **0.66** |
| R4 | `drop_held` after `unlock_door` | 153/160 (0.956) | 491/491 (1.000) | 0.04 |
| R5 | `pickup_box` after `unlock_door`, `drop_held` | 132/153 (0.863) | 483/491 (0.984) | **0.12** |
| R6 | `unlock_pickup` | 132/500 (0.264) | 483/500 (0.966) | **0.70** |

Every failure in every row is a `loop:<primitive>`. In R6 moved: `get_key` 299, `open_door` 41,
`pickup_box` 21, `drop_held` 7.

Readings:
- **Control holds**: every removed row is ≥ 0.95, so the differences are the ball's.
- **Ball effect on R1, R2, R3, R5, R6**; not on R4.
- **Reuse branch: rebuild for both.** T9b: R6 0.264 < 0.90. T9a: R3 0.320 and R5 0.863 < 0.90.

Predictions: R5 and R6 right in direction; R1, R2, R3 wrong. The ball breaks `get_key` first
(0.40), not `pickup_box`. The weakest point is the first primitive, not the last.

Exploratory (not planned above, not a reading): `get_key` moved split by whether the ball is in the
agent's first 7×7 view: 101/291 with it, 100/209 without. A ball out of view at the start still
breaks it, so "the ball is in the first observation" does not explain the failures. Whether the
cause is the observation or the ball's position on the path is not established.

### Label re-check (2026-11-29)

The first run labelled `loop` on any repeated full state. `eval_a5_transfer.py` now uses the same
classifier as `observe_system.py` (`_InvocationCycle`: a cycle inside one primitive invocation, two
full traversals, never across a handoff). Full rerun on the same 500 seeds: **every success count and
every failure label is identical** to the table above, so the reading "all failures are loops" holds
under the stricter definition.
