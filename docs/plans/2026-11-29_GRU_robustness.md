# GRU robustness and incremental learning

User requested sequential colour generalisation, ball robustness and continual-learning checks.
This protocol is written before the robustness evaluations.

## 1. Colours

Evaluate the three existing top-task observer checkpoints (training seeds 42–44), without
retraining, on 100 fresh environment seeds 100000–100099 per task. For every seed, compare
the original scene against all six key/door colours. Recolour the key and door together.
Agent pose, object positions and box colour stay paired. Report identity accuracy, unknown
fraction, recognition delay, observer success, identity conditional on observer success,
actual task success and supplied-root success. Preserve individual episode records.

## 2. Balls

After colour evaluation completes, use seeds 101000–101099 with original colours. Compare
the original scene with one purple ball in a free starting-room cell nearest to the agent,
and another condition using the farthest free cell. Ties are broken lexicographically.
Keep the same task label and matched layout. A ball may obstruct movement. Attribute reduced
performance using the observer and supplied-root controls, as well as conditional identity.
This evaluates distractors in known tasks. BlockedUnlockPickup is a separate curriculum task.

## 3. Incremental learning

After the robustness results, train in order Unlock → DoorKey → UnlockPickup on accumulated
labelled observation episodes, warm-starting the previous GRU and expanding its output head.
Use the existing common-observer dataset and grouped split; keep all held-out episodes out of
training. Use training seeds 42–44 and the existing training hyperparameters. Evaluate every
previous task after each addition on paired seeds 102000–102099. Compare against the previous
stage and the existing jointly trained three-task classifier. Record label accuracy separately
from observer-assisted task success. Check recognition latency for interleaved episode tasks.
This measures accumulated-data replay. Within-episode task mutation needs its own environment
protocol and is outside this run.

For each robustness condition, flag an absolute drop above 0.05 from its paired original-scene
identity or task-success rate. Any data expansion is a later experiment after these measurements.
All seeds here are development seeds, separate from decision 0015.

## Results

All three steps completed for training seeds 42–44. Each condition uses 100 paired environment
seeds per task. Models share those evaluation seeds. Raw results are in `gru_colours_s*.json`,
`gru_balls_s*.json` and `gru/incremental_s*/` under runs/v2. The aggregate record
`runs/v2/gru_robustness_summary.json` includes paired gains/losses, preset drop flags and source
hashes. Original GRU checkpoint file hashes were verified after evaluation.

### Colour generalisation

| DoorKey key and door | Identity accuracy | Routed task success | Supplied-root task success |
|---|---|---|---|
| Original yellow | 1.00 | 1.00 | 1.00 |
| Blue | 1.00 | 1.00 | 1.00 |
| Yellow | 1.00 | 1.00 | 1.00 |
| Green | 0.98 | 0.98 | 0.98 |
| Purple | 1.00 | 1.00 | 1.00 |
| Grey | 1.00 | 0.63 | 0.63 |
| Red | 0.50 | 0.50 | 0.50 |

All three models agree on this DoorKey table. On red DoorKey the common observer opens the
door in 50/100 episodes; identity is correct in all 50 of those episodes. On grey DoorKey the
observer and classifier both succeed in 100/100 but the selected skill graph finishes 63/100.
A diagnostic replay of failed seed 100000 ends in repeated `get_key` invocations for red and
`go_to_goal` timeouts for grey. This replay localises those examples and does not classify every
failed episode's cause.

Unlock identity varies across optimisation seeds. Original-scene identity is 0.91/0.98/0.98;
blue is 0.93/1.00/1.00, yellow 0.92/0.99/1.00, and red 0.89/0.94/0.94. Unlock task success
matches the supplied-root control in every colour, since the observer can itself solve Unlock.
UnlockPickup identity is 0.89–1.00 across colours/models and task success 0.86–1.00. Its maximum
additional task-success loss relative to the supplied-root control is 0.01 in these conditions.

### Ball distractors

The table gives ranges across the three classifier training seeds. Actor controls are shared.

| Scene | Task | Observer success | Identity accuracy | Routed success | Supplied-root success |
|---|---|---|---|---|---|
| Original | Unlock | 0.98 | 0.95–0.98 | 0.98 | 0.98 |
| Original | DoorKey | 1.00 | 1.00 | 1.00 | 1.00 |
| Original | UnlockPickup | 0.97 | 0.96–0.97 | 0.95–0.96 | 0.96 |
| Near ball | Unlock | 0.21 | 0.19–0.20 | 0.21 | 0.21 |
| Near ball | DoorKey | 0.34 | 0.34 | 0.34 | 0.34 |
| Near ball | UnlockPickup | 0.19 | 0.19 | 0.18 | 0.18 |
| Far ball | Unlock | 0.40 | 0.39–0.40 | 0.40 | 0.40 |
| Far ball | DoorKey | 0.59 | 0.59 | 0.57 | 0.57 |
| Far ball | UnlockPickup | 0.45 | 0.43–0.45 | 0.29 | 0.29 |

Conditional on a successful observer, identity accuracy is 0.905–1.00 across all ball
conditions/models. For DoorKey it is 1.00 throughout. Ball placements substantially reduce
the observer's success and the supplied-root control's success. Improving the classifier alone
does not address those actor failures. The conditional classifier scores cover the subset in
which the observer succeeds and cannot establish performance on all ball scenes.

### Incremental learning with accumulated-data replay

| Training stage | Unlock identity | DoorKey identity | UnlockPickup identity |
|---|---|---|---|
| Unlock | 0.96 | — | — |
| Add DoorKey | 0.96 | 1.00 | — |
| Add UnlockPickup | 0.94–0.95 | 1.00 | 0.97 |

Final Unlock task success is 0.96, DoorKey 1.00 and UnlockPickup 0.95 on all three runs.
Unlock loses 1–2 correctly identified episodes out of 100 compared with its introduction stage;
DoorKey loses zero. These small differences are descriptive and have no significance claim.
The jointly trained controls on the same seeds identify Unlock at 0.95–0.96, DoorKey at 1.00
and UnlockPickup at 0.96–0.97.

Weights are warm-started and the output head is expanded at each stage; Adam is restarted.
All earlier labelled training observations remain available. This measures retention with
accumulated-data replay. New-task-only fine-tuning, bounded replay and EWC are separate
comparisons. The saved split manifest keeps every held-out seed outside training at each stage.

Interleaving the three tasks at episode boundaries reproduces the final-stage identity scores.
Recognised-episode latency is about 15.1 steps for Unlock, 8.75 for DoorKey and 16.1 for
UnlockPickup. The router clears its observation window at each new episode. Within-episode
task changes remain an open integration experiment.

## Development implications

The next actor experiments should target red-key acquisition, grey-key DoorKey completion
and ball-tolerant observation collection. Each needs new candidate skills with matched scene
controls and checks on earlier tasks. The colour/ball robustness checkpoints here are evaluation
records; no canonical frozen skill was retrained by these measurements.

GRU development should retain the observer-success metric, measure conditional and overall
identity separately, and compare smaller replay buffers against the full-data replay baseline.
The failed observer cases are necessary coverage for any later observation-policy redesign.

## Reproduce

Run in ens491 with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.

```sh
python -m scripts.eval_gru_variations runs/v2/gru/top_tasks_observer_s42/gru_seq20_best.pt --suite colours --seed-base 100000 --episodes 100 --output runs/v2/gru_colours_s42.json
python -m scripts.eval_gru_variations runs/v2/gru/top_tasks_observer_s42/gru_seq20_best.pt --suite balls --seed-base 101000 --episodes 100 --output runs/v2/gru_balls_s42.json
python -m scripts.run_gru_incremental --seed 42 --episodes 100 --seed-base 102000 --output runs/v2/gru/incremental_s42
```

Repeat for training seeds 43 and 44, updating checkpoint and output paths. The incremental
runner creates a new output directory and refuses an existing one, preserving recorded runs.
Its dataset prerequisite is the collection described in the upper-task GRU protocol.

Validation completed with 338 passing tests, including matched-layout perturbations and the
actual one-task-to-two-task training entry point. All nine incremental stage checkpoints,
three joint controls and three interleaved-task evaluations completed successfully.
