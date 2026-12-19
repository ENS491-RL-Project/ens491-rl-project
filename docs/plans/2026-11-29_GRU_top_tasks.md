# GRU upper-task routing experiment

The user selected upper-task recognition on 2026-11-29. The GRU predicts Unlock, DoorKey or
UnlockPickup. Frozen composite policies select all children through the Executor.

## Fixed protocol before training

- Collect 500 episodes per task on seeds 96000–96499. Rotate right for 32 env steps in each
  episode. Use the same normalized 147-dimensional observation pipeline as online routing.
- Split by environment seed, shared across tasks, into 70/15/15 percent train/validation/test.
  Use the existing hidden-size-64 GRU with N=20, 30 epochs and patience 6. Choose checkpoint by
  validation loss. Train seeds 42–44, reusing seed 42's split manifest for the other two.
- Use the existing confidence threshold 0.6. Wait for at least 20 observations and three consecutive
  confident predictions of the same task before selecting a root. Until selection, rotate right.
  Persist this routing configuration in each checkpoint. Legacy checkpoints keep their defaults.
- Evaluate each checkpoint on 100 new episodes per task, seeds 97000–97099, paired against
  supplied task identity. Report task classification accuracy, confusion matrix, unknown fraction,
  recognition latency and actual task success. This is a development test, separate from 0015.
- A useful improvement requires at least 0.90 identification accuracy per task and routed task
  success within 0.05 of the supplied-root rate. Report failures as measured if either criterion fails.

This fixed observation policy tests whether the visible layout suffices. Rotation can expose
additional directions but does not traverse a room or open doors. If it cannot distinguish two
tasks, the next experiment must explicitly test an observation policy with navigation.

## Reproduction

Run in the ens491 environment with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.

```sh
python -m scripts.collect_gru_top_tasks --output-dir data/gru/top_tasks_20261129
python -m scripts.train_gru_task --task-set top-level --data-dir data/gru/top_tasks_20261129 --seq-len 20 --output-dir runs/v2/gru/top_tasks_s42
python -m scripts.train_gru_task --task-set top-level --data-dir data/gru/top_tasks_20261129 --seq-len 20 --seed 43 --original-splits runs/v2/gru/top_tasks_s42/gru_seq20_splits.json --output-dir runs/v2/gru/top_tasks_s43
python -m scripts.train_gru_task --task-set top-level --data-dir data/gru/top_tasks_20261129 --seq-len 20 --seed 44 --original-splits runs/v2/gru/top_tasks_s42/gru_seq20_splits.json --output-dir runs/v2/gru/top_tasks_s44
python -m scripts.eval_task_routing runs/v2/gru/top_tasks_s42/gru_seq20_best.pt --episodes 100 --seed-base 97000 --output runs/v2/gru_top_tasks_s42.json
```

Repeat the last evaluation for seeds 43 and 44. Raw observation datasets remain local under data/.
Keep the checkpoint, split manifest, offline metrics and online episode records under runs/v2/.

## Second experiment, fixed before collection

Rotation revealed 13 groups with identical four-direction observation sequences but conflicting
Unlock/UnlockPickup labels. The three rotation-trained models all have offline macro accuracy
near 0.67. Test a common frozen `unlock_door` observer to collect evidence beyond the closed door.
Every task uses the same observer; the real label is never supplied to its policy.

- Use new collection seeds 98000–98499, 500 episodes per task. Run the observer until its goal
  or timeout, then collect at most four right-rotation steps. Cap collection at 288 env steps.
- Train only classification windows starting when the observer finishes, keeping the preceding
  N=20 observations as history. If the env ends during observation, use its final observation.
- Use the same network, optimizer, validation-loss stopping and three training seeds. Reuse
  the seed-42 grouped split. Confidence remains 0.6. Select the root after the observer finishes
  with one confident prediction. Keep this experiment in separate `top_tasks_observer_s*` directories.
- Evaluate on new online seeds 99000–99099. Keep the same per-task identification/success criteria.
  Record whether the real task was already solved before root selection. The observer can solve
  Unlock by itself, so episode success alone cannot establish successful recognition.
- Score a supplied-root control with the same observer and delay on each recognized episode.
  The evaluation also retains the original supplied-root control with immediate execution.

```sh
python -m scripts.collect_gru_top_tasks --output-dir data/gru/top_tasks_observer_20261129 --episodes 500 --seed-base 98000 --steps 288 --observation-policy common_unlock
python -m scripts.train_gru_task --task-set top-level --data-dir data/gru/top_tasks_observer_20261129 --seq-len 20 --output-dir runs/v2/gru/top_tasks_observer_s42
```

Train seeds 43 and 44 with seed 42's split manifest, then evaluate all three checkpoints with
`scripts.eval_task_routing`, `--episodes 100 --seed-base 99000`, into
`runs/v2/gru_top_tasks_observer_s{42,43,44}.json`.

## Results

All three rotation-only models failed the preset criterion. Offline macro accuracy was
0.6743 / 0.6634 / 0.6651. Online DoorKey recognition and success were 1.00 throughout.
Unlock recognition was 0.41 / 0.01 / 0.00 and UnlockPickup 0.03 / 0.04 / 0.21, with many
abstentions. Increasing the observation window and requiring repeated predictions did not
provide enough evidence to distinguish the two visually similar starts.

The common-unlock observer passed the preset criterion on all three training seeds.

| Task | Identity accuracy, seeds 42 / 43 / 44 | Actual success, seeds 42 / 43 / 44 | Immediate supplied-root success |
|---|---|---|---|
| Unlock | 0.96 / 0.98 / 0.98 | 0.98 / 0.98 / 0.98 | 0.98 |
| DoorKey | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 |
| UnlockPickup | 0.97 / 0.97 / 0.96 | 0.96 / 0.96 / 0.95 | 0.96 |

Offline macro accuracy was 0.9947 / 0.9991 / 0.9982. Online recognition took about 14.1 steps
on recognized Unlock episodes, 8.7 on DoorKey, and 14.7 on UnlockPickup. Unknown fractions
were 0.02 / 0.00 / 0.03 respectively on every training seed.

The observer already solves Unlock in 98/100 episodes before root selection. The identity
accuracy above is therefore reported independently of that success. DoorKey and UnlockPickup
were never solved by the observer before root selection in this evaluation. Their selected
composite roots complete the remaining work.

The 100 online environment seeds per task are shared across the three training runs. There
are 300 distinct task/seed combinations, evaluated under three independently trained models.
These are known-task development measurements. Continual classifier retraining, task switches,
novel-task detection and BlockedUnlockPickup are outside this measurement.

The two observation arms use different collection and online seeds. Their results support
the observation-policy diagnosis but do not isolate every effect with a paired ablation.

The aggregate record is `runs/v2/gru_top_tasks_summary.json`, with evaluator-source hashes,
per-model results and acceptance checks. Each checkpoint directory retains the collection
manifest, split manifest and offline metrics. The live GUI defaults to the preselected seed-42
observer checkpoint. Historical nine-label checkpoints retain their existing load behavior.

Verification completed with 327 passing tests. A Streamlit AppTest also enabled Live Mode,
loaded the default observer checkpoint and ran an episode successfully. Python compilation
and whitespace checks passed. No canonical skill checkpoint was retrained by this GRU experiment.

## Colour and object coverage audit

Inspected the actual normalized observation arrays used by seed 42's grouped training split.
Each task has 350 training episodes, 75 validation and 75 offline test episodes. Counts below
mean an object of that colour appears in at least one input window used for training, including
its N=20 observation history. These are visual-input counts, not task-label counts.

| Task | Yellow key, training episodes | Blue key, training episodes | Ball, training episodes |
|---|---|---|---|
| Unlock | 59 | 59 | 0 |
| DoorKey | 350 | 0 | 0 |
| UnlockPickup | 66 | 65 | 0 |

Unlock and UnlockPickup include all six key colours. UnlockPickup also includes all six box
colours; yellow boxes occur in 56 and blue boxes in 58 training episodes. The current labels
are the three upper tasks. The earlier nine-label study included get_key_yellow and get_key_blue.

Re-grouped the saved online evaluations by the key colour in the original seeded reset state.
All three trained observer models have the same yellow/blue results in these subgroups.

| Task | Yellow key, correct identity | Blue key, correct identity |
|---|---|---|
| Unlock | 19/19 | 18/19 |
| DoorKey | 100/100 | No episodes |
| UnlockPickup | 14/14 | 20/20 |

These small subgroups measure colours occurring in the original task distribution. DoorKey
with a blue key and matching blue door has no coverage in this experiment. Balls and
BlockedUnlockPickup also have no GRU coverage. The separate A5 ball probes measure frozen
skill execution and handoffs, and do not establish classifier robustness to balls.

Priorities for the next development tests are matched key/door recolouring on fixed layouts,
ball distractors in the existing three tasks with observer and classifier errors reported
separately, and incremental task addition with old-task identification and switching latency.
