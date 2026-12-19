# Trained GRU routing pilot

This is a retrospective record of the unattended follow-up, written after measurement.
It is exploratory and uses the existing classifier training recipe without tuning.

## Reproduce

Run inside the ens491 environment with OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.

```sh
python -m scripts.collect_gru_ppo_rollouts --episodes 100 --seed-base 93000 --output-dir data/gru/routing_20261129
python -m scripts.train_gru_task --data-dir data/gru/routing_20261129 --seq-len 10 --epochs 30 --patience 6 --output-dir models/gru_routing_20261129
python -m scripts.eval_task_routing runs/v2/gru/routing_pilot_20261129/gru_seq10_best.pt --episodes 50 --output runs/v2/gru_routing_20261129.json
```

The training seed is 42. The existing trainer splits by episode and selects epoch 3 by validation
loss. Collection uses 100 episodes for each of 11 policies. Online evaluation uses 50 new seeds
94000–94049 for each of nine tasks, paired between supplied task identity and GRU routing.
Each task uses its existing rollout environment and reset hook. Policies receive normalized
observations. The real task goal is used only to score the final state.

## Measured outcomes

| Task | Supplied identity | GRU routing | No confident prediction |
|---|---|---|---|
| get_key | 1.00 | 1.00 | 0.00 |
| open_door | 1.00 | 0.90 | 0.00 |
| go_to_goal | 0.94 | 0.48 | 0.00 |
| get_key_yellow | 0.98 | 0.86 | 0.06 |
| get_key_blue | 0.94 | 0.12 | 0.06 |
| open_door_tk | 1.00 | 0.98 | 0.00 |
| drop_held | 0.96 | 0.80 | 0.00 |
| unlock | 1.00 | 0.16 | 0.00 |
| doorkey | 1.00 | 0.56 | 0.08 |

The trained checkpoint, split manifest, episode results, recognition latency and confusion matrix
are retained under runs/v2/gru and runs/v2/gru_routing_20261129.json. Local collection and training
logs are under output/overnight. Offline window accuracy is 0.4653, macro accuracy 0.6639 after correcting the task count in the evaluator.
The original log reports 0.5432 because two empty policy slots entered the nine-task mean.
Checkpoint predictions and online success rates are unaffected by this reporting correction.
Corrected metrics are in runs/v2/gru/routing_pilot_20261129/corrected_offline_metrics.json.
These metrics use a newly collected smaller dataset and differ from the earlier 500-episode study.

The deployed router commits to the first confident prediction and rotates while uncertain.
This experiment measures that complete behavior, including actions taken before recognition.
Task transitions and continual classifier training remain unmeasured. The recognition latency
reported here measures the initial episode identification only.

## Next development

Compare calibrated confidence and evidence accumulation on validation episodes before another
online test. Preserve an untouched online evaluation set for that comparison. Automatic growth,
AE calibration, curriculum amortisation and the W2 redesign remain separate outstanding tasks.

## Verification (2026-11-29, afternoon; Mehmet P. with Claude Code)

- **Reproduced:** `scripts.eval_task_routing` on the saved checkpoint gives a confusion matrix and
  every supplied/routed rate identical to `runs/v2/gru_routing_20261129.json` (6 s on CPU). The
  checkpoint's sha256 matches the one recorded. The full test suite passed (318).
- **The JSON has two fields the script does not write** (`checkpoint_sha256`, `training_data`); they
  were added by hand and are correct, but a rerun of the script alone will not produce them.
- **`get_key_yellow` and `get_key_blue` have identical confusion rows.** They share one env and the
  same seeds, and the colour the task asks for is not in the first observations, so no classifier
  reading the start of an episode can tell them apart. Read the 0.12 for `get_key_blue` as that limit,
  not as a bad classifier.
- **Offline accuracy is far below the earlier 85 %** (window 0.465, macro 0.543 here). The record
  attributes it to the smaller dataset (100 episodes per policy against 500); that is a likely reason,
  not a tested one, and this recipe has not reproduced R-2's 85 % ([R-2](../kb/status.md)).
- **Untested hypothesis for the `unlock` result (42 of 50 episodes read as `get_key`):** the router
  turns right while undecided, so the first observations are those of a turning agent, never those of
  a policy at work, which is what the classifier was trained on. A routing run that waits without
  moving, or a classifier trained on the same turning stream, would separate this from a plain
  recognition failure.
- One training seed, one checkpoint. No decision is based on it.

## Follow-up diagnosis

On 50 fresh seeds 95000–95049, get_key_yellow and get_key_blue produce identical reset
observations on every seed. Their intended target colour differs, but the visual input lacks that
intent. Online routing also selects exactly the same task frequencies for both rows.
The task labels mix subgoal identity with full task identity. This needs a routing-label decision
before increasing training budget. Unlock is predicted as get_key in 42/50 online episodes.
The router commits at the first probability above 0.6, and collects pre-selection observations
by rotating, while training trajectories were produced by task-specific policies. These are
separate hypotheses for the next validation experiment.
