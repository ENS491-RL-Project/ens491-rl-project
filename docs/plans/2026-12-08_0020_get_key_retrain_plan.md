# 0020 — `get_key` retraining on the current termination semantics

Retrain fresh instances of the historical `{0,1} get_key` spec on training seeds 42–44. Use the archived 800,000-step cap, 20,000-step evaluation interval, eight environments, original PPO configuration and normalized observations. Keep the historical stopping and held-out protocols. No new policy is registered. The one historical run (seed 42) reached STABLE at 180,000 steps and scored 50/50 on the held-out evaluation.

Prediction and development gate, fixed before launch: all three seeds reach STABLE, all score at least 48/50 on the historical held-out protocol, and the median steps to STABLE across the three seeds is at most 225,000. Missing seeds make this gate incomplete. The fixed rollout cap can round the nominal budget down. This is a comparison against one historical run, so it cannot isolate effects of termination flags from other changes or establish the equivalence of historical and current costs. The separate 48-episode stopping-pool question is outside this two-environment experiment.

Run `python -m scripts.eval_0020_get_key_retrain --seed <42–44> --output <fresh path>` from the repository root in `ens491`. Use `--smoke` for a wiring check. Then record the per-seed STABLE state, environment steps and held-out score below.

## Result

| Training seed | STABLE | Steps | Held-out | Unlock | DoorKey |
|---|---|---:|---:|---:|---:|
| Historical 42 | yes | 180,000 | 50/50 | 25/25 | 25/25 |
| 42 | yes | 140,000 | 44/50 | 19/25 | 25/25 |
| 43 | yes | 160,000 | 50/50 | 25/25 | 25/25 |
| 44 | yes | 160,000 | 50/50 | 25/25 | 25/25 |

The median 160,000 steps meets the 225,000 criterion, and all three reached STABLE.
The joint criterion fails because seed 42 falls below the 48/50 held-out threshold.
An environment-by-environment replay of archived weights reproduced each pooled total
and localized all six failures to Unlock. The current pilot does not resolve decision 0020.

[Seed 42](../../runs/v2/0020_get_key_retrain_s42.json) ·
[Seed 43](../../runs/v2/0020_get_key_retrain_s43.json) ·
[Seed 44](../../runs/v2/0020_get_key_retrain_s44.json) ·
[Held-out breakdown](../../runs/v2/0020_get_key_heldout_breakdown.json)
