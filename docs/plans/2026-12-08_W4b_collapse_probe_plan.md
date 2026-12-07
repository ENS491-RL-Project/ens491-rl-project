# W4(b) follow-up: why do four of five seeds end at 0.0 on every task?

Written before the runs. Follows [W4(b) plan and result](2026-12-08_W4b_sequential_finetune_plan.md).

## Question
In the sequential flat PPO, seeds 42/44/45/46 reach STABLE on DoorKey, then score 0.0 on all four tasks after the
UnlockPickup stage (3M steps, no reward found). Seed 43 did not reach DoorKey STABLE (0.68) and did not collapse.
Is the 0.0 (a) a repeatable property of PPO continuing with a sparse, unrewarded task, or (b) a seed accident?
Does a small step size (c) keep the old skills while the new task is unrewarded?
The W4(b) data cannot separate "overwritten by the new task" from "drifted with no reward"; this probe tests only
the second.

## Design
- Start: `stage2_doorkey.pt` of seeds 42, 44, 45, 46 (DoorKey STABLE ones), read-only.
- Stage: UnlockPickup, same goal/timeout/env as W4(b), 1M steps (the 3M budget is not needed to see a collapse), fresh optimizer.
- Conditions: C0 learning rate 3e-4 (as in W4(b)), C1 learning rate 3e-5. New training seed = W4(b) seed + 100
  (a different rollout stream from the same weights).
- Score after: Unlock, DoorKey, UnlockPickup, Blocked, 100 episodes each, seeds 210000+ (as W4(b)).
- Nothing is saved to the registry; outputs `runs/v2/w4b_collapse_probe.json` and `runs/v2/baselines/w4b_probe/`.

## Predictions (fixed before running)
- P1, C0 reproduces: at least 3 of 4 seeds have DoorKey < 0.20 after 1M steps.
- P2, C1 keeps the old skills: at least 3 of 4 seeds keep DoorKey >= 0.80 (no more than 0.20 below its stage-2 score).
- P3, neither condition learns UnlockPickup: UnlockPickup < 0.10 everywhere.
- If P1 fails: the 0.0 in W4(b) depends on the rollout stream and needs more seeds before it is quoted.
- If P2 fails: the loss is not only step size; claim "forgetting" stays unseparated from collapse.

## Limits
Four seeds, one new rollout stream each, one alternative learning rate. Development seeds only. Not a statement about
other optimizers or replay.

## Result
Source: `runs/v2/baselines/w4b_probe/s{seed}_lr{lr}.json` (8 runs, 1M steps each, none STABLE). Scores after the
UnlockPickup stage, 100 episodes each; DoorKey before the stage was 1.00 / 0.96 / 0.99 / 0.96 for seeds 42 / 44 / 45 / 46.

| Start seed | lr 3e-4: Unlock / DoorKey / UP | lr 3e-5: Unlock / DoorKey / UP |
|---|---|---|
| 42 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 44 | 0.00 / 0.00 / 0.00 | 0.01 / 0.00 / 0.00 |
| 45 | 0.00 / 0.00 / 0.00 | 0.02 / 0.00 / 0.00 |
| 46 | 0.00 / 0.00 / 0.00 | 0.22 / 0.60 / 0.00 |

- P1 (C0 reproduces, >= 3/4 DoorKey < 0.20): held, 4/4. The collapse does not depend on the rollout stream.
- P2 (C1 keeps DoorKey >= 0.80 in >= 3/4): failed, 0/4. Ten times smaller step size slows the loss only in one seed (46, DoorKey 0.60).
- P3 (UnlockPickup < 0.10 everywhere): held.

Reading: with no reward on the new task, continued PPO from the DoorKey weights destroys the old skills within 1M
steps, and a 10x lower learning rate does not prevent it in 3 of 4 seeds. This is collapse under an unrewarded
task, repeatable; seed 43's survival in W4(b) came from the new task giving reward (0.81 UnlockPickup), not from a
property of the optimizer. Not separated: the cause inside the update (entropy bonus, value-head drift, advantage
noise). Limits as above: 4 seeds, one extra learning rate, development seeds.
