# W4(b) — one flat PPO fine-tuned through the curriculum (plan)

Written 2026-12-07 01:05 (machine clock), minutes after the five runs started and before any result existed. Roadmap W4(b),
feeds W8 (forgetting curve beside the hierarchy's matrix) and B3.

## Question
Does a single flat PPO that learns the curriculum in order forget the earlier tasks?

## Design
- Order: Unlock → DoorKey → UnlockPickup → BlockedUnlockPickup. Goals, timeouts, budgets and `eval_every` are
  `train_flat_baseline.TASKS` unchanged: 1.5M / 1.5M / 3M / 3M env steps, stop at STABLE (50 stopping episodes, §5.3 rule) or at the budget.
- Each stage: a new PPO (fresh optimizer) loaded with the previous stage's policy weights (`train_primitive(init_policy_state=...)`). A stage that ends on budget still hands its final weights on.
- After every stage: the policy is scored on all four tasks, deterministic, 100 episodes each, seeds 210000–210099 (not used elsewhere). `matrix[stage][task]`.
- Seeds 42–46. Script `scripts/train_flat_sequential.py`; per seed `runs/v2/w4b_sequential_s{seed}.json`, stages and weights in `runs/v2/baselines/w4b_s{seed}/`.
- Cap: 45M learning steps in total. Not extended after results.
- Trained under the `a6e62b6` termination semantics (decision 0020, Proposed), unlike the older flat runs (s42–44). Keep the two apart when comparing.

## Pre-registered predictions
1. Unlock STABLE on 5/5 seeds.
2. DoorKey STABLE on 5/5 and in fewer own steps than the from-scratch median (300–450k; older flags).
3. UnlockPickup and Blocked: 0/5 STABLE (flat PPO scored 0 on both at 3M in every earlier run).
4. Forgetting: a task counts as forgotten if it was STABLE at its own stage and later falls by ≥ 0.20 from that stage's score. Expected on Unlock or DoorKey after the UnlockPickup stage in ≥ 3/5 seeds.
- Limit: forgetting can only show on Unlock and DoorKey, because flat never learns tasks 3–4.

## Result (2026-12-07, all five seeds finished)

Source: `runs/v2/w4b_sequential_s{42..46}.json` (stage reports, 4x4 matrices, run ids), weights and stage files in
`runs/v2/baselines/w4b_s{seed}/`, local logs `runs/v2/w4b_sequential_s*.log` (git-ignored; every number above is also in the JSONs). Matrix cells are 100 deterministic episodes,
seeds 210000-210099. Wall times (~2,600 steps/s) are not comparable with the older flat runs.

Score of the policy after each stage (unlock / doorkey / unlockpickup / blocked); STABLE per stage in brackets:

| Seed | after Unlock | after DoorKey | after UnlockPickup | after Blocked |
|---|---|---|---|---|
| 42 | .88 / 0 / 0 / 0 (S, 400k) | .82 / 1.00 / 0 / 0 (S, 100k) | 0 / 0 / 0 / 0 (-) | 0 / 0 / 0 / 0 (-) |
| 43 | .96 / 0 / 0 / 0 (S, 450k) | .22 / .68 / 0 / 0 (- , 1.5M) | .91 / 0 / .81 / 0 (-) | .56 / 0 / .64 / .74 (-) |
| 44 | .96 / 0 / 0 / 0 (S, 400k) | .75 / .96 / 0 / 0 (S, 100k) | 0 / 0 / 0 / 0 (-) | 0 / 0 / 0 / 0 (-) |
| 45 | .98 / 0 / 0 / 0 (S, 500k) | .45 / .99 / 0 / 0 (S, 400k) | 0 / 0 / 0 / 0 (-) | 0 / 0 / 0 / 0 (-) |
| 46 | 1.00 / 0 / 0 / 0 (S, 500k) | .86 / .96 / 0 / 0 (S, 150k) | 0 / 0 / 0 / 0 (-) | 0 / 0 / 0 / 0 (-) |

Predictions against outcome:
1. Unlock STABLE on 5/5: **held** (400-500k steps).
2. DoorKey STABLE on 5/5 and in fewer own steps than the from-scratch median: **not held**. STABLE on 4/5 (100k, 100k, 150k, 400k; from scratch 300-450k, older flags); seed 43 did not stabilise in 1.5M (0.68).
3. UnlockPickup and Blocked 0/5 STABLE: **held literally** (0/5 STABLE), **not in spirit**: seed 43 reached 0.81 on UnlockPickup and 0.74 on Blocked (stopping evaluations up to 0.90 and 0.84, never two consecutive at the §5.3 bar). Every earlier flat run scored 0 on both. One seed of five; its DoorKey stage had not stabilised, so its hand-over policy differed.
4. Forgetting >= 0.20 after the UnlockPickup stage on 3/5 seeds: **held (4/5)**: seeds 42, 44, 45, 46 fall to 0.0 on Unlock and DoorKey. Seed 43 does not (Unlock .91).
Also: the drop already occurs at the DoorKey stage on 3/5 seeds (Unlock -0.21 s44, -0.53 s45, -0.74 s43; -0.06 s42, -0.14 s46).

Reading, with limits:
- A single flat network does not retain the curriculum: on 4/5 seeds it ends with all four tasks at 0.0, on the fifth with Unlock .56, DoorKey 0.
- On the four collapsing seeds the UnlockPickup and Blocked stages never saw a success (every stopping evaluation 0.0), so the policy drifted for 3M steps without reward. The matrix shows collapse, not a measured mechanism; "overwritten by the new task" and "drifted with no signal" are not separated here.
- Unlock and DoorKey forgetting is measured on all 5 seeds; "forgot" for tasks 3-4 is not defined (they are not learned).
- Own learning steps, own stages only: 6.50M (s42), 7.95M (s43), 6.50M (s44), 6.90M (s45), 6.65M (s46).
- Trained under `a6e62b6` flags (0020, Proposed); the old flat runs (s42-44) predate them.

Follow-up: [collapse probe](2026-12-08_W4b_collapse_probe_plan.md) reproduced the collapse in 4/4 seeds and found it is not prevented by a 10x lower learning rate (3 of 4 seeds).
