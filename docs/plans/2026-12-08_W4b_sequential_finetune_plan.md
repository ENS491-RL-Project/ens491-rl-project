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

## Result
(pending)
