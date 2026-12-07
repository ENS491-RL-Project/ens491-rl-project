# 0020 — Skill success, budget and base termination set `terminated`; success read from info

Status: Proposed
Date: 2026-11-29   Approved by: —   Source: review fixes, commit a6e62b6 (implemented before this file was written)
Reviewed by Emir: no

## Decision (as implemented, awaiting acceptance)
- `SubgoalEnv` and `OptionEnv`: goal reached, an exhausted skill budget (timeout, `max_decisions`, no
  available child) and the base env's own termination set `terminated`. Only an external time limit on
  a continuing skill sets `truncated`. Success is `info["subgoal_reached"]`, never inferred from
  `terminated`. v2 §5.1 and §6 text changed with it.
- Separately noted: `pooled_eval_fn` gives each env `n_eval // len(env_ids)` episodes, so a 4-env node
  is stopped on 48 episodes, not v2 §5.3's 50. Existing behaviour, not changed here.

## Why
- Before, a timed-out skill was `truncated`, so PPO bootstrapped from the value of a state where the
  skill's episode had in fact ended for good; its budget is part of the task.

## Evidence
- `scripts/eval_regression.py`: the 11 frozen nodes reproduce their recorded held-out scores exactly
  after the change (evaluation does not read these flags).
- Every node trained since `a6e62b6` was trained under it: the `move_blocker`, `move_blocker_b`,
  `get_key_b` pilots and the `get_key_robust` candidates. None is frozen.
- Settles it: retrain one existing frozen primitive (`{0,1} get_key`, seeds 42–44) under the new flags
  and compare steps to STABLE and held-out with its record; accept if no worse.
- 48-episode pools: either accept as a recorded deviation or allocate the remainder; decide before any
  4-env node is frozen.

## Result so far

Historical `get_key` reference: 180,000 steps, 50/50 held-out. Under the current flags
all three fresh candidates reached STABLE in 140,000/160,000/160,000 steps.
Held-out results were 44/50, 50/50, and 50/50. The six failures were all in Unlock
for training seed 42. The overnight pilot missed its advance criterion of at least
48/50 on every seed despite passing the median-step criterion. This uses one historical
reference and leaves the separate 48-episode pool question open.
[Plan and results](../../plans/2026-12-08_0020_get_key_retrain_plan.md)

## Affects
`src/envs/subgoal_env.py`, `src/envs/option_env.py`, v2 §5.1 / §6 (🔒 area), `src/training/node_trainer.py`.
