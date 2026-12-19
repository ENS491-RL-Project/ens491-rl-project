# 0019 — AE threshold fixed at mean + 2σ; automatic task triggering stays off

Status: Accepted 2026-12-19: fixed mean + 2σ threshold, automatic triggering stays off
Date: 2026-11-29   Approved by: Emir   Source: AE novelty benchmark, 2026-11-29 (implemented before this file was written)
Reviewed by Emir: yes — 2026-12-19, accepted on the advisor chat's recommendation (Emir delegated the call)

## Decision (as implemented, awaiting acceptance)
- Per known task, the threshold is calibrated once on known-only data and then **fixed**
  (mean + 2·sample std of the episode novelty score). It is not updated during use. This resolves the
  v2 §6.1 vs Module_Interfaces conflict in favour of v2.
- `NoveltyTrigger` may start lifecycle training only when the joint gate is accepted (AUC ≥ 0.90,
  known-task FPR ≤ 0.05, novel TPR ≥ 0.80 over every fold, scene variant and seed). It is **not**
  accepted, so automatic triggering is disabled; growth runs from a supplied `TaskSpec`.

## Why
- Withholding DoorKey: AUC 0.992–0.998. Withholding Unlock: shared AE 0.530, per-task AE 0.060–0.177,
  novel recall 0.06. Scenes with a ball raise known-task false alarms
  ([`ae_plan_gate.json`](../../../runs/v2/ae_plan_gate.json), [report](../../plans/2026-11-29_development_execution_report.md) §4).

## Known limit
- Reconstruction-based novelty cannot flag a task that is visually contained in known ones (Unlock fold AUC 0.06–0.18, inverted).
  The gate rerun below is not done ([0021](0021-mvp-scope.md)).
- An AUC of 0.06–0.18 is not chance but inverted: Unlock's scenes are a sub-scene of UnlockPickup and
  DoorKey, so a held-out Unlock looks *more* familiar than the known tasks. Reconstruction error cannot
  flag a task that is visually contained in known ones; only a reward/goal signal can, and CLAUDE.md
  keeps the two signals separate. The gate may be asking the AE for something it cannot do.
- The "false alarms" on ball scenes may be correct detections: BlockedUnlockPickup is a new task.

## Evidence
- Settles it: rerun the gate with the Unlock fold scored separately and the ball variant labelled as
  novel; accept the fixed-threshold rule if the remaining folds pass, and record the Unlock fold as a
  limit of reconstruction-based novelty.

## Affects
`src/task_detection/novelty.py`, `scripts/eval_ae_novelty.py`, lifecycle trigger; v2 §6.1;
[open-questions](../open-questions.md) row "AE threshold".
