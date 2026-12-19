# 0022 — The recognition layer is retrained with replay; the skill layer is not

Status: Accepted 2026-12-19
Date: 2026-12-19   Approved by: Emir   Source: advisor chat 2026-12-19 (demo viewer, scene 3 caveat)
Reviewed by Emir: yes — 2026-12-19, accepted on the advisor chat's recommendation (Emir delegated the call)

## Decision
- The recognition layer (GRU task identifier) is retrained after each new task with **replay of the
  earlier tasks' data**. Full replay (all accumulated observation episodes) is the arm that meets the
  criteria; bounded replay does not.
- The skill layer uses **no replay**: skills are frozen nodes, so they cannot forget by construction.

## Why
The proposal excluded replay-based continual learning. The GRU as built uses it; this records the
deviation so the report states it as an assumption instead of leaving it implicit.

## Rejected alternatives
- Bounded replay (100 / 25 old episodes per task): Unlock identity 0.64–0.90 / 0.30–0.54, misses the
  criteria ([0018](0018-gru-root-selection.md) Evidence).

## Evidence
- [GRU robustness and incremental task addition](../../plans/2026-11-29_GRU_robustness.md):
  accumulated-data replay keeps DoorKey identity at 1.00 and Unlock at 0.94–0.95 (initial 0.96).
- [Development execution report](../../plans/2026-11-29_development_execution_report.md) §3: full
  replay plus calibration 0.96–1.00 episode identity; bounded replay misses criteria.
- [W8 development report](../../plans/2026-12-08_W8_summary.md): with the full-replay checkpoints in
  the loop, 9/9 old-task rows pass, worst supplied-root minus routed gap 0 pp.

## Affects
Report's assumptions list (A7); [0018](0018-gru-root-selection.md); demo viewer scene 3
([plan](../../plans/2026-12-19_demo_viewer.md)).
