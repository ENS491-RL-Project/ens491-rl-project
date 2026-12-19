# 0018 — How the GRU selects a root: upper-task labels, a common observer, commit at episode start

Status: Accepted 2026-12-19, as implemented: commit at episode start; in-stream task switching stays gated off for the MVP ([0021](0021-mvp-scope.md))
Date: 2026-11-29   Approved by: Emir   Source: GRU routing pilot and follow-ups, 2026-11-29 (implemented before this file was written; recorded here as CLAUDE.md requires for an open question)
Reviewed by Emir: yes — 2026-12-19, accepted on the advisor chat's recommendation (Emir delegated the call)

## Decision (as implemented, awaiting acceptance)
- The classifier's labels are the **registered roots** (Unlock, DoorKey, UnlockPickup), not their
  sub-skills. A sub-skill is a phase inside a parent's episode; the `Executor`'s stack already says
  which one runs.
- While the task is unknown, a **common frozen observer** (the frozen `unlock_door` policy) acts, so the
  classifier sees the stream of a working policy, not of a turning agent.
- The router **commits at the first confident prediction at episode start** and runs that root.
  Recognising a task switch *within* a stream is implemented (3 confident new-task predictions close
  the stack, 5 uncertain ones start the observer) but **gated off**: the GUI runs episode execution.
- Calibration: temperature and threshold are fitted on validation seed groups disjoint from the test.

## Why
- With sub-skill labels, 42 of 50 Unlock episodes were read as `get_key` and the routed Unlock success
  was 0.16 (supplied root 1.00): an Unlock episode starts as a `get_key` episode
  ([pilot](../../plans/2026-11-29_GRU_routing_pilot.md)). `get_key_yellow` and `get_key_blue` cannot be
  told apart from the first observations at all (identical confusion rows).
- With upper-task labels and the observer, online identity is 0.96–1.00 on all three roots
  ([`gru_top_tasks_summary.json`](../../../runs/v2/gru_top_tasks_summary.json)).

## Rejected alternatives
- Sub-skill labels with the task goal fed into the GRU input: the classifier would be given the answer;
  if the goal is known the root comes from the registry directly.

## Evidence
- Episode-start routing: three training seeds, full replay, calibrated identity Unlock 0.97–0.99,
  DoorKey 1.00, UnlockPickup 0.96–0.99 ([execution report](../../plans/2026-11-29_development_execution_report.md) §3).
- Not meeting its own criteria, hence gated: bounded replay (100 / 25 old episodes per task: Unlock
  0.64–0.90 / 0.30–0.54) and within-stream switching (stable-segment identity 0.474 / 0.523 / 0.565,
  `runs/v2/gru/plan2_replay_full_s*/stream_v2.json`).
- Untested: whether the observer or the label change made the difference (both changed at once).
- Settles it: W8 run with episode-start routing in the loop (correct root supplied vs routed, after
  each new task). Accept if routed success is within 0.05 of supplied on every old task.

## Result so far

On the archived W8 development episodes, the paired supplied-root versus GRU gap was
zero percentage points in all nine old-task rows across training seeds 42–44. Fresh
calibrated stage-3 checks likewise matched the supplied-root rates on both old tasks.
The common observer solves 98% of Unlock episodes before root selection, so task success
there can mask classification errors. See the [W8 development report](../../plans/2026-12-08_W8_summary.md).

## Affects
`src/task_detection/routing.py`, `src/task_detection/streaming.py`, `scripts/eval_task_routing.py`,
`scripts/eval_gru_stream.py`, `src/gui/app.py`; v2 §6.2; [open-questions](../open-questions.md) row
"When does the GRU's task id select the root node?".
