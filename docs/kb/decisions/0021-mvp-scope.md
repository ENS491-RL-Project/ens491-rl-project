# 0021 — MVP scope after the December 2026 supervisor meeting

Status: Accepted 2026-12-19
Date: 2026-12-19   Approved by: Emir   Source: supervisor meeting 2026-12-01 and Emir's handwritten notes from it; advisor chat 2026-12-19
Reviewed by Emir: yes — 2026-12-19, accepted on the advisor chat's recommendation (Emir delegated the call)

## Decision
- Subgoals (goal, initiation, reset hooks) are declared by humans through `TaskSpec`.
- Option / subgoal discovery is out of scope; it is cited from the literature as an assumption.
- Automatic growth (G-1…G-3, the Phase B heuristic) is out of scope.
- The deliverable is a working, demonstrable system (recognition + frozen hierarchy + retention), with
  its simplifying assumptions and component limits stated.
- A small UI for the demo has priority; scaling gets limited effort after the demo.

## Why
The supervisor said there is no time left to solve open RL problems and asked for a working demo.

## Rejected alternatives
- Keeping [0007](0007-automatic-growth-in-scope.md)'s full scope.

## Evidence
A scope decision set by the supervisor, not an experimental one. [0010](0010-decide-empirically.md)
still applies to design questions inside this scope.

## Effect on 0006
Its claims are reported against this scope; "compose while learning" is shown with human-declared
structure only ([0006](0006-claim-compose-and-reuse.md)).

## Future work
- Automatic growth (G-1…G-3)
- Option / subgoal discovery
- In-stream task switching ([0018](0018-gru-root-selection.md))
- AE-triggered growth ([0019](0019-ae-threshold-and-trigger-gate.md))
- BlockedUnlockPickup reuse ([0017](0017-w2-reuse-with-a-ball.md))
- Bounded-replay recognition

## Affects
[0005](0005-fixed-manual-task-order.md), [0007](0007-automatic-growth-in-scope.md), roadmap Track G and UI.
