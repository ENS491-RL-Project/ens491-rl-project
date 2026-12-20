# Draft Final Report: claims table

Every number the report uses, one row each. A number with no row does not enter the report.
The **Sentence** column gives the planned section; the drafted text carries the row IDs as comments after each paragraph in `docx_source/sections/*.py`.

**Cut-off:** `main` @ `bb240b9` (2026-12-19, after PR 44). Every number below was re-read from its
source file on 2026-12-19; rows carried over from `reports/progress2/claims.md` keep their old ID in
brackets.

**Conventions.** Mode is written per row: `A` = deterministic (argmax) action choice, `S` = sampled.
A and S never share a comparison. Where the mode is not a field of the result file, the column
*Mode source* names where it was looked up (script or default), never inferred. "Dev" = development
layouts; **no number here comes from the reserved final test set (decision 0015), which is unopened.**
Layout (env seed) ranges are given because two results on different ranges must not be compared as
if paired.

---

## 0. Repo state and scope

| ID | Value | What it is | Source (file → field) | Sentence |
|---|---|---|---|---|
| R1 | `bb240b9` | `main` commit read | `git log -1 origin/main` | Appendix |
| R2 | 11 frozen nodes | frozen skills in the registry | `runs/v2/regression.json` → `rows[*].status == "frozen"` (11 rows) | §3, §4 |
| R3 | 3 recognisable top-level tasks (Unlock, DoorKey, UnlockPickup) | GRU labels = registered roots | decision 0018 "Decision"; `gru_top_tasks_summary.json` → `tasks` | §3, A6 |
| R4 | dependency closures 3 / 5 / 8 nodes | nodes the Unlock / DoorKey / UnlockPickup roots use | `docs/plans/2026-12-08_W8_summary.md` (matrix paragraph) | §3 (figure caption) |
| R5 | cpu | device of every training run read here | every training JSON → `device` | §2.2 |
| R6 | MVP scope set at the supervisor meeting of 2026-12-01, recorded 2026-12-19 | re-scope | decision 0021 → `Source`, `Status` | §7 |

## 1. Acceptance rule and evaluation seeds (Methodology)

| ID | Value | What it is | Source | Sentence |
|---|---|---|---|---|
| M1 | ≥ 0.90 success and Wilson 95 % lower bound ≥ 0.80, two consecutive 50-episode evaluations, ≥ 1 policy update apart, A | acceptance rule (stabilisation) | CLAUDE.md "Stabilization"; decision 0004; every meta → `criterion` | §3 |
| M2 | 46/50 | smallest count that passes the Wilson bound | [L15] PR-II ledger | §3 (if needed) |
| M3 | stopping seeds 10000–10049; held-out 20000–20049 (50 episodes, A) | the two fixed seed sets of every node | [L15]; `regression.json` → `seed_base` 20000 | §3 |
| M4 | reward 1 − 0.9·steps/timeout on success, else 0, from the skill's own goal | reward | CLAUDE.md "Reward"; v2 §2 | §3 |
| M5 | 147-dim observation (7×7×3 partial view, normalised) | policy input | CLAUDE.md "Observations" | §3 |
| M6 | primitive network 147→64→64 MLP | size | CLAUDE.md "Stack" | §2.2, §3 |
| M7 | PPO for primitives; masked PPO for composites; one composite step = one whole child execution | training | CLAUDE.md "Training" | §3 |
| M8 | per composite, at most `max_decisions` own choices per run | selection cap | CLAUDE.md "Hierarchy"; decision 0009 | §3 |
| M9 | goal-only mask: a skill is available while its goal is not yet reached | default mask | CLAUDE.md "Masking is goal-only" | §3, §4.2 |
| M10 | strict mask: additionally only skills whose start condition holds | strict mask (control) | W1b-1 summary (C1 arms); PR-II ledger §4 | §4.2 |
| M11 | composite PPO: `n_steps` 64, 8 envs, lr 3e-4, γ 0.99, clip 0.2, ent 0.01 | hyperparameters (growth composite as example) | `growth_plan_s42/report.json` → `ppo`, `n_envs` | Appendix |

## 2. Reuse (Section 4, finding 1)

| ID | Value | Mode | Source (file → field) | Sentence |
|---|---|---|---|---|
| U1 [N6] | UnlockPickup skill: held-out 49/50, each of 3 seeds | A | `w1b_unlock_pickup_s{43,44,45}.json` → `arms.learned` (49, 50) | §1, §4.2 |
| U2 [N17, F1] | flat PPO on UnlockPickup: 0/50 on the same held-out seeds, 3 seeds, after 3,000,320 env steps each, not accepted (censored) | A (held-out rule) | `flat_unlockpickup_ppo_s*.json` → `report.heldout.successes` = 0, `report.steps_trained` = 3,000,320 | §1, §4.2 |
| U3 [N5] | fresh 486/500 = 0.972 (Wilson 0.954–0.983), mean 31.05 steps, 14 timeouts, identical on each seed; layouts 54000–54499 | A | `w1b_unlock_pickup_s*_fresh.json` → `fresh` | §4.2 |
| U4 [N9] | random choice among available skills, fresh: 359 / 375 / 359 of 500; mean 148.4 / 139.4 / 146.8 steps | A for frozen children; selector random | same → `random_over_available_control` | §1, §4.2 |
| U5 [N8] | random choice under the strict mask: 49/50 held-out (ties learned), all 3 seeds | A children | `w1b_unlock_pickup_s*.json` → `arms.random_strict_mask` | §4.2 |
| U6 | random over available, held-out: 40 / 39 / 35 of 50 | A children | same → `arms.random_over_available` | Appendix table |
| U7 [N7] | the three selectors act identically (same held-out and fresh episodes): one result, not three | — | W1b-1 summary "The three seeds are one result" | §4.2 (same paragraph as U1/U3) |
| U8 [N4] | accepted after 1,536 decisions (2 policy updates) on each seed | — | `w1b_unlock_pickup_s*.json` → `decisions_to_stable`; W1b-1 summary table | §4.2 |
| U9 [N2] | `pickup_box` admitted under the exception rule (decision 0014): never met the acceptance rule in training; chosen on argmax hand-over rate 485/488 measured on the selection range 53000–53499 (a selection figure); held-out 41/50 | A | `0-4_pickup_box/meta.json` → `acceptance`; `regression.json` → `{0,4} pickup_box` 41/50 | §4.2 (same paragraph as U1) |
| U10 [N16] | `unlock_door` (learned on Unlock) is a child of both DoorKey and UnlockPickup skills, unchanged | — | `2-1_solve_doorkey/meta.json`, `2-2_unlock_pickup/meta.json` → `children` | §4.2 |
| U11 [N10] | the 2.8 % fresh loss lies before the hand-over to `pickup_box` (inference: gate shows every episode reaching the hand-over succeeded, 48/48, 49/49) | A | W1b-1 summary; `w1b_unlock_pickup_gate.json` | Appendix |
| U12 [K1, L9] | DoorKey skill: held-out 50/50 on 3 seeds; depth 3 (root → `unlock_door` → primitive) | A | `solve_doorkey_h68_s*.json` → `composite.heldout`; `regression.json` (recorded 1.0, now 1.0) | §4.2 |
| U13 [M1/M2 of PR-II] | DoorKey learned vs random among available: 50/50 at 14.24 steps vs 0.82–0.92 at 113–143 steps (held-out, 3 seeds) | A children | PR-II ledger §4 rows M1, M2 (`solve_doorkey_s*.json` → `arms`) | Appendix table |
| U14 | regression: all 11 frozen nodes re-scored on held-out, scores unchanged from their recorded values (pickup_box has no recorded value; now 41/50) | A | `runs/v2/regression.json` → `recorded`, `now` | §4.2 / Appendix |
| U15 | frozen library held-out scores: get_key 50, open_door 50, go_to_goal 46, get_key_yellow 47, get_key_blue 43, open_door_tk 47, drop_held 50, pickup_box 41, unlock_door 49, solve_doorkey 50, unlock_pickup 49 (of 50) | A | `regression.json` → `successes` | Appendix table |
| U16 [L11] | below 0.90 on held-out although accepted on stopping seeds: get_key_blue 43/50; pickup_box 41/50 never met the rule | A | [P14] PR-II ledger | Appendix (one sentence explains) |
| U17 [W4a] | flat PPO with memory (LSTM) on UnlockPickup: not accepted on 3/3, held-out 0/50 | A | `docs/kb/status.md` W4a row; `flat_unlockpickup_rppo_s*.json` | §4.2 (optional, one clause) |

### 2b. Growth from a declared task (DoorKey, composite-first)

| ID | Value | Mode | Source | Sentence |
|---|---|---|---|---|
| G1 | composite-first DoorKey skill on 4 frozen children: accepted; own env steps 33,741 / 44,600 / 46,945; wall 8.8 / 14.2 / 12.8 s (seeds 42 / 43 / 44) | — | `growth_plan_s{42,43,44}/report.json` → `tasks.composite_first.record.attempts[0].report.env_steps_own`, `wall_seconds` | §4.2 |
| G2 | fresh 100/100 on every seed, layouts 152000–152099 | A (deterministic composite evaluation: `node_trainer` default; CLAUDE.md "deterministic evaluations") | same → `tasks.composite_first.fresh` | §4.2 |
| G3 | primitive-first arm (one new primitive for DoorKey): own 480,000 / 300,000 / 300,000 env steps, 278.6 / 178.4 / 172.2 s; fresh 100/100 each | A | same → `tasks.primitive_first` | §4.2 |
| G4 | three-seed mean physical cost incl. stopping evaluations: composite-first 51,255, primitive-first 624,627 | — | B3 audit, paragraph 2; `growth_own_costs.json` | Appendix cost table |
| G5 | composite-first cost excludes the frozen library it reuses (children 611,817 env steps) | — | report.json → `env_steps_children` | §4.2 (same sentence as G1) |

## 3. Retention (Section 4, finding 2)

All rows: 100 dev layouts per task, 210000–210099, the same for both systems ("common map").
Routed hierarchy mode: A — `src/task_detection/routing.py` builds `Executor(root)`, whose default
`execution_mode` is `DETERMINISTIC` (`src/skills/executor.py` line 73). Flat mode: A —
`scripts/train_flat_sequential.py` docstring line 9 ("scored deterministically on 100 fixed").

| ID | Value | Source (file → field) | Sentence |
|---|---|---|---|
| T1 | routed hierarchy, Unlock: 98 / 98 / 98 per 100 at stages 1, 2 and 3 (training seeds 42 / 43 / 44) | `w8_w4b_common_map.json` → `rows[*].routed_successes` | §1, §4.3, Fig. |
| T2 | routed hierarchy, DoorKey: 100 / 100 / 100 at stages 2 and 3 | same | §1, §4.3, Fig. |
| T3 | routed hierarchy, UnlockPickup at stage 3: 98 / 98 / 94; supplied root 98 / 98 / 98 | same | §4.3 |
| T4 | old-task rows: 9/9 within 5 points of the supplied-root run; worst gap 0 points | same → `passed_old_task_rows`, `worst_old_task_gap_pp` | §4.3 |
| T5 | flat sequential PPO, Unlock: stage 1 88 / 96 / 96; stage 2 82 / 22 / 75; stage 3 0 / 91 / 0 | `w4b_sequential_s{42,43,44}.json` → `stages[*].matrix.unlock.successes` | §1, §4.3, Fig. |
| T6 | flat, DoorKey: stage 2 100 / 68 / 96; stage 3 0 / 0 / 0 | same → `matrix.doorkey` | §1, §4.3, Fig. |
| T7 | flat, UnlockPickup at stage 3: 0 / 81 / 0 | same → `matrix.unlockpickup` | §4.3 (must be explained) |
| T8 | flat seed 43's DoorKey stage was not accepted: 1,501,184 env steps (budget), score 68 | `w4b_sequential_s43.json` → `stages[1].stable` = false, `steps_trained` | §4.3 (same paragraph as T6) |
| T9 | flat UnlockPickup stage: 3,000,320 env steps, not accepted, all seeds | same → `stages[2]` | §4.3 |
| T10 | flat seeds 45, 46 (reported separately): stage 3 Unlock 0 / 0, DoorKey 0 / 0 | `w4b_sequential_s{45,46}.json` | Appendix table |
| T11 | flat stage-1 Unlock accepted 5/5 seeds; DoorKey 4/5 | status.md "Local unattended follow-up"; B3 table | Appendix |
| T12 | flat stage 4 (Blocked) exists; seed 43 Unlock 56, UnlockPickup 64, Blocked 74; others 0 | `w4b_sequential_s*.json` → `stages[3]` | not used in body (hierarchy has no stage 4) |
| T13 | collapse probe: from the accepted DoorKey weights of seeds 42/44/45/46, 1M steps on unrewarded UnlockPickup → DoorKey < 0.20 in 4/4 at lr 3e-4; at lr 3e-5 DoorKey kept ≥ 0.80 in 0/4 (best 0.60, seed 46) | A (same scorer, 100 layouts from 210000) | `docs/plans/2026-12-08_W4b_collapse_probe_plan.md` "Result"; `runs/v2/baselines/w4b_probe/*.json` → `after_matrix` | §4.3 |
| T14 | the probe's reading: collapse under an unrewarded new task; seed 43 kept Unlock because its new task gave reward (UnlockPickup 81) | probe plan "Reading" | §4.3 |
| T15 | hierarchy skills are frozen: the skill layer cannot change by construction; what varies across stages is only the recogniser checkpoint | decision 0022; W8 summary protocol | §4.3 (caveat, same paragraph) |
| T16 | in Unlock the shared opening finishes the task before root selection: 98/100 (`solved_by_observer`) at every stage and seed | `w8_w4b_common_map.json` → `rows[*].solved_by_observer` | §4.3, §4.4 (same paragraph as T1) |
| T17 | the hierarchy column includes recognition; the flat arm is given the task directly | W8 summary "Matched W8 and W4(b)" | §4.3 |
| T18 | archived W8 matrix (layouts 127000–127099): same 9/9, gap 0; fresh replication 211000–211099: 900 paired comparisons identical, Unlock 98, DoorKey 100 | `w8_matrix.json`; `w8_calibrated_fresh.json`; W8 summary | Appendix |

## 4. Recognition (Section 4, finding 3)

| ID | Value | Source | Sentence |
|---|---|---|---|
| K1 | GRU (recogniser trained on all three tasks at once), correct task: Unlock 0.96 / 0.98 / 0.98, DoorKey 1.00, UnlockPickup 0.97 / 0.97 / 0.96 (100 episodes per task, layouts 99000–99099, seeds 42 / 43 / 44) | `gru_top_tasks_summary.json` → `arms.common_unlock[*].tasks[*].classification_accuracy` | §4.4 |
| K2 | after three tasks added in sequence (stage 3, common map): correct task Unlock 98 / 96 / 99, DoorKey 100 / 100 / 100, UnlockPickup 100 / 100 / 97 per 100 | `w8_w4b_common_map.json` → stage-3 rows `correct_identity` | §1, §4.4 |
| K3 | recognition waits for the shared opening: mean steps to decision ≈ 14.1 (Unlock), 8.7 (DoorKey), 14.7 (UnlockPickup) | `gru_top_tasks_summary.json` → `mean_recognition_steps` | §4.4 |
| K4 | the shared opening is the frozen `unlock_door` skill run on every task until the decision | decision 0018 "Decision" | §3, §4.4 |
| K5 | without the shared opening (agent only turns in place): correct task Unlock 0.41 / 0.01 / 0.00, UnlockPickup 0.03 / 0.04 / 0.21; DoorKey 1.00 | `gru_top_tasks_summary.json` → `arms.rotation` | §4.4 |
| K6 | first pilot with sub-skill labels: routed Unlock success 0.16 vs supplied 1.00 (50 episodes) | decision 0018 "Why" | not used / Appendix |
| K7 | routed task success matches supplied-root within 0.01 | GRU_top_tasks plan "Results" table | §4.4 |
| K8 | GRU is retrained after each new task with all stored data of earlier tasks (full replay); bounded replay (100 / 25 old episodes per task) gave Unlock identity 0.64–0.90 / 0.30–0.54 and missed the criteria | decision 0022 | §3 (A7), §4.4 |
| K9 | in-episode switching recognition: stable-segment identity 0.474 / 0.523 / 0.565, gated off | decision 0018 "Evidence" | §4.4 limit, §8 |
| K10 | GRU: hidden size 64, window N = 20, confidence 0.6 | GRU_top_tasks plan "Fixed protocol" | §3 / Appendix |
| K12 | calibrated recogniser (demo viewer, fresh check): temperature fitted on validation layouts 1.454 / 1.205 / 1.015, threshold 0.5 (seeds 42 / 43 / 44). Fresh layouts 211000–211099, 100 per task: routed (paired) task success Unlock 98 / 98 / 98, DoorKey 100 / 100 / 100, UnlockPickup 98 / 98 / 97; supplied root Unlock 98, DoorKey 100, UnlockPickup 98 on every seed. So: equal on Unlock and DoorKey, within one episode on UnlockPickup (seed 44). Section 4 results use the uncalibrated `stage*/gru_seq20_best.pt` at the default threshold 0.6. Mode deterministic: `Executor` default (`src/skills/executor.py`, `execution_mode=DETERMINISTIC`). Figure 4's episode is recorded with the seed-42 calibrated copy (`scripts/record_demo.py` `GRU_CKPT`) | `runs/v2/gru/plan2_replay_full_s4{2,3,4}/stage3/calibrated.pt` → `calibration.temperature`, `calibration.threshold`; `runs/v2/w8_calibrated_fresh.json` → `seed_base`, `rows[*].paired`, `rows[*].supplied` | §3.4 (one sentence on what the copy is, after round 18; source also decision 0018 "Calibration"), §4.3 (result; moved from §3.4 to §4.7 after round 14, to §4.3 after round 15), Table 2 |
| K13 | calibrated recogniser, recognition on fresh layouts 211000–211099 (100 per task, paired): Unlock correct 97 / 97 / 97 (3 chose UnlockPickup per seed; of these, 2 after the observer had reached the task goal, 1 before, which failed), DoorKey 100 / 100 / 100, UnlockPickup 100 / 100 / 99 (seed 44: 1 chose Unlock) | `runs/v2/w8_fresh/calibrated_s4{2,3,4}_paired.json` → `confusion_matrix`, `tasks[task=unlock].episodes[*].predicted_task`, `task_reached_before_selection` (labels index: 0 unlock, 2 unlockpickup) | §4.3 |
| K11 | stage-3 Unlock identity 2 / 4 / 4 points below stage 1 (archived matrix) | W8 summary, paragraph after first table | Appendix |

## 5. Tested and dropped: Progressive-Network lateral connection

`go_to_goal`, 10 training seeds per arm, metric = env steps to acceptance (A rule).

| ID | Value | Source | Sentence |
|---|---|---|---|
| P1 [V1–V3] | median steps to acceptance: no lateral 190,464; lateral from frozen `open_door` 178,176 (9/10 accepted); lateral from an untrained network 184,320 | `docs/plans/2026-11-15_W7_summary.md` Results; `runs/v2/w7/w7_lateral.json` | §4.5 |
| P2 [V4] | one-sided exact Wilcoxon signed-rank on paired seeds: lateral vs none p = 0.469, median ratio 0.977; lateral vs untrained p = 0.354 (rule: p < 0.05 and ratio ≤ 0.80) | W7 summary test table | §4.5 |
| P3 [V5] | would have detected a 25 % reduction 8 times in 10 (30 %: 19 in 20) | W7 summary "What the design could have seen" | §4.5 |

## 6. Partial result: autoencoder novelty

Fixed threshold mean + 2 sd on known-task data; 100 test episodes per task (layouts 126000–126099), three training seeds.

| ID | Value | Source | Sentence |
|---|---|---|---|
| N1 | DoorKey held out: AUC 0.992–0.998 (shared and per-task AE, original scenes) | `runs/v2/ae_plan_s{42,43,44}/report.json` → `rows[withheld=doorkey, variant=original].auc`; decision 0019 | §4.6 |
| N2 | Unlock held out: per-task AE AUC 0.06–0.18 (0.177 / 0.156 / 0.060), shared AE 0.53; novel recall 0.06 at a 0.01 false-alarm rate | same → `withheld=unlock, variant=original` (`auc`, `tpr`, `fpr`) | §4.6 |
| N3 | UnlockPickup held out: AUC 0.971–0.974 | same | Appendix |
| N4 | pre-set gate (AUC ≥ 0.90, known FPR ≤ 0.05, novel TPR ≥ 0.80 over every fold, variant, seed): not met, both strategies | `runs/v2/ae_plan_gate.json` → `accepted: false`; decision 0019 | §4.6 |
| N5 | scenes with a ball raise known-task false alarms (FPR 0.53–0.95) | same reports, `ball_near` / `ball_far` rows | §4.6 (one clause) |
| N6 | Unlock scenes are contained in DoorKey/UnlockPickup scenes, so a held-out Unlock looks familiar (inverted AUC) | decision 0019 "Known limit" | §4.6 (as the explanation the decision records; not separately tested) |

## 7. Where the system stops

| ID | Value | Mode | Source | Sentence |
|---|---|---|---|---|
| B1 | ball moved by the environment (oracle): `get_key` 201/500, `unlock_door` 160/500, `unlock_pickup` 132/500; ball removed, same layouts: 491/500, 491/500, 483/500 | A (frozen) | `docs/plans/2026-12-08_W2_closeout.md` table; `runs/v2/a5_transfer_probe.json` | §4.7 |
| B2 | after a learned `move_blocker` (493/480/483 of 500 succeed): `unlock_pickup` 0 / 2 / 1 of 500 | A | W2 closeout; `a5_learned_handoff.json` | §4.7 |
| B3 | four repair attempts (two ball-clearing variants, two ball-tolerant key skills) all missed the pre-set bar (≥ 0.90 after the hand-over); best UnlockPickup 0.32 over 500 | A | W2 closeout "Acceptance bar"; decision 0017 Closed | §4.7 |
| B4 | flat PPO on BlockedUnlockPickup: 0/50 held-out after 3,000,320 env steps, 3 seeds | A | [F2] `flat_blocked_ppo_s*.json` | §4.7 |
| S1 | DoorKey skill, bigger rooms, root supplied: 6x6 50/50, 8x8 18/50, 16x16 3/50 (layouts 212000–212049) | A (`execution: "deterministic, root supplied"`) | `runs/v2/scaling_probe_doorkey.json` | §1, §4.7 |
| S2 | failures by active skill, 8x8: `go_to_goal` 22, `get_key` 7, `open_door` 3; 16x16: `get_key` 29, `go_to_goal` 17, `open_door` 1 | A | same → `failures_by_active_skill` | §4.7 |
| S3 | causes on big rooms not separated (time limits tuned to 6x6 vs navigation) | — | demo viewer plan, scene 4 caveat | §4.7 |

## 8. Cost (only what B3 supports)

| ID | Value | Source | Sentence |
|---|---|---|---|
| C1 [N12] | UnlockPickup hierarchy, new nodes, per run: 2,374,637–2,379,430 env steps (2.79M with the reused `unlock_door`) | W1b-1 summary "Cost" | §4.8, Appendix |
| C2 | flat UnlockPickup: > 3,000,320 per run (censored); ratio ≥ 3,000,320 / 2,379,430 = 1.26, "at least about 1.3×" | B3 audit "What it does not support", last bullet | §4.8 |
| C3 | through DoorKey: hierarchy 561,756–570,536 (re-measured) / 773,955 (as built) vs flat 650,000–900,000: no reuse advantage | B3 limited comparison; [K6, K5, K8] | §4.8 |
| C4 | sequential flat cumulative IQM: Unlock 644,467; DoorKey 1,018,764 (lower bound); UnlockPickup 4,597,484 (lower bound) | B3 table; `b3_w4b_cost_summary.json` | Appendix |
| C5 | research cost of `pickup_box` ≈ 28.5M env steps (28,549,749) | [P7]; W1b-1 summary | §4.8 (cost of finding the recipe) |
| C6 | what B3 does not support: matched five-seed curve; like-for-like totals; anything on Blocked | B3 "What it does not support" | §4.8 |

## 9. Compute and carbon estimate (Section 4 closing paragraph)

Process-hours from recorded `wall_seconds`; runs often ran in parallel, so not machine-hours. A lower
bound: GRU and AE training, all evaluation-only scripts, smoke runs and runs kept only in
`runs/training/` are not counted. **Energy was not measured.**

| ID | Value | Source | Sentence |
|---|---|---|---|
| E1 [X7, N18] | through PR-II: 92,909.5 s = 25.8 h | PR-II ledger X7/N18 | Appendix |
| E2 | since PR-II, training runs with recorded wall time: sequential flat 5 seeds × 4 stages 13,880.4 s; growth pilots 665.0 s; `move_blocker` ×9 1,437.2 s; `get_key_b` ×3 767.4 s; `get_key` retrain ×3 245.9 s; recurrent flat ×6 19,621.8 s; robust key ×3 1,027.6 s; total 37,645.3 s = 10.5 h | each `runs/v2/<file>.json` → `wall_seconds` (or `report.wall_seconds`) | Appendix |
| E3 | total recorded ≈ 36.3 h (130,554.8 s) | E1 + E2 | §4.9 |
| E4 | assumed 90 W per process → ≈ 3.3 kWh (3.26); × 0.4 kg CO₂/kWh (Proposal / PR-I factor) → ≈ 1.3 kg CO₂e (1.31) — an estimate, labelled as such | PR-II `content.py` line 684 (assumptions); arithmetic here | §4.9 |
| E5 | per functional unit: composite-first DoorKey skill 8.8–14.2 s vs primitive-first 172–279 s (same task, same library); UnlockPickup ≥ 1.26× fewer env steps than flat (C2) | G1, G3, C2 | §4.9 |
| E6 | Proposal estimate 10–30 GPU-hours, 1.5–4.5 kWh per full run | [X11] | §4.9 |

## 10. Demo

| ID | Value | Source | Sentence |
|---|---|---|---|
| D1 | viewer, four recorded scenes (full system, full depth, retention, where it fails); recorded scenes open by double-click, no server; per-step skill timeline, question/claim/caveat per scene, glossary (PR 51, PR 52) | `docs/plans/2026-12-19_demo_viewer.md`; `demo/viewer/index.html` | §4.7 |
| D2 | 5,121 recorded frames | same, "Reproduction" | not used |
| D3 | layouts 210000–210002 (system and flat), 210000 (supplied-root scenes), 212000–212049 (probe) | same, "Seeds and checkpoints" | Appendix |
| D4 | two live scenes when opened from `scripts/demo_server.py`: any task and layout, routed system vs flat PPO seed 42 after stage 3; adding DoorKey as a composite over four frozen skills in a temporary registry, deleted on exit; final-test layouts refused (checked 2026-12-20 with layout 271136090); the live flat network is seed 42 after stage 3, which scored 0 / 0 / 0 of 100 in Table 5 (T5, T6) | `scripts/demo_server.py` docstring and guards; `demo_live_check.md` | §4.7 |
| D5 | one live add-a-task run (2026-12-20, this laptop, CPU): accepted, 42,639 own env steps, 55.9 s wall including the acceptance checks, held-out 50/50; not quoted in the report since round 15 (one run adds no evidence; readers read it as a duplicate of G2 with another denominator) (the 55.9 s vs G1 8.8–14.2 s gap was not explained, so the time stays out) | `demo_live_check.md` | §4.7 |

## 11. Team, dates

| ID | Value | Source | Sentence |
|---|---|---|---|
| Z1 | cover: title, five members with IDs, supervisor Zeki Doruk Erden | PR-II docx cover (built from PR-I's cover by `build_docx.py`, not from `content.py`) | title page |
| Z2 | Draft Final due Sunday 2026-12-20; Final 2027-01-03 | `docs/kb/status.md` Course reports; [P13] | title page date, §7 |
| Z3 | v2 redesign: H-0 on 2026-10-01, depth-3 DoorKey frozen 2026-10-02 | status.md roadmap H-0…H-6 | §7 |

---

## 12. Rows added while drafting (Phase 3)

| ID | Value | Source | Sentence |
|---|---|---|---|
| X1 | DoorKey skill vs random among available, held-out: learned 50/50 at 14.24 steps each seed; random 43 / 46 / 41 of 50 at 120.1 / 113.3 / 143.1 steps; random under strict mask 50/50 at 14.24 | `solve_doorkey_s{42,43,44}.json` → `arms` | Table 4 |
| X2 | recognition delay in the system after three tasks: mean 8.72 steps (DoorKey), 18.6–18.7 (Unlock), 18.95–19.0 (UnlockPickup) | `w8_w4b_common_map.json` → stage-3 `mean_recognition_steps` | §4.3 |
| X3 | licences: MiniGrid 3.1.0 Apache 2.0 (its `licenses/LICENSE` file; the METADATA `License:` field says MIT, the file wins); Gymnasium 1.3.0, Stable-Baselines3 2.9.0, sb3-contrib 2.9.0 MIT (LICENSE files); PyTorch 2.14.1 BSD-3-Clause main licence with bundled Apache-2.0 / BSD-2 / BSL-1.0 / MIT parts; Streamlit 1.64.0 Apache-2.0; NumPy 2.2.6 BSD | `ens491` env `site-packages/*.dist-info/METADATA` → `License` / `License-Expression` | §2.2, §5 |
| X4 | primitive PPO: `n_steps` 256, batch 256, 4 epochs, lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent 0.01, 8 envs (get_key as example) | `runs/v2/0-1_get_key/meta.json` → `ppo`, `n_envs` | Appendix C |
| X5 | sequential flat: continues from the previous stage's weights (stage 1 from scratch); stage budgets 1.5M / 1.5M / 3M / 3M | `w4b_sequential_s42.json` → `stages[*].init_from_policy_state`, `budget` | §3.5 |
| X6 | why v1 was replaced: little progress June–September 2026; PN on the critical path and the second column never stabilised on FourRooms; supervisor's April notes asked for an unbounded recursive controller first; how layers are created and how termination propagates was left open | decision 0001 "Why" | §7.2 |
| X7 | MiniGrid view: 7×7 cells × 3 values (object, colour, state) = 147; actions: turn left/right, forward, pick up, drop, toggle (done unused) | CLAUDE.md "Observations"; MiniGrid docs [1] | §3.1 |
| X8 | GRU-free baseline of start: rotation-only recogniser identified Unlock 0.41 / 0.01 / 0.00 and UnlockPickup 0.03 / 0.04 / 0.21; 13 groups of identical start views with conflicting Unlock/UnlockPickup labels | `GRU_top_tasks.md` "Second experiment"; `gru_top_tasks_summary.json` → `arms.rotation` | §4.3 |
| X9 | move_blocker succeeds 0.92–0.99 on its own task (3 seeds) | W2 closeout "Finding" | §4.6 |
| X11 | composite network: `MaskablePPO("MlpPolicy")` with no `net_arch`, i.e. the sb3-contrib default two hidden layers of 64 | `src/training/node_trainer.py` line 529 | Appendix C |
| X12 | box-picking skill: 3 specifications tried, none met the acceptance rule in training | PR-II ledger P1, P2, B1 (`met_0004: false`) | §7.3 |
| X13 | colour-matching selector (`unlock_matching`): not accepted; held-out 39 / 40 / 40 of 50 (0.78 / 0.80 / 0.80), A | [C2] PR-II ledger; `unlock_matching_s*.json` → `heldout` | §4.6 |
| X14 | in-episode switching test: task changed every 120 steps; stable accuracy 0.474 / 0.523 / 0.565 | `runs/v2/gru/plan2_replay_full_s*/stream_v2.json` → `segment_steps`, `stable_accuracy` | §4.3 |
| X15 | turn-in-place recogniser: 100 episodes per task (layouts 97000–97099), 3 training seeds | `gru_top_tasks_s42.json` → `episodes_per_task`, `seed_base`; GRU_top_tasks plan | §4.3 |
| X16 | box skill hand-over: 485/488 A on 53000–53499 (500 layouts, 488 valid: in 12 the hand-over was never reached) | [N2, P4] PR-II ledger | §4.1 |
| X17 | flat sequential DoorKey stage budget 1.5M (seed 43 stopped at 1,501,184) | X5, T8 | §4.2 |
| X18 | recurrent flat PPO on UnlockPickup: 3,000,320 steps, held-out 0/50 on 3 seeds | `docs/plans/2026-11-16_W4a_summary.md` table | §4.1 |
| X19 | ball-moving skill in the hand-over test: 493 / 480 / 483 of 500; best UnlockPickup after any hand-over 162 / 500 | W2 closeout table and "Acceptance bar" | §4.6 |
| X20 | timeline: PR-I 24 May 2026; redesign 1–2 Oct; spec 1 and 2 of box skill fail Oct (H-7, H-7a, 2026-10-02); 15 Nov W1a/spec 3/W1b-1/W7/PR-II; 29 Nov GRU top tasks, AE, A5 ball probes, growth pilot; 1 Dec meeting; 7–8 Dec W4(b), W8, B3, collapse probe; 19 Dec viewer, scaling probe; Final 3 Jan 2027 | status.md roadmap and dated notes; [T3], [P13] PR-II ledger; decision 0021; plan file dates | §7 Table 4 |
| X21 | recogniser commits only when the shared opening has finished (`observer.ready` = executor finished) and the prediction is confident | `src/task_detection/routing.py` lines 22–23, 79–86 | §3.4, §4.3 |
| X22 | viewer episode (DoorKey, layout 210000, seed-42 calibrated recogniser): pickup at step 11, door opened step 18, DoorKey probability 0.92 at step 3 and above after, DoorKey skill selected after step 18, go_to_goal 6 steps, 24 total, success | `demo/viewer/data.js` → `episodes[3]` | §4.7 |
| X23 | retention old-task rows: 0 discordant episodes (supplied_only = routed_only = 0), bootstrap 95 % gap interval [0, 0] | `w8_w4b_common_map.json` → old rows | §4.2 |
| X24 | DoorKey recognition delay range 4–19 steps (seed 42, stage 3); layout 210000 = 18 | `runs/v2/w8_w4b_common/s42_stage3.json` → `tasks[doorkey].episodes[*].recognition_steps` | §4.3 |
| X25 | flat / hierarchy incl. reused unlock_door: 3,000,320 / 2,791,247 = 1.075 (≥ 1.07) | C1, C2 arithmetic | §4.9 |
| X26 | per functional unit at assumed 90 W: composite-first 8.8–14.2 s = 0.22–0.36 Wh (0.09–0.14 g CO₂e); primitive-first 172.2–278.6 s = 4.3–7.0 Wh (1.7–2.8 g) | G1, G3 × 90 W × 0.4 g/Wh | §4.9 |
| X27 | primitive-first arm = one primitive (`{0,4} growth_doorkey_primitive`, n = 0) trained on DoorKey with the task goal as its own goal | `growth_plan_s*/report.json` → `primitive_first` attempt `kind`, `id` | §4.1 |
| X28 | flat seed 43: Unlock 96 → 22 (stage 2) → 91 (stage 3); its UnlockPickup stage 81 | T5, T7 | §4.2 |
| X29 | mean episode length (all episodes, `evaluation.py` line 240): UnlockPickup learned / strict-mask random, held-out 29.02 (Table: 29.0); fresh 31.05 (31.1); growth DoorKey fresh 13.37 (13.4) | `w1b_unlock_pickup_s*.json` → `arms.*.mean_length`; `_fresh.json`; `growth_plan_s*/report.json` → `fresh.mean_length` | Table 4 |
| X30 | box skill seed 45 sampled: own start states 459/500, hand-over 488/488 | [B4] PR-II ledger (`meta.acceptance.a_w1a_test_sampled`) | §4.1 |
| X31 | after the UnlockPickup stage: flat seeds 42/44/45/46 score 0/100 on UnlockPickup, Unlock and DoorKey; seed 43 scores 81 / 91 / 0; so every one of the 5 runs ends at 0 on at least one old task | `w4b_sequential_s{42..46}.json` → `stages[2].matrix` | §1, §4.1, §4.2 |
| X32 | UnlockPickup, recogniser seed 44: 6 failures; supplied root fails on 2 (210023, 210099); 3 more are wrong choices (210011, 210061, 210067); in 210047 the right root failed, and so did the supplied root after the same wait | `w8_w4b_common/s44_stage3.json` → `tasks[unlockpickup].episodes` | §4.3 |
| X33 | ball tests: moved/deleted ball on layouts 81000–81499 (ball put on a uniformly drawn reachable cell of the left room); after the ball-moving skill on 82000–82499 | A5 transfer-probe plan; A5 learned-handoff, move_blocker_b/c plans | §4.6 |
| X34 | the 773,955 / 561,756–570,536 hierarchy cost is one build / composites re-trained on 3 seeds, so "three seeds" applies to flat PPO only | C3, K5, K6 | §4.9 |
| X35 | retention seeds 42/43/44 of our system share the same three root policies (same `policy_sha256`); only the recogniser differs | `w8_w4b_common/s4{2,3,4}_stage3.json` → `roots` | §3.5, §4.2, Fig. 3, Table 5 |
| X36 | time limits: get_key 120, open_door 60, go_to_goal 120, drop_held 30, pickup_box 120, unlock_door 240, solve_doorkey 360, unlock_pickup 288; `max_decisions` 8 for the three composites | `runs/v2/*/meta.json` → `timeout`, `max_decisions`; `pickup_box_s3_s45.json` | Table 2 |
| X37 | composite PPO: frozen `unlock_door`, `solve_doorkey` used `n_steps` 256, batch 256; `unlock_pickup`, H-6.8 re-runs and growth 64 / 64 (corrects M11) | `runs/v2/{1-1,2-1,2-2}_*/meta.json` → `ppo`; `solve_doorkey_h68_s42.json` | Table 2, Table C1 |
| X38 | small learning rate (3e-5) DoorKey after the stage: 0 / 0 / 0 / 60 of 100 (seeds 42/44/45/46) | probe plan Result table | §4.2 |
| X39 | AE recall 0.81–1.00 and AUC 0.971–0.974 with UnlockPickup held out (shared 0.971–0.973, per-task 0.972–0.974), original scenes | `ae_plan_s*/report.json` → `rows` | Table B3 |
| X40 | flat 650,000–900,000 = flat Unlock run + flat DoorKey run, separate networks, seeds 42–44 | [K7–K9] PR-II ledger | §4.9, Table C1 |
| X41 | recogniser data: 500 collection layouts per task, 125000–125499; test layouts 210000–210099, so disjoint | `runs/v2/gru/plan2_replay_full_s*/stage3/{calibrated.json,gru_seq20_splits.json}`; execution report §3 | §3.4 |
| X42 | 486/500 layouts 54000–54499 are disjoint from the box-skill selection range 53000–53499 | U3, U9; W1a spec-3 summary | §4.1 |
| X10 | stopping/held-out sets 50 each; fresh sets 100 (growth) or 500 (UnlockPickup) | M3, G2, U3 | §3.5 |

## Disagreements and qualifications found (for Emir)

1. **Flat seed 43 reached 81/100 on UnlockPickup in the sequential run** (T7, stage 3, not accepted),
   while the standalone flat runs score 0/50 (U2). Not a contradiction (different start weights, layout
   set and score), but an outside reader will see both; the retention paragraph must say that seed 43
   kept Unlock *because* its new task gave reward (T14), and the reuse paragraph keeps "0 of 50" tied to
   the standalone runs.
2. **Flat seed 43's DoorKey 68 was never accepted** (T8, budget-limited at 1.5M). The one-page story's
   "drops DoorKey from 68 to 0" is correct but needs this clause next to it.
3. **AE "Unlock held out AUC 0.06–0.18" is the per-task AE only**; the shared AE gives 0.53 (N2). Both
   fail; the report names both.
4. **Recognition 96–100 %** holds in both sources (K1 all-at-once training, K2 after sequential
   addition with replay). The report quotes K2 for the system claim and K1 for the method.
5. **Title page source:** names are not in `content.py`; they are on the PR-I/PR-II docx cover that
   `build_docx.py` copies. Same content, different file than the brief says.
6. **"pickup_box held-out 41/50" vs the 485/488 hand-over figure**: the second is a selection figure
   (U9); both appear only with that clause.
