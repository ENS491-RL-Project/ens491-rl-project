# Draft Final Report: section map

Template: `.claude/skills/ens49x-report-writing/references/template.md` (titles unchanged).
Numbers: `reports/draft-final/claims.md` (IDs in brackets, ledger only; never in the text).
Body budget: about 22 pages (template 20–25). Every main section starts on a new page.

## One-page story (agreed, not redrafted)

Problem → what we built → three findings (reuse, retention, recognition) → tested and dropped (PN
lateral) / partial (autoencoder) / measured limits (ball, bigger rooms) → limits. Full text in the
Phase 3 brief; every section below serves it.

## Terms defined once in Section 3 (used everywhere after)

skill (primitive / composite), frozen, acceptance rule, deterministic vs sampled, mask (goal-only;
strict), the shared opening (common observer), recogniser (GRU), development layouts vs final test
set. Results sections add at most two or three terms each, defined at first use, all in the glossary.

---

## Title page

Copied from the PR-II cover by the builder (title, five members with IDs and e-mails, supervisor),
"Draft Final Report", date 20 December 2026. [Z1, Z2]

## 1 EXECUTIVE SUMMARY (1 page, about 250 words, written last)

**Job:** the one-page story in one paragraph per item, no citations, no literature.
Problem; what we built; the three findings with one number each (49/50 vs 0/50; old tasks kept at
their earlier rates vs flat collapse; 96–100 % recognition after the shared opening); one sentence
on what did not hold (lateral, autoencoder, ball, bigger rooms); one on the limits (hand-declared
structure, replay in the recogniser, development layouts only).

## 2 PROBLEM STATEMENT (3–3.5 pages)

**Job:** the gap in one page, then what we set out to do and under which constraints.

- Opening, no subsection title: an agent meeting tasks one after another should keep what it learned,
  reuse it, and know which task it faces. Continual RL protects old knowledge but does not compose it
  (EWC, Progressive Networks, replay); hierarchical RL composes skills (options, option-critic), usually
  inside one task. Recent work that freezes and recombines (CompoNet, HOP, CHiRP) in two or three
  sentences. Our combination: a growing library of frozen skills, compositions that are themselves
  reusable, and task recognition without labels. (1 page; citations as in PR-II.)
- Why MiniGrid: small, fast, key-door-box tasks share sub-skills, so reuse is measurable. One sentence
  on each of the three tasks (Unlock, DoorKey, UnlockPickup) and on BlockedUnlockPickup. (0.5 page)

### 2.1 Objectives/Tasks (1 page)

- One paragraph: the scope was reduced at the December supervisor meeting to a working, demonstrable
  system; the objectives below are the Proposal's, mapped onto that final shape (detail in Section 4
  and Section 7).
- **Table 1. The Proposal's objectives and their final form.** Columns: Proposal objective | Final
  form. (O1–O5 as in the brief; outcome column lives in Section 4's Table 3 so the reader meets
  results only once.)

### 2.2 Realistic Constraints (0.75 page)

- Compute: one laptop CPU per member, no GPU; the networks are small (147→64→64), so CPU suffices
  [R5, M6]. Time: one semester, five people. Economic: no budget; open-source software only.
- Environmental/health-safety: software only; energy small (estimate in Section 4).
- Standards: none applicable beyond open-source licences (MiniGrid, Gymnasium, Stable-Baselines3:
  Apache 2.0 / MIT) [EMIR: confirm licences are worth naming; I will check each package's licence
  file before writing].

## 3 METHODOLOGY (4.5–5 pages)

**Job:** explain the system so that Section 4 needs no further definitions. Plain words, one figure.

- **Figure 1. The system** (new, redrawn; replaces PR-II Fig. 1, which uses notation and decision
  numbers). Left: an episode starts; the shared opening runs; the recogniser reads the observation
  stream and picks a top-level skill. Middle: the skill graph of the three tasks (11 frozen skills,
  `unlock_door` with two parents). Right: the active stack at one moment (DoorKey → unlock door → get
  key → action). Times New Roman, built by a script under `reports/draft-final/figures/`.

Subsections:
- **3.1 Skills and the acceptance rule** — a skill = policy + start condition + goal + time limit;
  primitive (outputs an action) vs composite (outputs which skill to run); reward from the skill's own
  goal [M4]; PPO [M7]; acceptance rule [M1, M3] stated in words; freezing = weights never change again,
  forward pass still runs. Deterministic vs sampled defined here; every rate in the report is
  deterministic unless it says otherwise.
- **3.2 Higher skills choose among frozen lower skills** — composite = one decision per complete
  child run [M7]; masked PPO; goal-only mask vs strict mask [M9, M10]; selection cap [M8]; any earlier
  frozen skill at any level can be a child (graph, not tree).
- **3.3 Running a hierarchy: the active stack** — top-down termination check every step; a child keeps
  control until its goal, its time limit or an ancestor ends; depth is not fixed.
- **3.4 Recognising the task** — the shared opening (frozen `unlock_door` runs on every task) [K4];
  the GRU reads the last 20 observations and commits to a top-level skill at the first confident
  prediction [K10]; after each new task it is retrained with stored data of all earlier tasks (replay)
  [K8]. The autoencoder computes a novelty score but triggers nothing (A4).
- **3.5 Training order and evaluation** — tasks added in the order Unlock → DoorKey → UnlockPickup;
  stopping layouts, held-out layouts, fresh layouts, the common 100 layouts for retention; a reserved
  final test set that no number in this draft uses (opened once for the Final Report). Hyperparameters
  → Appendix table.
- **3.6 Simplifying assumptions** — the A1–A7 list, one sentence of why each (literature cited for A1:
  option-critic, eigenoptions, skill chaining, DIAYN; A7 says the Proposal excluded replay).

## 4 RESULTS & DISCUSSION (9–10 pages)

**Job:** answer how far each objective was met, finding first, then evidence, then the caveat that
changes what the number means (same paragraph).

- Opening: **Table 3. Objectives and outcomes** (Proposal objective | Final form | Outcome, as in the
  brief). One paragraph on how to read the rest: three findings, then what was dropped, partial, and
  where the system stops.

### 4.1 Frozen skills are reused unchanged in new tasks (2 pages)
- Answer: the door-unlocking skill, learned on Unlock, runs unchanged inside DoorKey and UnlockPickup
  [U10]. UnlockPickup: 49/50 vs flat PPO 0/50, flat censored at its 3M-step budget [U1, U2]; caveats
  in the same paragraph: the three selector seeds act identically (one result) [U7]; `pickup_box`
  admitted under an exception, its hand-over rate is a selection figure [U9]. DoorKey at depth 3, 50/50
  [U12].
- **The learned choice matters, under the default mask** — 486/500 at 31 steps vs random choice among
  available skills 359–375/500 at 139–148 [U3, U4]; under the strict mask random ties it (49/50) [U5].
  Both masks named. Terms introduced: "available skill", "strict mask" (defined in 3.2, recalled).
- **Adding a declared task is cheap when its parts exist** — DoorKey composite on four frozen
  children: accepted in 8.8–14.2 s, 33,741–46,945 own steps, 100/100 fresh, vs 172–279 s and
  300,000–480,000 steps when a new primitive is trained instead [G1–G3, G5]; library cost excluded,
  said in the sentence.
- **Table 4. Reuse results** (task | hierarchy | flat PPO | layouts, all deterministic).

### 4.2 Old tasks keep their success rate when a task is added (2 pages)
- Answer: on the same 100 layouts per task, the full system (recognition included) keeps Unlock at
  98 and DoorKey at 100 at every stage, all three seeds [T1, T2, T4]; flat PPO trained on the same
  sequence drops to 0 on every earlier task in 2 of 3 seeds, the third keeps Unlock (91) and drops
  DoorKey from 68 (never accepted) to 0 [T5, T6, T8].
- Caveats in the same paragraph: skills cannot forget by construction, so what is measured is the
  system, recognition included [T15]; in Unlock the shared opening finishes the task before
  recognition [T16].
- **Why the flat network loses its old tasks** — collapse while training on a task it does not get
  reward from: reproduced 4/4 from the accepted DoorKey weights; a 10× smaller learning rate did not
  prevent it [T13, T14]. Seed 43's UnlockPickup 81 explained here [T7]. This is not a tuned
  continual-learning baseline (said here and in Section 8).
- **Figure 2. Retention** — success per 100 layouts, per stage, routed hierarchy vs sequential flat
  PPO, three seeds (small multiples: Unlock, DoorKey). Built from T1, T2, T5, T6.

### 4.3 The recogniser identifies the known task after a shared opening (1.25 pages)
- Answer: 96–100 % correct after three tasks added in sequence [K2], and routed success equals
  supplied-root success within 0.01 [K7, T4].
- Caveat (same paragraph): only after the shared opening (about 9–15 steps) [K3]; in Unlock it already
  finishes the task [T16]; the recogniser is retrained with replay [K8].
- Why the opening is needed: turning in place alone gives 0–41 % on Unlock and UnlockPickup [K5].
- Limit: in-episode switching not handled (0.47–0.57) [K9].

### 4.4 What we tested and dropped: the Progressive-Network lateral connection (0.5 page)
- A lateral connection from a frozen skill gave no measurable speed-up (median 178,176 vs 190,464
  steps; Wilcoxon p = 0.47), with power stated [P1–P3]. Consequence: the final design does without it.
  Progressive Networks cited.

### 4.5 Partial result: the autoencoder flags new-looking tasks only (0.75 page)
- Answer: AUC 0.99 when DoorKey is held out, but 0.06–0.18 (per-task AE; shared 0.53) with 6 %
  recall when Unlock is held out, whose scenes are contained in the known tasks [N1, N2, N6]; failed
  the pre-set criterion over all cases [N4]; therefore triggers nothing (A4). Ball scenes raise false
  alarms [N5]. AUC defined in one clause.

### 4.6 Where the system stops (1 page)
- **A ball in front of the door** — frozen skills trained without a ball fail with one
  (UnlockPickup 132/500 with the ball moved aside vs 483/500 without it); three repair attempts missed
  the pre-set bar [B1–B3]; flat PPO 0/50 on this task [B4].
- **Bigger rooms** — the same DoorKey skill: 6x6 50/50, 8x8 18/50, 16x16 3/50; failures mostly in
  navigation and key-finding skills; cause not separated [S1–S3].

### 4.7 The demo (0.5 page)
- **Figure 3. One frame of the recorded-run viewer** (screenshot: grid, recogniser probabilities,
  active stack). Four scenes in one sentence each; opens by double-click [D1].

### 4.8 Cost, carbon footprint and economic feasibility (0.75 page)
- Cost per new task in environment steps: UnlockPickup at least about 1.3× cheaper than flat, a lower
  bound; through DoorKey no advantage [C1–C3, C6]. The recipe was cheap to repeat but expensive to find
  (28.5M steps) [C5].
- Carbon: energy was not measured; estimate labelled as such: ≈ 36 recorded process-hours × assumed
  90 W ≈ 3.3 kWh ≈ 1.3 kg CO₂e at 0.4 kg/kWh [E3, E4]; per functional unit (adding one task): reuse
  lowers compute only where shown (E5). Economic: open-source, CPU only, no supply chain; circularity =
  reuse of trained skills.

## 5 IMPACT (1 page)

**Job:** what the result changes, honestly sized. Scientific: a working example of a frozen skill
library whose compositions are reused across tasks, with system-level retention and recognition
measured together; negative results (lateral, AE) are useful to others. Technological: small CPU
models, modular replacement. Socio-economic/commercial: research prototype, none claimed.
Freedom to use: open-source licences, no blocker found, no patent search carried out. Environmental:
small compute (Section 4.8); reuse is the circular element.

## 6 ETHICAL ISSUES (0.5 page)

**Job:** state there are none of the template's kinds (no personal data, no surveillance, simulated
environment, open-source code); one sentence on honest reporting (negative results kept, test set
reserved).

## 7 PROJECT MANAGEMENT (2 pages)

**Job:** the plan, how it changed and why, told once.
- **7.1 Initial plan** — Proposal / PR-I: Progressive-Network columns + AE + GRU + meta-controller.
- **7.2 The October redesign** — v1 → v2: skills as nodes in a graph, one execution stack; depth-3
  DoorKey frozen within two days [Z3]; why (v1 could not compose to any depth).
- **7.3 The November plan and what it delivered** — reuse on UnlockPickup, `pickup_box` difficulty,
  lateral test, recognition.
- **7.4 The December re-scope** — supervisor meeting: no time left for open RL problems; a working
  demo; growth and discovery to future work [R6].
- **Table 5. Planned vs done** (item | planned in | outcome), at most 8 rows.
- **7.5 What we learned** — fix pass criteria before running; keep a ledger; report negatives.
  Team roles [EMIR: who did what — the repo does not record roles; give one line per member or say to
  omit].

## 8 CONCLUSION AND FUTURE WORK (1.25 pages)

- Findings (three sentences). Limits in one passage: subgoals and structure hand-declared; skills
  retain by construction; recogniser uses replay; one task family, 6x6 rooms; the flat comparison is a
  collapse, not a tuned continual-learning baseline; all numbers from development layouts, the final
  test set opened once for the Final Report.
- Next steps: automatic growth, subgoal/option discovery, in-episode task switching, a fair
  continual-learning baseline, robustness to new objects and bigger rooms, the final test.
- Sustainability/cost/real-world use in two sentences.

## 9 APPENDIX (not counted)

- A. Decision table (number | rule in one line | status) — the only place decision numbers appear.
- B. Detailed result tables: frozen library held-out scores [U15, U16]; mask arms for DoorKey and
  UnlockPickup [U6, U13]; full retention matrix incl. flat seeds 45–46 [T10, T18]; recognition per
  seed [K1, K2]; AE per fold [N1–N3]; scaling failures by skill [S2].
- C. Hyperparameters [M11, K10].
- D. Cost arithmetic and compute hours [C1–C5, E1–E4, G4].
- E. Glossary.

## 10 REFERENCES

PR-II's list, plus option-critic (Bacon et al. 2017), eigenoptions (Machado et al. 2017/2018), skill
chaining (Konidaris & Barto 2009), DIAYN (Eysenbach et al. 2019), Wilson interval (1927), Wilcoxon
(1945). One style (IEEE numeric, as PR-II).

---

## Figures and tables

| # | What | Section | Source |
|---|---|---|---|
| Fig. 1 | System: shared opening + recogniser → skill graph → active stack | 3 | new script in `reports/draft-final/figures/` |
| Fig. 2 | Retention: hierarchy vs flat, per stage, three seeds | 4.2 | T1, T2, T5, T6 |
| Fig. 3 | Viewer screenshot | 4.7 | `demo/viewer/index.html`, scene 1 |
| Table 1 | Objectives → final form | 2.1 | brief |
| Table 2 | Assumptions A1–A7 (or a numbered list) | 3.6 | brief |
| Table 3 | Objectives → outcomes | 4 | brief + ledger |
| Table 4 | Reuse results | 4.1 | U1–U5, U12, G1–G3 |
| Table 5 | Planned vs done | 7 | status.md, 0021 |

## Open items for Emir

1. Upload time on Sunday 2026-12-20.
2. Team roles for Section 7 (or omit).
3. Whether to use the existing PR-II figure style for Fig. 1 (redrawn, no notation) — proposed yes.
4. Ledger qualifications 1–6 at the end of `claims.md` (none contradicts the one-page story).
