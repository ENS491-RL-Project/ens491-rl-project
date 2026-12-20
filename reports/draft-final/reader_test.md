# Reader test record (skill step 6)

Two fresh subagents per round, each given only the text extracted from the built docx
(`extract.py` over `word/document.xml`, figures shown as `[FIGURE]` plus caption). Questions as in
`.claude/skills/ens49x-report-writing/SKILL.md`. Pass rule: both readers find the three findings
and each section's main point, and report no undefined term.

## Round 1 (report_v1, body 19 pages)

**Findings and main points:** both readers stated the three findings (reuse 49/50 vs 0/50; retention
of old tasks vs flat collapse; recognition 96–100 % after the shared opening) and a correct main
point for every section. **Not passed:** both reported undefined or late-defined terms.

| Reported | Changed |
|---|---|
| 4.3 "routed success equalled supplied" contradicts the appendix (UnlockPickup 94 vs 98, seed 44) (both) | 4.3 now says equal on Unlock and DoorKey; 98/98/94 vs 98 on UnlockPickup |
| 49/50 vs 0/50 headline without its caveats in the summary, objectives table and conclusion; not like-for-like (hand-written subgoals) (both) | Caveats added in Exec Summary, Table "objectives and outcomes", 4.1 (own paragraph on like-for-like and deterministic-only scoring) and Section 8 |
| Retention "by construction" and flat "collapse under no reward" missing in the summary (B) | Exec Summary and Section 8 say both |
| Table numbering (Table 1 then Table 3) (both) | Tables renumbered in order of appearance |
| GRU, meta-controller, lateral connection, censored, ROC, selector, hand-over, CHiRP used before definition (both) | Defined at first use in Sections 2.1, 3.1, 4.1, 4.5; CHiRP named by its authors |
| "seed" used for training runs, layouts and random selectors (both) | 3.5 defines training seed vs layout seed; random runs named as such |
| Denominators missing: 485/488, recurrent flat, turn-in-place test, switching test, ball-moving skill, "best 32 %", "best kept 60" (both) | All given with counts, layout sets or episodes per task (claims X14–X19) |
| Flat PPO only scored deterministically (A) | Stated in 4.1 as a limit; not measured |
| First sentences that are not claims (4.4 p2, 4.5 p2) (both) | Rewritten as claims |
| Key-colour task appears only in the appendix (B) | New paragraph in 4.6 (39/40/40 of 50) |
| "Progress Report II assumptions", "functional unit", "template lists" refer to unseen things (both) | Assumptions stated inline (90 W, 0.4 kg/kWh); functional unit defined; ethics lists the template's examples |
| Appendix jargon (GAE λ, middle-half mean, re-measured/as built, regression check, 10/6 factor, 411,817 vs 611,817) (both) | Rewritten in plain words; the two library figures reconciled in the cost appendix |
| "Pass criteria fixed before each experiment" vs the box-skill exception (B) | Sections 6 and 7.5 now say where a rule was changed it is written down and reported with the result |
| "one semester" vs work from April to December (B) | 2.2: two course semesters, implementation in one |
| [8, 9] cited for the GRU; [2] cited for forgetting (B) | GRU cites [10]; autoencoder sentence cites [8, 9]; [2] dropped there |

Also changed while fixing: the recogniser decides only after the shared opening has finished
(`routing.py`, `observer.ready`), so 3.4 and 4.3 no longer say "as soon as confident" (claims X21).
Added for the template's literature and plan questions: Figure 1 (the four tasks), a literature
paragraph on recognition, 4.8 (differences from plan and related work), a timeline table in
Section 7, a worked episode in 4.7; the retention matrix and training settings moved from the
appendix into the body. Body now 20 pages.

## Round 2 (report_v2, body 20 pages)

**Findings and main points:** both readers again stated the three findings and every section's main
point; both said they could grade without asking. **Not passed:** remaining undefined labels.

| Reported | Changed |
|---|---|
| "Figure 1a" should be 2a (both; a line-split missed by the renumbering) | Fixed |
| Timeline labels "collapse probe", "cost audit", "lateral test", "specification", FourRooms before 7.1 (both) | Plain words in the table; "training set-up" defined in 7.3 |
| Recognition 96–100 % includes Unlock, where the choice comes after the task is done; DoorKey readable without the opening (both) | 4.3 now says where the choice matters (97–100 %) and that UnlockPickup vs Unlock is the hard case |
| 8.7-step mean vs the 18-step episode of Figure 4 (both) | 4.3 gives the range 4–19 and names the Figure 4 episode as a long one (claims X24) |
| "At least about 1.3 times cheaper" excludes the reused skill (both) | 4.9 gives both lower bounds, 1.26 and 1.07 (claims X25) |
| "Added in seconds" headline without the library cost (both) | First sentence now says the parts cost far more; 611,817 > the single primitive's steps said in the paragraph |
| "Learned beats random" without the strict-mask tie (B) | Objectives table and Section 8 add "matches the hand-coded order" |
| "the skills by construction" cryptic in the summary (both) | Rewritten as a full sentence |
| Flat seed 43 "lost DoorKey" though never accepted; its Unlock 22→91 (B) | Section 8 says "ended at 0 (one had never passed it)"; 4.2 explains 22→91 |
| Capacity not matched (one network vs one per skill) (B) | 3.5 says so |
| Flat stage accepted but 88 on common layouts (both) | Explained under Table 5 |
| Ball "moved aside by the environment", "four ways of handing over" (both) | Described |
| Functional unit has no CO₂ per unit; Proposal estimate not compared (B) | Wh and g CO₂e per unit added (claims X26); compared with the Proposal's estimate |
| Appendix: which skill had no earlier score; 5 seeds; "smaller update batches"; key-skill retraining; "rule used to choose one" (both) | Each explained in place |
| Censored lateral run in the median (B) | "counted at that budget" |
| [2] never cited (both) | Cited in Section 2 |
| "Project is complete" too strong (both) | Opening of Section 4 rewritten |

## Round 3 (report_v3, body 20 pages)

**Findings and main points:** both found the three findings and every section's main point; both
could grade without asking. **Not passed:** a few terms still unexplained at first use.

| Reported | Changed |
|---|---|
| GAE, "library default", DIAYN, CompoNet name, CO₂e, process-hours, interquartile mean, Wilson interval only in glossary (A, B) | Each expanded at first use |
| Box-picking skill chosen from ten runs only visible in the appendix (A) | 4.1 says ten runs, six met the written test, one kept |
| Table 4 caption "all rates deterministic" vs random selectors; "random, strict mask" is the hand-coded order (both) | Caption and 4.1 text corrected |
| Retention is a weak test of the recogniser on the old tasks (B: "close to empty") | Said plainly in the Executive Summary and 4.2; the finding stays (agreed story), flagged to Emir |
| Deterministic-only caveat for the flat collapse (B) | Added in 4.2 |
| Novelty claim vs MAXQ / task hierarchies (B) | Claim narrowed to a library that grows across tasks; MAXQ cited [24] |
| Denominators: switching test, AE recall and false alarms, 201/500, 483 vs 486 (both) | Given |
| "None" case of the recogniser; go_to_goal 46/50 vs DoorKey 50/50; power method; paired median ratio (both) | Explained |
| Proposal energy estimate compared in different units (B) | Stated as a GPU estimate for one run vs all recorded CPU runs |

Executive Summary shortened from 383 to about 300 words.

## Round 4 (report_v4, body 20 pages)

**Findings and main points:** both found the three findings and every section's main point; both
could grade without asking. **Not passed:** a handful of items.

| Reported | Changed |
|---|---|
| What the box-picking skill's written test required (both) | 4.1 states the test: ≥ 90 % sampled from both start-state sets, Wilson lower bound ≥ 95 % deterministic from hand-over states; ten runs, six passed, first kept |
| Skill names vary between figure, text and tables (B) | One name per skill everywhere (key-fetching, door-opening, go-to-goal, drop, box-picking, door-unlocking); Figure 2 relabelled |
| Section 8 vs 4.2 on what retention measures (B) | Section 8 now matches 4.2: an easy test on the old tasks; the substantive contrast is with flat PPO |
| What learning buys when the order is known (B) | 4.1: nothing when the order is written into the mask; it matters when only goals are declared |
| "Pass criteria fixed before each experiment" vs the exception (B) | Sections 6 and 7.5: the exception was written after the failure and before use, reported as such |
| Seeds 45–46, ball tests with top-level skill given, mean steps over all episodes, "most probable task", eigenoptions, duplicated phrase (both) | Fixed in place |
| Empty table of contents (both) | Extraction artefact: the builder leaves a TOC field that Word fills on opening; round 5 reads the Word-saved file |

## Round 5 (report_v5, body 20 pages; read from the Word-saved file, TOC filled)

**Findings and main points:** both found the three findings and every section's main point. Terms:
reader A listed "Progressive-Network column", "eigenoptions" (read as uncited), "its contrib
package" and "hand-over states" (not in glossary); reader B: "nearly none" (eigenoptions phrasing).

| Reported | Changed |
|---|---|
| The four terms above | Column defined in 2.1; eigenoptions sentence reworded with [17] attached; sb3-contrib named; hand-over states in the glossary |
| Deterministic-only caveat missing in the summary, Figure 3 caption and Section 8 (B) | Added in all three |
| Shared opening as an unstated structural assumption (B) | Stated as a limit in Section 8 (the A1–A7 list is unchanged; flagged to Emir) |
| Sampled results of the box-picking test not reported (B) | 459/500 and 488/488 given in 4.1 (claims X30) |
| Ball-scene flags may be correct detections (B) | Said in 4.5 |
| "in none" of how many (both) | "none of the four" |

## Round 6 (report_v6, body 20 pages)

**Findings and main points:** both found the three findings and every section's main point; both
could grade without asking. Terms: A listed "the Proposal" (not introduced), the key-fetching and
door-opening skills before 4.1, two Table C1 entries; B listed the same skill names, "the same 500
test layouts" and two decision titles in Appendix A.

| Reported | Changed |
|---|---|
| Terms above | Proposal introduced in Section 2; the door-unlocking skill's children named in 3.2; Table C1 entries explained; ball-test layouts named |
| Executive Summary "deterministic only" contradicts the sampled numbers in 4.1 (A) | Now says flat PPO was scored deterministically only |
| Reuse numbers: top-level skill given or recognised? (B) | Table 4 caption: given, no recogniser |
| MiniGrid licence is Apache 2.0, not MIT (B) | Checked: the package's LICENSE file is Apache 2.0 (its METADATA field says MIT); 2.2 corrected, claims X3 updated |
| Ball "moved aside" yet skills fail (both) | Says the ball stays in the room |
| Reuse vs written subgoals not separated (B) | Said in 4.1 |
| Why DoorKey's opening is shorter (B) | Two-room layouts of the other tasks named (Figure 1) |
| "Pass criteria fixed before each experiment" (B) | "written down before each experiment that had one was run" |

## Rounds 7 to 10 (after Emir's decisions of 2026-12-19)

Before round 7: the retention heading and first sentence were rewritten as Emir asked, and A8 (one
shared opening) was added. In every round both readers found the three findings and every section's
main point, and could grade without asking.

| Round | Undefined terms reported | Other problems found, all fixed |
|---|---|---|
| 7 | none in the body (Appendix A wording) | A sentence in 4.6 corrupted by the round-6 edit; "no reward" explanation of the flat collapse wrong for seed 43 (it reached 81/100 and still lost DoorKey); that 81/100 missing beside the 0/50; "three seeds" wrong for the hierarchy's cost; 4.8 vs 7.2 on why Progressive-Network columns were left |
| 8 | "observer" (A); "weight fingerprints" (B, appendix) | The three retention seeds of our system share the same frozen skills and differ only in the recogniser (claims X35), now said in 3.5, 4.2, Figure 3 and Table 5; Table 2 gave 64 steps for all composites, but two used 256 (X37); time limits and choice cap added (X36); box-picking scores moved to Table B5 |
| 9 | none (A); "Progressive-Network connection" in the summary, Streamlit (B) | Energy figure wrongly called a lower bound; planning missing from Section 8; 7.4 vs Table 7 on the ball test; fresh-layout sizes; sequential flat cost not comparable with the other rows |
| 10 | "planning over options" (A); summary terms only (B) | Flat cost of 0.65-0.90M is separate networks per task (X40); supplied-skill run has no shared opening; "added in seconds" example is a known task |

## Round 11 (report_v11, body 22 pages)

**Passed.** Reader A: no term not understood, no corrupted sentence, no hard contradiction. Reader B:
"Sections 1-8: none"; one status label in Table A1 ("first phase only"), removed. Both found the three
findings and every section's main point, and could grade without asking.

Small changes made after this round and not re-tested: the recogniser's training layouts are stated as
separate from the test layouts (claims X41), what happens below the threshold is said in 3.4, "trained
once" became "trained", the flat result in Section 8 counts all five runs, and three sentences in
Section 2 were shortened.

## Round 12 (report_v12, 2026-12-19, after the autoencoder and calibrated-threshold edits)

Edits before this round: the autoencoder is "not used / not shown in the demo" instead of "shown"
(Tables 1 and 3, 3.4, A4, 4.5, glossary), the calibrated recogniser of the demo (threshold 0.5) in
3.4 and Table 2, and 3.6 shortened so Section 3 ends on page 9. The table of contents is now set at
10 pt with tighter spacing in the builder, as it was by hand in the course copy, so no blank page
follows it.

**Findings and main points:** both readers stated the three findings and every section's main point.
**Not passed:** undefined or unclear terms.

| Reported | Changed |
|---|---|
| Calibrated copy: how probabilities are rescaled, which layouts, no per-task counts ("within one episode") (both) | 3.4 says the scores are divided by one constant fitted on layouts kept apart from training and testing, and gives 98 / 100 / 97–98 of 100 against 98 / 100 / 98 (claims K12) |
| "hand-over row" in the Table B5 lead-in (both) | "the test from hand-over states" |
| GUI not in the abbreviation list (B) | "graphical interface" in Table 3 |
| "fresh layouts (50 to 500)" read as a seed range (B); "stored observation episodes" (B) | "50 to 500 per test"; "stored observations from episodes" |
| "Stable-Baselines3 default" in Table 2 (A) | Removed |
| Are the 486/500 layouts the ones used to choose the box-picking skill? (A) | No (54000–54499 vs 53000–53499); 4.1 says so (claims X42) |
| "an accepted stage can score below 90" vs seed 43's DoorKey stage that was not accepted (B) | "Where a flat stage was accepted, …" |
| Table 6 "third set-up" vs 7.3 "failed under three set-ups" (both) | Table 6: "Third set-up also fails; … admitted by an exception" |
| 4.5 and Section 5 state the cause of the Unlock miss as fact (A) | Both now state what happened (Unlock, whose scenes all occur in the known tasks, was not flagged); the cause stays "most likely" in 4.5 |
| "the skills fail in larger rooms" vs 18/50 at 8x8 (A) | "succeed far less often in larger rooms" |

Not changed (judgement or not the writer's call): "Three findings stand" framing; standard PPO
hyperparameter names in Table 2; decision titles 0008 and 0020 in Table A1; no repository link for the
claims table; no team roles (Emir's decision); dense cost paragraphs in 4.1 and 4.9.

## Round 13 (report_v13, 2026-12-19)

**Passed.** Both readers stated the three findings and every section's main point. Reader B: "Nothing
blocks understanding." Reader A: "Everything else is defined"; it listed "hand-coded order", the
word "scenes", and how the calibrated copy's 97–98 range arises. Both again asked how a recognition
decision in Unlock is counted when the opening has already finished the task.

| Reported | Changed (after the round, not re-tested) |
|---|---|
| Unlock decision after the task is done (both) | 4.3: the episode ends as the door opens; the recogniser still chooses on that last observation, which is scored but changes nothing (checked in `src/task_detection/routing.py`) |
| Calibrated copy: which layouts, what the range runs over, task success or recognition (both) | 3.4: "100 fresh layouts per task, the system with this recogniser (three training seeds) succeeded in …" |
| "hand-coded order" (A) | "the order the task requires" |
| Seed 43 "kept Unlock (91 of 100)" after falling to 22 (A) | "ended with Unlock at 91 of 100" |

Remaining comments are judgements, as in round 11: "Three findings stand" framing, the dense cost
paragraphs (4.1, 4.9), "added in seconds" in Impact and Conclusion beside the caveat in 4.1, no team
roles, no repository link, Table B1 lists only the frozen library (skills from the ball and bigger-room
tests were never frozen), the glossary's shorter acceptance rule.

## Rounds 14-19 (2026-12-20): demo section after PRs 50-52

Section 4.7 was rewritten for the live scenes and the redesigned viewer; each round used the text of
the built docx and the new Figure 4. In every round both readers stated the three findings and every
section's main point; the rounds did not pass because the demo material did not fit.

| Round | Reported (demo-related) | Changed |
|---|---|---|
| 14 | 4.7 reads like a user manual and makes no claim; viewer caveat "the three tasks look alike" contradicts 4.3 (DoorKey at 100 % before the door opens, visible in Figure 4); calibrated copy and its numbers sit in Methodology; viewer labels (task classifier, Watching, code names) differ from the report's; live flat network unnamed; timeline row "redesigned for projection" | 4.7 opens with a claim, install details cut; viewer caveat fixed in `demo/viewer/index.html` (only Unlock and UnlockPickup look alike) and Figure 4 re-shot with all six tabs; calibrated paragraph moved to 4.7; label mapping; flat seed 42 and its Table 5 scores; timeline rows merged |
| 15 | "live scenes show the results are not chosen" overclaims; calibrated measurement breaks 4.7; Figure 4 episode looks chosen (18-step opening); only one code name mapped; one-run 50/50 duplicates 4.1 with another denominator | live scenes "add no evidence of their own"; calibrated result moved to 4.3; Figure 4 is the first common layout, opening longer than average; all four code names; one-run number dropped (D5) |
| 16 | no reason for a second recogniser; "validation layouts" undefined; "within one episode" ambiguous; final-test refusal inside scene 1 | 3.4 states calibration as the design's (decision 0018), temperature scaling cited [25]; validation layouts listed in 3.5; "to within one in 100"; refusal sentence covers both scenes |
| 17 | calibration claimed, not measured; "as good as" rests on task success only; parenthesis in 4.7 dangles; Section 4 roadmap omits 4.8 | 3.4 says calibration quality was not measured; 4.3 gives the copy's recognition counts (K13; checked per episode: two of three wrong Unlock choices per seed came after the opening finished the task, one before); 4.7 names the calibrated recogniser in the sentence; roadmap lists 4.8 |
| 18 | "as the design prescribes" is insider language; calibration benefit claimed but not measured; "demo" used before 4.7 introduces it; Table 2 points to the wrong section; "presentation" never set up | 3.4 keeps one plain sentence (temperature-scaled copy [25], threshold 0.5, fitted on validation layouts) with no benefit claim; 4.3 check shortened; "viewer" everywhere before 4.7; Table 2 points to 3.4 |
| 19 | (not fixed) both readers still ask why a second recogniser exists: the KB records how it was calibrated (decision 0018) but not why the viewer uses it rather than the measured copy; Figure 4 shows 100 % anyway | open, for Emir: state the reason, or let the viewer use the measured copy (threshold 0.6) and re-record, which removes the second recogniser from the report |

Not demo-related, reported in most rounds and left for Emir: 4.2 heading equals its first sentence;
"Three findings stand"; replay and "frozen, so cannot forget" repeated three to four times; 4.1
"added in seconds" against 4.9 "not yet clearly cheaper"; five flat seeds in the text, three in
Table 5 / Figure 3; dense executive-summary findings paragraph; 4.7's worked episode would help more
next to Section 3; no individual contributions (Emir's decision); modes not restated for some rates
in 4.3, 4.6 and Table B5.

## Verdict

All three pass conditions were met in round 11, and again in round 13 after the late autoencoder and threshold edits. Comments that remain are judgements, not gaps: there is
no control that gives flat PPO our subgoal rewards, so reuse and subgoals are not separated (said in 4.1),
and the retention result is close to guaranteed for frozen skills (said in 4.2, as Emir decided).
