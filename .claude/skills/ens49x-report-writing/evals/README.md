# Evals for ens49x-report-writing

Each run rewrites old report text under the skill, then puts the old and new version in front of two
fresh readers who see nothing else. Re-run after any substantial change to `SKILL.md`.

## Procedure

1. Pick report sections not used in `references/pr2-before-after.md`.
2. A fresh subagent reads `SKILL.md` and its references, rewrites the sections using only facts in the
   source report, and reports which rules were hard to apply, missing, or in conflict.
3. Two more fresh subagents, playing an engineering professor who knows basic ML and nothing about the
   project, read only the two versions, labelled X and Y in opposite order. Each answers the six
   reader-test questions of `SKILL.md` for each version, picks the version they would rather grade and
   rates both 1–10.
4. Fold the rewriter's and readers' findings into `SKILL.md`; record the run below.

## 2026-12-19: Progress Report II §2.3.4 (choice task) and §2.3.8 (lateral connections)

Files: `2026-12-19/before_pr2_2.3.4_2.3.8.txt` (544 words), `2026-12-19/after_skill_v1.md` (940 words).

| Reader | Prefers | Before | After |
|---|---|---|---|
| 1 (after = Y) | after | 4/10 | 8/10 |
| 2 (after = X) | after | 4/10 | 8/10 |

Both readers: the rewrite's first sentences carry the argument on their own; the original's do not;
the extra length is mostly definitions they needed. Both readers also found, in **both** versions, that:

- the untested explanation ("the cause lies in the task") read as a finding;
- the 72 % first-key rate and 43/50 had no mode, the supervised accuracies no test set;
- accepted runs scoring below 90 % on another seed set looked like a contradiction;
- the statistical test behind p = 0.469 was not named; Progressive Networks had no citation.

The rewriter reported conflicts between the number rules (ranges, modes not in the source, where
totals go), no rule for defining terms the source never defined, citing earlier reports or naming
tests. All were folded into `SKILL.md` the same day ("Numbers", "Claims and caveats", "Terms").
Not yet re-run against the revised skill.
