# Progress Report II: before and after

Paragraphs from the submitted Progress Report II (15 November 2026), rewritten under the rules in
`SKILL.md`. The "after" versions use only facts stated somewhere in Progress Report II, never stronger
than it states them. Numbers are as of that report; do not copy them into a new report without checking
the current claims table.

The lesson of every example: **clearer is not stronger.** Removing jargon and nesting must not remove
a caveat that changes what a number means.

---

## 1. The finding is buried in a parenthesis (§1.3, current state)

**Before**

> Eleven skills are frozen, among them composites for three of the four curriculum tasks: Unlock,
> DoorKey and UnlockPickup. DoorKey and UnlockPickup both reuse the Unlock composite untouched;
> UnlockPickup, on which flat PPO scored 0 of 50, has a frozen composite (one result, Section 2.3.7; its
> pickup_box child was frozen under an accepted exception to the stabilisation rule). The fourth task,
> BlockedUnlockPickup, has not been run.

**After**

> By mid-November the agent had a frozen skill hierarchy for three of the four tasks: Unlock, DoorKey
> and UnlockPickup. The central result is reuse. The skill that unlocks a door was learned once, on
> Unlock, and runs unchanged inside both DoorKey and UnlockPickup. On UnlockPickup a flat PPO agent
> succeeded in none of 50 test episodes; one of the hierarchy's skills for this task was admitted under a
> documented exception to our acceptance rule (Section 2.3.7). The fourth task, BlockedUnlockPickup,
> had not been attempted yet.

**What changed:** the reuse finding leads; the exception stays as one clause because it qualifies the
UnlockPickup claim, and its detail moves to the results section where the reader has the context.

---

## 2. Private vocabulary (§2.3.6, handoff diagnostic)

**Before**

> Handoff diagnostic (evaluation only): on the failing seeds, removing the dropped key from the grid
> raises sampled handoff success from 0.880 to 0.985, while doubling the timeout raises it only to 0.921.
> By the reading rule fixed in advance this is reading Key: the policy is affected by the key it has just
> dropped, in a start state its training rarely produced (how rarely was not measured). These are
> counterfactuals, not results for the skill.

**After**

> Why did the box skill fail when its parent handed over control? On the four training seeds that
> failed, we tested two explanations by changing the test, not the skill. Removing the key the agent had
> just dropped raised its success from 88 % to 98 %; doubling its time limit raised it only to 92 %
> (sampled actions in all cases). The dropped key, a situation its training had rarely produced, is
> therefore the likely cause. These modified tests explain the failure; they are not scores of the skill.

**What changed:** the question comes first; "handoff", "reading Key" and "the reading rule" are replaced
by what they mean. Kept: which seeds, the sampled mode, and that the counterfactuals are not scores.

---

## 3. A result told through its procedure (§2.3.7, UnlockPickup)

**Before** (shortened)

> The UnlockPickup experiment (W1b-1 in the project plan) asked whether the UnlockPickup composite,
> with children unlock_door, drop_held and pickup_box, reaches STABLE under decision 0004 unchanged
> when every node acts deterministically. One specification-3 model (training seed 45) was frozen as
> the child under decision 0014 (freezing without live stabilisation), an accepted exception to the
> stabilisation rule: […] The composite was then trained on three seeds. It scored 49/50 held-out and
> 486/500 on 500 fresh environment seeds (0.972, Wilson 95 % 0.954-0.983), argmax. Flat PPO scored
> 0/50 on the same 50 held-out seeds after 3,000,320 steps per run, censored.

**After**

> On UnlockPickup the hierarchy succeeded in 49 of 50 test episodes, where flat PPO, stopped after three
> million training steps, succeeded in none (both deterministic). The result rests on reuse: the
> door-unlocking skill learned on Unlock runs inside it without retraining; the drop and box skills and
> the top-level selector are new.
>
> The selector itself adds speed, not success. When only the next skill in the task's fixed order may be
> chosen, a random selector also succeeds in 49 of 50. When any unfinished skill may be chosen, random
> choice needs about 140 steps per episode on 500 new episodes, against about 31 for the learned
> selector.
>
> One qualification applies. The box skill never passed our acceptance test during training and was
> admitted under a documented exception. Its 485 of 488 successes from the states this parent hands it
> were measured on the same episodes used to select it, so they justify the choice but are not an
> independent score.

**What changed:** answer first; experiment code, decision numbers and seed numbers removed (they go to
the appendix). Kept, each in its own short paragraph: what the selector does not add, and why the
exception's number is not an independent score. Note the wording rule: "succeeded in" with the measured
count, never "solves" or "works".

---

## 4. A rule cited by number (§2.1, detailed design)

**Before**

> Every composite has a cap on its own selections, so a parent cannot re-select a failing child forever
> (decision 0009, a selection cap per composite). A node becomes STABLE under decision 0004 (the
> stabilisation rule) and is then frozen […]

**After**

> Each time a composite runs, it may make only a fixed number of choices of its own, so it cannot keep
> retrying a child that fails. A skill is accepted when it succeeds in at least 90 % of 50 test episodes
> in two evaluations in a row, with a statistical lower bound of at least 80 %; it is then frozen and never
> trained again.

**What changed:** the rule is stated, not referenced. The decision table in the appendix records which
decision introduced it.

---

## 5. A table that should be prose (§1.3, Table 1)

Table 1 had five columns (part, measurable form, refuted if, today, proposal objective), with whole
sentences in four of them; in the PDF the rows no longer lined up. One message per table: if the point
is "which parts of the claim have evidence", a three-column table does it.

**After**

| Claim | Evidence so far | Status |
|---|---|---|
| The agent builds new skills from learned ones without a human choosing the parts | Composites exist for three tasks, but we chose their children | Not yet shown |
| Built skills are reused by later tasks | Unlock skill reused unchanged in DoorKey and UnlockPickup | Shown on two tasks |
| Retention of earlier tasks | Frozen skills cannot change; the whole-system test with task recognition not run | Not yet measured |

The refutation criteria move to Methodology, in prose, one sentence per claim.
