---
name: ens49x-report-writing
description: Write or revise ENS 491/492 course reports (Draft Final Report, final report, progress reports) so a reader outside the team, such as the supervisor or grader, can follow them. Use when drafting, restructuring or polishing any section of an ENS 49x report, turning KB results into report prose, or checking a report draft for readability before submission.
---

# ENS 49x report writing

Progress Report II was accurate and still cost an A: the supervisor could not follow it. Every number
was traced, but the text read like the evidence ledger itself (47 decision numbers, 40 section
cross-references, internal terms such as "own hook" and "reading Key" used before they were defined,
and two to four hedges on every finding).
This skill keeps the tracing and changes the writing. **The ledger is for us; the text is for the reader.**

## Reader

Write for an engineering faculty member who knows basic machine learning but has not read our KB,
our decisions or earlier reports. They read once, in order, and grade. If a sentence needs the KB to be
understood, it is not ready.

## Workflow

1. **Ledger first.** Build or extend a claims table (`reports/<report>/claims.md`, as in
   `reports/progress2/claims.md`): one row per number, with its source file and field. Sources are
   `docs/kb/status.md`, `docs/kb/results.md`, `docs/kb/decisions/` and `runs/v2/` result JSONs.
   A number with no row does not enter the report. The ledger never appears in the report body.
2. **One-page story.** Before any section, write in plain words: the problem; what we built; the three
   findings a reader must remember; what did not work; the limits. Every section serves this page.
   Get the user's agreement on it before drafting.
3. **Map to the template.** Use the course template's section titles unchanged
   (`references/template.md`). Give each section its job and a page budget; the body is 20–25 pages.
   Subsection titles are ours: plain words, stating the finding where possible, no notation.
4. **Draft section by section**, results first, Executive Summary last. Apply the rules below.
5. **Reverse outline** each finished section: write its main point, then each paragraph's first
   sentence. Each first sentence must serve the main point; each paragraph's evidence must serve its
   first sentence. Cut or move what does not.
6. **Reader test** (below). Fix, then test again until it passes.
7. **Ledger check.** Every number in the text matches its claims row; sampled and deterministic
   (argmax) values are never mixed.

## Writing rules

**Paragraphs**
- One message per paragraph; the first sentence states it. A reader who reads only first sentences
  should get the argument.
- Finding before method, method before caveat. Lead with what happened, then how we know, then the limit.
- Length: definitions a reader needs may make a passage longer (the test rewrite grew by about 70 %
  and both readers judged it worth it); repetition may not. The opening answer is one sentence and
  the next paragraph does not restate it. Watch the 20–25 page budget section by section.
- A results subsection opens with its answer ("The hierarchy reuses the unlock skill without
  retraining"), not with its history ("Specification 1 was tried in October").

**Terms**
- Define a term in plain words the first time it is used, in the body, not only in the glossary. Take
  the definition from the design (`docs/ENS491_Target_Architecture_v2.md`), the KB or a cited paper,
  not from general knowledge, and note its source in the ledger.
- Prefer plain words to project jargon: "the state in which the parent hands over control", not
  "the handoff" on first use; "the start states it was trained on", not "own hook".
- Aim for two or three new terms per results section, each defined at first use and listed in the
  glossary. Terms the whole report needs (skill, mask, acceptance rule, deterministic/sampled) are
  defined once in Methodology, so results sections do not have to. One name per concept throughout.
- No notation in prose: not "{2,2}", not "STABLE"/"FROZEN" in capitals, not "spec 3". Say "the
  level-2 UnlockPickup skill", "accepted", "frozen".
- Code identifiers (`unlock_door`) only where the reader needs the name again later; otherwise describe
  the skill ("the door-unlocking skill").

**References inside the text**
- No decision numbers in the body. State the rule itself ("each time a composite runs, it may make at
  most N choices of its own"). Decisions go into one appendix table, cited once.
- No experiment codes (W1a, W1b-1, spec 3) in the body. Name what the experiment asked.
- Earlier reports by name ("Progress Report I planned …"), without their section numbers.
- At most one "(Section x.y)" pointer per paragraph, and only when the reader must go there, for
  example to the definition of a term.

**Numbers**
- Only the numbers the paragraph's first sentence needs; the rest go into a table.
- Every success rate of a policy gets its denominator and its mode: "49 of 50 test episodes
  (deterministic)". Never infer a missing mode or denominator (see Claims and caveats). Other rates
  (classifier accuracy, p-values) need no mode. A count derived from a rate (0.78 → 39/50) needs its own
  ledger row.
- Round in prose (97 %), exact in tables (486/500). Per-seed ranges go in tables, unless the range is
  the finding itself; then give it once, in prose or table, not both.
- Totals and cost arithmetic go in one appendix cost table, not in table footnotes.

**Claims and caveats**
- Match the verb to the evidence: "measured", "suggests", "we did not find". Never stronger than the
  ledger supports.
- Interpretive words ("weak", "likely", "far from") come from the ledger or the KB result, not from the
  writer.
- An explanation that no experiment tested is written as one ("the most likely cause is …, which the
  redesign will test"), never as a finding.
- Statistics: name the test and what it compared; look it up in the experiment's plan or result file
  and ask the user if it is not recorded. Write power as "would have detected …", never in the form of
  a success rate.
- If a mode or denominator is missing from the ledger, look it up in the result file before writing;
  if it was never recorded, say so in the text.
- When two numbers would look contradictory to an outsider (an accepted skill scoring below 90 % on
  another seed set), explain the difference in one sentence next to them.
- Named methods from the literature (PPO, Progressive Networks, Wilson interval) are cited at first use.
- Negative and null results stay in the report, stated as plainly as positive ones.
- Do not wrap each finding in qualifiers. Give the finding cleanly, then its caveat in its own sentence
  or short paragraph. Collect general caveats in one limitations passage per section or in Section 8.
- **Exception:** a caveat that changes what a number means (not blind, a selection figure, censored at
  the budget, admitted under an exception, one result not three) stays in the same paragraph as the
  number. Clearer must never become stronger.

**Tables and figures**
- One message per table, stated in the caption's first sentence. If a table needs five text columns,
  it should be prose or a figure.
- Every table and figure is referenced and explained in the text before it appears.
- Captions: at most two sentences. Reading instructions belong in the text.
- Results are told in prose. Nested procedure bullets (step 1 … step 6) go to the appendix if kept at all.

**Sentences**
- Active voice, concrete subject ("We froze the skill", "The agent picks up the key").
- Cut needless words; prefer positive statements ("failed" over "did not succeed").

## Project wording rules (from earlier report rounds)

- Never "solved" or "works" for `pickup_box` or UnlockPickup; never sampled and argmax rates in one
  column or comparison.
- No "the hierarchy learns faster" and no "no forgetting" headline; say "retention".
- No patent search or person-hours: this is research, not a commercial product. The template's
  Freedom-to-Use and patent questions are still answered, in one or two sentences (open-source
  licences, no blocker found, no search carried out).
- Times New Roman throughout, figures included; code identifiers in monospace; each main section on
  a new page; a glossary at the end.

## Reader test

Run two independent fresh subagents. Give each **only the text extracted from the built docx or
PDF** (so layout breakage shows), never the repo, the KB or the one-page story. Ask:
1. Summarise the project's problem, method and three main findings in five sentences.
2. Read only the first sentence of each paragraph: what is the argument?
3. Name every term, abbreviation or reference you could not understand from the text alone.
4. For each section, what is its main point? Where did you lose the thread?
5. List each rate whose denominator or mode (sampled or deterministic) was unclear.
6. Which claims seem stronger than the evidence shown? Where was a caveat needed to read a number?

The draft passes when both readers find the three findings of the one-page story and each section's
main point, and no undefined term is reported. Record what the test found and what was changed.

To test a single section while drafting, the extracted text may be markdown. To check that a rewrite
is better, give each reader the old and new version as "X" and "Y", in opposite order for the two
readers, and ask which they would rather grade (as in `evals/README.md`).

## Before/after examples

`references/pr2-before-after.md` holds paragraphs from Progress Report II rewritten under these rules.
Read it before the first section of a session.

## Done means

All template sections are present with unchanged titles; the body is 20–25 pages; every number has a
claims row; the reader test passed; the user has seen the result. The docx is built with the existing
pipeline (`reports/progress2/docx_source/`), and the user's own Word edits are diffed in, not overwritten.

---
*Credits: paragraph, reverse-outline and claim–evidence rules adapted from master-cai/research-paper-writing-skills
(MIT); reader test after the reader-testing stage of anthropics/skills `doc-coauthoring` (idea only, text not
reused); evidence-strength and negative-result rules from K-Dense-AI/claude-scientific-writer `scientific-writing`
(MIT); sentence rules from Strunk, The Elements of Style (public domain, via obra/the-elements-of-style). All
rewritten for ENS 49x and this project.*
