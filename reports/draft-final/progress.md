# Draft Final Report: progress

Branch `report/draft-final` (from `main` @ `bb240b9`). Brief: Phase 1 ledger, Phase 2 outline (STOP),
Phase 3 draft/test/build (STOP), Phase 4 demo wording (separate branch, only on Emir's go).
Target: finished during Sunday 2026-12-20.

| Phase | State | File |
|---|---|---|
| 1 Ledger | done 2026-12-19 | `claims.md` |
| 2 Section map | done; Emir agreed 2026-12-19 (Fig. 1 redrawn without notation; no team roles; licences from package files) | `outline.md` |
| 3 Draft | done 2026-12-19: drafted, six reader-test rounds, built; body 21 pages (pp. 4–24); PR open, waiting for Emir | `docx_source/` (copy of the PR-II pipeline), `figures/` |
| 4 Demo wording | not started (needs Emir's go after Phase 3) | — |

## Sections drafted
- Figures 1–4 (`figures/make_figures.py`): 1 tasks (frames from `demo/viewer/data.js`), 2 system, 3 retention,
  4 viewer = headless-Edge screenshot of the fixed viewer `..\demo_handoff\index.html` (SHA-256 verified,
  not yet in the repo: Phase 4) with the repo's `data.js`, scene 1, DoorKey, t = 14.
- All sections, appendix, references; Figure 1 (tasks) added; reverse outline in `reverse_outline.md`;
  reader test in `reader_test.md`.
- Built docx and PDF: `ENS 491/Reports/4-Draft Final Report/ENS_492_DRAFT_FINAL_REPORT.docx` and `.pdf`
  (outside the repo, like PR-II). Build: `python docx_source/build_docx.py <PR-I docx> <out.docx> figures`,
  then open in Word to fill the table of contents.

## Next step

Decisions by Emir, 2026-12-19 (after PR 45 was opened). Do them in this order:

1. **Retention stays one of the three findings, with an honest heading and first sentence:**
   "Adding tasks does not break the earlier ones end to end." In the same paragraph: skills cannot
   forget by construction; of the two old tasks, Unlock is finished by the opening skill before
   recognition and DoorKey is easy to recognise; the flat comparison is what makes the result
   informative. (Section 4.2 heading and first paragraph; check the Executive Summary, Table 3 and
   Section 8 match.)
2. **Add A8 to the assumptions list (Section 3.6):** "Every known task starts with the same opening
   skill." Keep it as a limit in Section 8 as well.
3. **Rebuild the docx** (`docx_source/build_docx.py`, then open in Word to fill the TOC; check page count).
4. **One more reader-test round** (two fresh readers, text extracted from the built docx only) for the
   round-6 fixes and items 1–2; repeat until no undefined term is reported. Record in `reader_test.md`.
5. **Phase 4 before the draft is uploaded** (separate branch `demo/wording`, own PR): verify the SHA of
   `..\demo_handoff\index.html`, copy it to `demo/viewer/index.html`, update
   `docs/plans/2026-12-19_demo_viewer.md` as in the brief, so Figure 4 matches the viewer in the repo.
6. **Update PR 45** (description: reader-test result, decisions above), copy the final docx/PDF to
   `ENS 491/Reports/4-Draft Final Report/`, report to Emir in Turkish, and stop.

## Open [EMIR: ...] items
None in the text. Two framing questions for Emir in `reader_test.md` (Verdict).

## Decisions taken while drafting
- Section 7 has no team roles; one neutral sentence on the team (Emir, 2026-12-19).
- Licences (2.2) read from the `ens491` env's package LICENSE files (claims X3); MiniGrid's METADATA says MIT but its LICENSE file is Apache 2.0.
