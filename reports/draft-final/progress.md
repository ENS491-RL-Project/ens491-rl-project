# Draft Final Report: progress

Branch `report/draft-final` (from `main` @ `bb240b9`). Brief: Phase 1 ledger, Phase 2 outline (STOP),
Phase 3 draft/test/build (STOP), Phase 4 demo wording (separate branch, only on Emir's go).
Target: finished during Sunday 2026-12-20.

| Phase | State | File |
|---|---|---|
| 1 Ledger | done 2026-12-19 | `claims.md` |
| 2 Section map | done; Emir agreed 2026-12-19 (Fig. 1 redrawn without notation; no team roles; licences from package files) | `outline.md` |
| 3 Draft | done: reader test passed in round 11, re-run after the autoencoder/threshold edits and passed in round 13 (2026-12-19); 30 pages, body pp. 3-23; PR 45 open | `docx_source/` (copy of the PR-II pipeline), `figures/` |
| 4 Demo wording | done: PR 46 open | branch `demo/wording` |

## Sections drafted
- Figures 1–4 (`figures/make_figures.py`): 1 tasks (frames from `demo/viewer/data.js`), 2 system, 3 retention,
  4 viewer = headless-Edge screenshot of the fixed viewer `..\demo_handoff\index.html` (SHA-256 verified,
  enters the repo with PR 46) with the repo's `data.js`, scene 1, DoorKey, t = 14.
- All sections, appendix, references; Figure 1 (tasks) added; reverse outline in `reverse_outline.md`;
  reader test in `reader_test.md`.
- Built docx and PDF: `ENS 491/Reports/4-Draft Final Report/ENS_492_DRAFT_FINAL_REPORT.docx` and `.pdf`
  (outside the repo, like PR-II). Build: `python docx_source/build_docx.py <PR-I docx> <out.docx> figures`,
  then open in Word to fill the table of contents.

## Next step

Emir's decisions of 2026-12-19 are all done (retention heading, A8, reader test passed in round 11,
Phase 4 in PR 46, docx and PDF copied to the course folder). Waiting for Emir: review, upload the
draft, merge PR 45 and PR 46. If he edits the docx in Word, diff his copy before the next build.

## Open [EMIR: ...] items
None.

## Decisions taken while drafting
- Section 7 has no team roles; one neutral sentence on the team (Emir, 2026-12-19).
- Licences (2.2) read from the `ens491` env's package LICENSE files (claims X3); MiniGrid's METADATA says MIT but its LICENSE file is Apache 2.0.
