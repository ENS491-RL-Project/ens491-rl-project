# ENS 491-492 Draft Final / Final Report template

Source: `ENS 491/Reports/4-Draft Final Report/Draft Final Template.doc` (the Final template in
`5-Final Report/` has the same sections). Section titles must stay unchanged. The main body (without
title page, appendix and references) is 20–25 pages, and the template asks to "write clearly and
concisely". The supervisor may add requirements. Title page fields: Project Title, Group Members,
Supervisor(s), Date.

Page budgets below are our plan, not the template's (except Methodology).

| # | Title | What the template asks | Budget |
|---|---|---|---|
| 1 | EXECUTIVE SUMMARY | About 250 words: the problem, the project and how it addressed it, the methods, the most important findings and conclusions. **No literature review, no citations.** | 1 |
| 2 | PROBLEM STATEMENT | The original problem, motivation, goals compared with the literature (what was done before). | 3–4 |
| 2.1 | Objectives/Tasks | Objectives and the intended result of each. | (in 2) |
| 2.2 | Realistic Constraints | Economic, environmental, health-safety and other constraints and how they were handled; standards or codes the project had to meet. | (in 2) |
| 3 | METHODOLOGY | Methods and techniques in detail (modelling, simulation, experiments). **2–5 pages.** | 4–5 |
| 4 | RESULTS & DISCUSSION | Results in detail: how far the objectives were met; how they differed; is the project completed; contribution to the state of the art; **estimated carbon footprint per functional unit vs conventional alternatives; economic feasibility (cost, supply chain, circularity: reuse, resource efficiency).** | 8–10 |
| 5 | IMPACT | Scientific, technological, socio-economic impact; innovative and commercial aspects; **Freedom-to-Use issues**; environmental and sustainability impact; contribution to circularity. | 1–2 |
| 6 | ETHICAL ISSUES | Legal/ethical aspects; examples include products implicitly using patent-protected designs, toxic materials, under-design for profit, covert surveillance, health effects. Keep the section even if there are none, and say so. | 0.5 |
| 7 | PROJECT MANAGEMENT | Initial and final plans; how and why the plan changed; what we learned about managing the project. | 2 |
| 8 | CONCLUSION AND FUTURE WORK | Main findings; limitations; next steps; how the solution could improve in sustainability, cost and real-world use. | 1–2 |
| 9 | APPENDIX | If necessary, additional material such as source code, CAD drawings, proofs of results. Our use: decision table, detailed result tables, cost arithmetic, glossary. | — |
| 10 | REFERENCES | All references, one consistent style. | — |

## Notes for this project

- Section 2's "goals compared with the literature" is where the gap goes (continual RL protects old
  knowledge; hierarchical RL composes skills within one task; we combine growing library + reusable
  compositions + label-free task recognition). Keep it to the gap, not a survey.
- Section 3 explains the design (skill nodes, execution stack, training of primitives and composites,
  stabilisation rule, task recognition) in plain words with one architecture figure. Hyperparameters go
  to a table or the appendix.
- Section 4 is organised by claim (compose, reuse, retention, recognition), each opening with its
  answer, then the comparison with flat PPO, then what did not work. Sustainability and cost answers
  required by the template close the section.
- Section 7 is where the v1 → v2 redesign, the plan changes and the timetable belong, told once.
- Decision numbers, experiment codes and commit hashes appear only in the appendix.
