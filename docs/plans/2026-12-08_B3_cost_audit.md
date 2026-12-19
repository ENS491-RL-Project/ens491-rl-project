# B3 — accounting audit for the overnight follow-up

Measure W4(b) physical interactions using the stage reports. Each completed stage accounts for physical training, stopping evaluations and all four post-stage development evaluations. The same four post-stage evaluations are counted once. Cumulative cost for a stage includes the preceding training and their evaluations. Time-to-success is censored when a stage fails to stabilize. Missing stages and missing interaction counters remain unknown. The first W4(b) stage supplies the from-scratch flat Unlock measurements.

The archived DoorKey own-cost pilot was reproduced byte-for-byte with `python -m scripts.summarize_cost_ledger runs/v2/growth_cost_manifest.json --output <scratch>`. Its three-seed average of physical costs was 51,255 for composite-first and 624,627 for primitive-first. The integer-tail IQM implementation trims no samples at n=3, so these are also the reported IQMs. The prior frozen library is additional to the composite-first own cost. These arms did not compare flat sequential costs.

Historical reports without physical counts cannot establish an exact amortization comparison. Keep five planned flat seeds and the three hierarchy pilot seeds visible, label differences in termination semantics and use the hierarchy pilot only as an own-cost comparison. There is no validated BlockedUnlockPickup hierarchy arm to include.

Regenerate the flat stage and cumulative table with `python -m scripts.summarize_w4b_costs --output <path>`. The report emits bootstrap intervals only for complete five-seed groups and identifies capped costs as lower bounds.

[Archived DoorKey own costs](../../runs/v2/growth_own_costs.json)

## B3 — Flat PPO kümülatif fiziksel etkileşim maliyeti

| Aşama | STABLE | IQM | Bootstrap %95 aralık | Yorum |
|---|---:|---:|---:|---|
| Unlock | 5/5 | 644,467 | 591,992–697,217 | Ölçülen maliyet |
| DoorKey | 4/5 | 1,018,764 | 788,445–2,138,934 | Bütçe alt sınırı |
| UnlockPickup | 0/5 | 4,597,484 | 4,367,165–5,641,232 | Bütçe alt sınırı |
| BlockedUnlockPickup | 0/5 | 8,608,204 | 8,377,885–9,351,344 | Bütçe alt sınırı |

Toplam, PPO eğitimi, durdurma değerlendirmesi ve dört görevli aşama değerlendirmelerini içerir.
Hiyerarşi tarafında mevcut üç-seed DoorKey own-cost kaydı farklı kapsamda. Eşlenmiş beş-seed müfredat maliyet karşılaştırması bu veriden çıkarılamıyor.

All 20 stage rows were matched to unique archived training attempts. The stage
count and both physical training and stopping evaluation counters were checked
against each finalized archive.

[Flat cost summary](../../runs/v2/b3_w4b_cost_summary.json) · [Attempt provenance](../../runs/v2/b3_w4b_attempt_audit.json)

## B3 — Limited hierarchy comparison from earlier measurements (no retraining)

The hierarchy arm was not rerun with physical counters. The figures below are the earlier measured env-step costs
(source: `docs/kb/open-questions.md` "Does reuse pay?", `runs/v2/h7_amortisation.json`, the
[W1b-1 summary](2026-11-15_W1b-1_summary.md)); they are not on the same accounting as the W4(b) ledger above.

| Stage | Hierarchy (earlier measurement) | Flat PPO, W4(b) cumulative IQM | Flat PPO, earlier runs |
|---|---|---|---|
| Unlock | not separated in the earlier records | 644,467 (measured) | 650,000–900,000 through DoorKey |
| DoorKey (cumulative) | 561,756–570,536 (`n_steps` 64 re-measurement); 773,955 as built | 1,018,764 (lower bound, 1/5 censored) | 650,000–900,000 |
| UnlockPickup | about 2.38M per run (2.79M with the reused `unlock_door`); held-out 49/50 | 4,597,484 (lower bound, 0/5 STABLE) | 3,000,320 per run, 0/50 (censored) |
| BlockedUnlockPickup | no hierarchy arm (W2 closed negative) | 8,608,204 (lower bound, 0/5 STABLE) | not run |

What this supports: on UnlockPickup the hierarchy reached a frozen, held-out 49/50 solution at a measured cost of
roughly 2.4–2.8M env steps, while flat PPO stayed unsolved after 3M (and after 4.6M cumulative in the sequential
run). Through DoorKey the two are in the same range (hierarchy 0.56–0.77M, flat 0.65–1.0M); no reuse advantage is
shown there.

What it does not support:
- A matched five-seed amortization curve. Hierarchy costs are one build (earlier seeds, three-seed pilots), not five
  seeds trained under the `a6e62b6` termination semantics.
- A like-for-like total. W4(b) cumulative cost includes the four-task evaluation after every stage; the hierarchy
  figures are training plus stopping evaluations only. The W4(b) numbers are therefore upper-biased for comparison.
- Any claim about BlockedUnlockPickup.
- The flat UnlockPickup number is a budget lower bound, so the ratio is at least ~1.3× (3.0M / 2.38M, per run, on
  the earlier flat runs), not an estimate of the true gap.

Retraining the hierarchy arm (`unlock_door`, `solve_doorkey`, `unlock_pickup`, seeds 45–46, with physical
counters) would close the first two gaps; it is not done and would be done only if Emir asks.
