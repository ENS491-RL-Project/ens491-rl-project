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
