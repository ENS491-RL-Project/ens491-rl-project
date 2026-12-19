# Gece çalışma raporu — Claude Code ve Codex

7 Aralık 2026, 00.59–02.34, İstanbul saati.

## Doğrulanmış sonuçlar

| İş | Sonuç |
|---|---|
| W8, eski görevler | Arşivlenmiş geliştirme matrisinde **9/9** satır geçti. En kötü doğru kök − GRU farkı **0 puan**. Yeni seed’lerde kalibre son model Unlock ve DoorKey’de aynı sonucu verdi. |
| 0020, `get_key` | Üç seed STABLE. Medyan **160 bin** adım, eşik **225 bin**. Held-out **44/50, 50/50, 50/50**. Her seed için **48/50** ölçütü karşılanmadı. Altı hata seed 42’de Unlock’ta. |
| W2 | Mevcut donmuş kütüphane için negatif kapanış. En iyi H5 **162/500** ve üç maker seed’inde 0,90 koşulu sağlanmadı. |
| B3 | Eski üç-seed DoorKey own-cost özeti birebir üretildi. Tam müfredat maliyet karşılaştırması için eşlenmiş hiyerarşi seed’leri, mevcut kütüphanenin fiziksel ön eğitim maliyeti ve Blocked hiyerarşi kolu eksik. |
| Testler | Başlangıçta 359, W4(b) ekleriyle 361 test geçti. İzole regresyon 11/11. 11 donmuş ağırlık ve metadata çifti başlangıçla aynı hash’i verdi. |

## W4(b) — Beş eğitim seed’i

| Seed | Aşama | STABLE | Öğrenme adımı | Unlock | DoorKey | UnlockPickup | Blocked |
|---|---|---|---:|---:|---:|---:|---:|
| 42 | Unlock | Evet | 400,000 | 88 | 0 | 0 | 0 |
| 42 | DoorKey | Evet | 100,000 | 82 | 100 | 0 | 0 |
| 42 | UnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 42 | BlockedUnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 43 | Unlock | Evet | 450,000 | 96 | 0 | 0 | 0 |
| 43 | DoorKey | Hayır | 1,501,184 | 22 | 68 | 0 | 0 |
| 43 | UnlockPickup | Hayır | 3,000,320 | 91 | 0 | 81 | 0 |
| 43 | BlockedUnlockPickup | Hayır | 3,000,320 | 56 | 0 | 64 | 74 |
| 44 | Unlock | Evet | 400,000 | 96 | 0 | 0 | 0 |
| 44 | DoorKey | Evet | 100,000 | 75 | 96 | 0 | 0 |
| 44 | UnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 44 | BlockedUnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 45 | Unlock | Evet | 500,000 | 98 | 0 | 0 | 0 |
| 45 | DoorKey | Evet | 400,000 | 45 | 99 | 0 | 0 |
| 45 | UnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 45 | BlockedUnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 46 | Unlock | Evet | 500,000 | 100 | 0 | 0 | 0 |
| 46 | DoorKey | Evet | 150,000 | 86 | 96 | 0 | 0 |
| 46 | UnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |
| 46 | BlockedUnlockPickup | Hayır | 3,000,320 | 0 | 0 | 0 | 0 |

Başarı sütunları ortak geliştirme haritalarında 100 bölümdeki başarı sayısıdır.

### Tahminler ve gözlenen sonuçlar

- Unlock 5/5 STABLE, kendi aşamasında başarı 88–100/100.
- DoorKey 4/5 STABLE, kendi aşamasında başarı 68–100/100.
- UnlockPickup 0/5 STABLE, kendi aşamasında başarı 0–81/100.
- BlockedUnlockPickup 0/5 STABLE, kendi aşamasında başarı 0–74/100.
- DoorKey tarihsel sıfırdan medyanı 350,000 adım. Bu sınırın altında STABLE olan seed’ler 42, 44, 46. Tarihsel koşular farklı sonlanma semantiği kullandı.
- UnlockPickup aşamasından sonra en az 20 puan unutma 4/5 seed’de görüldü. Seed’ler 42, 44, 45, 46. Ölçüt yalnızca kendi aşamasında STABLE olmuş görevleri kapsar.
- PPO son rollout’u tamamladığı için nominal bütçeyi geçen 11 aşamada azami fark 1,184 adım. Fiziksel toplamda gerçekleşen adımlar kullanıldı.

## B3 — Flat PPO kümülatif fiziksel etkileşim maliyeti

| Aşama | STABLE | IQM | Bootstrap %95 aralık | Yorum |
|---|---:|---:|---:|---|
| Unlock | 5/5 | 644,467 | 591,992–697,217 | Ölçülen maliyet |
| DoorKey | 4/5 | 1,018,764 | 788,445–2,138,934 | Bütçe alt sınırı |
| UnlockPickup | 0/5 | 4,597,484 | 4,367,165–5,641,232 | Bütçe alt sınırı |
| BlockedUnlockPickup | 0/5 | 8,608,204 | 8,377,885–9,351,344 | Bütçe alt sınırı |

Toplam, PPO eğitimi, durdurma değerlendirmesi ve dört görevli aşama değerlendirmelerini içerir.
Hiyerarşi tarafında mevcut üç-seed DoorKey own-cost kaydı farklı kapsamda. Eşlenmiş beş-seed müfredat maliyet karşılaştırması bu veriden çıkarılamıyor.

## İş bölümü ve yerel kayıt

Claude Code W4(b) kodunu ve eğitim kuyruğunu hazırladı, W2 kapanışını yazdı.
Codex W8 ölçümlerini ve yeni doğrulamayı çalıştırdı, 0020 pilotunu yürüttü, B3
maliyet kayıtlarını doğruladı ve KB satırlarını güncelledi. İki ajan, ortak koordinasyon
dosyasına sonuç ve sonraki adımlarını yazdı.

W4(b) uygulaması `80d14e0` ve `839a3e4`, sonuçları `db6a408` ve `a47c63e`,
W2 kapanışı `0a3837e`,
W8 `6b070d2`, `1f83749` ve `3e309e8`, 0020 ve KB `7b46fdc`, W2 payda düzeltmesi `79bd4dd`.
Kararlar Proposed. Rezerv final seed’lerinde değerlendirme yapılmadı.
Yerel commit’ler gönderilmedi.

Sabah kararı isteyen işler push/PR ve eski yerel çıktıların arşivlenmesi.
0017 ve 0020 için kanıtlar karar dosyalarına eklendi. Yeni W2 eğitimi ve v1 geçişi yapılmadı.

[W8](2026-12-08_W8_summary.md) · [W4(b)](2026-12-08_W4b_sequential_finetune_plan.md) ·
[0020](2026-12-08_0020_get_key_retrain_plan.md) · [B3](2026-12-08_B3_cost_audit.md) ·
[W2](2026-12-08_W2_closeout.md)
