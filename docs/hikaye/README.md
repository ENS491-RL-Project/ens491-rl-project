# Projenin hikâyesi

Bu belge bizim için: beş kişilik takım, Şubat 2026'dan 19 Aralık 2026'ya kadar ne yaptığımızı bir oturuşta anlasın ve sonra da hatırlasın diye. Not verilecek bir rapor değil. Resmî kayıt İngilizce bilgi tabanında ([`docs/kb/`](../kb/README.md)) duruyor. Takıldığın kelime olursa [Sözlük](#9-sözlük) sonda. Basılı/PDF hali: [`hikaye.pdf`](hikaye.pdf) (kaynağı [`hikaye.tex`](hikaye.tex), `xelatex hikaye.tex` ile iki kez derlenir).

**İçindekiler:** [1 Tek paragraf](#1-tek-paragrafta-proje) · [2 Büyük resim](#2-büyük-resim) · [3 Zaman çizelgesi](#3-zaman-çizelgesi) · [4 Kavram kavram](#4-kavram-kavram-planladıklarımız-ve-ne-oldukları) · [5 Bir bölüm adım adım](#5-bugünkü-sistem-bir-bölümde-nasıl-çalışır) · [6 Çalışmayanlar](#6-neler-çalışmadı-ve-ne-öğrendik) · [7 Nasıl çalıştık](#7-nasıl-çalıştık) · [8 Sırada ne var](#8-sırada-ne-var) · [9 Sözlük](#9-sözlük) · [10 Nereye bakmalı](#10-nereye-bakmalı)

---

## 1. Tek paragrafta proje

Öğrendiğini unutmayan, eski becerilerini yeni işlerde yapı taşı olarak kullanan ve önündeki işin hangisi olduğunu kendisi anlayan bir ajan istedik. Bugün elimizde dondurulmuş 11 beceriden oluşan bir kütüphane var (sekizi bu üç görevde kullanılıyor, üçü bir yan deneyden kaldı); üst beceriler alttakileri sırayla çağırarak üç görevi (Unlock, DoorKey, UnlockPickup) yürütüyor. Bölüm başında görevin adını ajana söylemiyoruz; bir tanıyıcı ağ, 100 bölümün 96–100'ünde doğru görevi buluyor. Yeni görev eklenince eski görevlerin başarısı düşmedi; aynı sırayla eğitilen tek bir düz ağ ise her denemede eski görevlerden en az birini kaybetti. Ama alt hedefleri ve hangi becerinin hangisini kullanacağını biz elle yazdık; odaya top girince ya da oda büyüyünce sistem tökezliyor ve son sınav (final testi) henüz yapılmadı.

Oyun alanımız **MiniGrid**: küçük kareli odalar. Ajan (kırmızı üçgen) haritanın tamamını değil, önündeki 7×7 karelik alanı görür.

![Dört görevin başlangıç kareleri](../../reports/draft-final/figures/fig0_tasks.png)

*Dört görev. Unlock: anahtarı al, kapıyı aç. DoorKey: sonra yeşil kareye yürü. UnlockPickup: kapıyı aç, öbür odadaki kutuyu al. BlockedUnlockPickup: aynısı, ama kapının önünde bir top var. Açık gri alan ajanın gördüğü yer. İlk üçü sistemin bildiği görevler; dördüncüsünde takıldık.*

---

## 2. Büyük resim

```mermaid
flowchart TD
    A["Bölüm başlar<br/>(görevin adı söylenmez)"] --> B["Ortak açılış:<br/>unlock_door becerisi çalışır<br/>(anahtarı al, kapıyı aç)"]
    B -- "son 20 gözlem" --> C["Tanıyıcı (GRU):<br/>bu hangi görev?"]
    C --> E["Unlock ise<br/>unlock_door<br/>(çoğu zaman açılış işi zaten bitirmiştir)"]
    C --> F["DoorKey ise<br/>solve_doorkey"]
    C --> G["UnlockPickup ise<br/>unlock_pickup"]
    E --> H["Dondurulmuş alt beceriler<br/>sırayla çalışır"]
    F --> H
    G --> H
    H --> I["Hareketler:<br/>dön, ilerle, al, bırak, aç"]

    subgraph K["Kütüphane nasıl büyür (bölüm dışında, eğitim zamanı)"]
        N["Yeni görevi<br/>elle tanımlarız"] --> O["Eksik beceriler<br/>eğitilir"] --> P["Sınavı geçen<br/>dondurulur"] --> Q["Kütüphaneye girer,<br/>GRU yeniden eğitilir"]
    end
    Q -. "yeni beceri, sonraki görevlerde<br/>alt beceri olarak seçilebilir" .-> H
```

**Resmi okuyalım.** Bir tamirci düşün. Kapıyı çalıyor, içeri girene kadar işin ne olduğunu bilmiyor. Önce her evde yaptığı şeyi yapar: kapıyı açar. Bu sırada etrafa bakar (tanıyıcı ajanın son 20 karede gördüklerini okur) ve "ha, bu şu iş" der. Sonra o işin ustabaşını çağırır. İş Unlock ise, kapıyı açmak işin kendisidir; ustabaşı çağrıldığında genellikle iş çoktan bitmiştir. Ustabaşı kendi eliyle iş yapmaz; elindeki işçilerden sıradakini seçer. İşçi işini bitirince söz yine ustabaşına döner.

Ayrı duran kutu ise atölye. Yeni bir iş çıkınca eksik işçiyi yetiştiririz. Sınavdan geçerse laminatlarız (bir daha kimse üstüne yazamaz) ve rafa koyarız.

---

## 3. Zaman çizelgesi

```mermaid
flowchart TD
    A["<b>Şubat – Nisan</b><br/>Literatür, plan<br/>18 Nisan: Proposal"] --> B["<b>Mayıs</b><br/>v1 kodu, Progressive Networks<br/>24 Mayıs: Progress Report I"]
    B --> C["<b>Haziran – Eylül</b><br/>Kod neredeyse durdu"]
    C --> D["<b>Ekim</b><br/>v2: beceri düğümleri, üç katlı DoorKey<br/>pickup_box sınavda takıldı"]
    D --> E["<b>Kasım ortası</b><br/>Bilgi tabanı, UnlockPickup, yan bağlantı deneyi<br/>15 Kasım: Progress Report II"]
    E --> F["<b>Kasım sonu</b><br/>GRU görev seçiyor; AE ve top deneyleri"]
    F --> G["<b>Aralık</b><br/>1 Aralık hoca toplantısı, kapsam küçüldü<br/>Unutma testi, demo izleyicisi, Draft Final"]
```

**Şubat – Nisan: plan.** Progressive Networks'ün (her görev için ayrı ağ) unutmayı çözeceğine inanıyorduk. Üstüne de bu ağları seçen bir "meta-controller" koyacaktık. 18 Nisan'da Proposal'ı yazdık. Hoca 7 Nisan'da kat sayısı sınırsız bir hiyerarşiyi öncelik olarak istemişti. 28 Nisan'da da "önce hiyerarşi, Progressive Networks sonra kolay eklenir" dedi. Biz ise çok katlı hiyerarşiyi "vakit kalırsa" bölümüne koyduk. Bu bize pahalıya patladı.

**Mayıs: v1.** Bütün modüllerin iskeletini yazıp birbirine bağladık: autoencoder, GRU, option'lar, meta-controller, panel. Gerçek eğitim ise yalnızca iki ağ için yapıldı. İlki boş odada hemen öğrendi, ikincisi FourRooms adlı dört odalı görevde hiç oturmadı. Öğrendiğimiz: parçaların birbirine bağlanması, öğrendikleri anlamına gelmiyor.

**Haziran – Eylül: duraklama.** Hiyerarşi Progressive Networks'ü, o da FourRooms'u bekliyordu. Biri tıkanınca hepsi durdu. *(Kaynaklar burada ayrışıyor: karar kaydı "dört ay takıldı", Progress Report II "yaz arası, kod çalışması yok", Draft Final "az ilerleme" diyor.)*

**Ekim: yeniden tasarım (v2).** Tek bir yapı taşında karar kıldık: **beceri**. Her kat aynı parçadan yapılıyor. 1–2 Ekim'de ilk üç katlı hiyerarşi DoorKey'de 50 bölümün 50'sinde hedefe ulaştı. Hemen ardından kutu alma becerisi (`pickup_box`) iki ayrı kurulumla sınavda kaldı. Öğrendiğimiz: tek bir zor parça bütün takvimi yiyebilir. 6 Ekim'de hocayla bir toplantı daha yaptık ama cevaplarını kimse yazmadı: [EMIR: 6 Ekim toplantısında hocanın verdiği cevaplardan hatırlananlar].

**Kasım ortası: deney ve kayıt düzeni.** Bilgi tabanını kurduk ve "tartışarak değil, deneyerek karar ver" kuralını koyduk. `pickup_box` üçüncü kurulumda, açıkça yazılmış bir istisnayla kütüphaneye girdi. Böylece UnlockPickup hiyerarşisi kuruldu. Progressive Networks'ün yan bağlantılarını ölçtük, fayda göremedik. 15 Kasım'da Progress Report II'yi verdik.

**Kasım sonu: yoğun geliştirme.** Tanıyıcı ilk kez gerçekten görev seçmeye başladı. Autoencoder sınavını geçemedi. Odaya top koyunca donmuş becerilerin bozulduğunu gördük ve dört tamir denemesi de tutmadı.

**Aralık: kapsamı küçültme.** 1 Aralık'ta hoca, açık araştırma problemlerini çözecek vakit kalmadığını söyledi ve çalışan, gösterilebilir bir sistem istedi. Otomatik büyümeyi bıraktık. Unutma testini düz ağa karşı yaptık *(commit'ler 7 Aralık, rapor "7–8 Aralık" diyor)*. 19 Aralık'ta kayıtlı bölümleri oynatan demo izleyicisi ve Draft Final Report hazırdı.

---

## 4. Kavram kavram: planladıklarımız ve ne oldukları

İşaretler: ✅ kullanıldı · 🔄 değişerek kullanıldı · 🧪 denendi, bırakıldı · ⏸ kapsam dışı · ❌ yapılmadı

| Kavram | Durum | Tek cümlede | Kaynak |
|---|---|---|---|
| **İlk plandan gelenler** | | | |
| Progressive Networks: kolonlar | 🔄 | Kolonların yerini dondurulmuş beceriler aldı | [0001](../kb/decisions/0001-v1-to-v2-redesign.md), [0003](../kb/decisions/0003-progressive-networks-off-critical-path.md) |
| Yan (lateral) bağlantılar | 🧪 | Ölçtük, hızlandırmadı | [W7](../plans/2026-11-15_W7_summary.md), [0013](../kb/decisions/0013-c2-lateral-source-open-door.md) |
| FourRooms görevi | 🧪 | v1 burada tıkandı, müfredattan çıktı | [PN-4 notları](../../runs/pn4/NOTES.md) |
| Unutma ve dondurma | ✅ | Donan beceri değişmez, dolayısıyla unutmaz | [0006](../kb/decisions/0006-claim-compose-and-reuse.md), [W8](../plans/2026-12-08_W8_summary.md) |
| Autoencoder: "bu yeni mi?" | 🧪 | Yeni görüneni yakalıyor, tanıdık görünen yeniyi kaçırıyor | [0019](../kb/decisions/0019-ae-threshold-and-trigger-gate.md) |
| GRU: "bu hangisi?" | 🔄 | Görevi tanıyor, ama önce kapının açılması gerekiyor | [0018](../kb/decisions/0018-gru-root-selection.md), [deney](../plans/2026-11-29_GRU_top_tasks.md) |
| Görev adını elle vermek | ✅ | Plandaki gibi kullanıldı: önce verdik, sonra kaldırdık | Proposal §3, [0018](../kb/decisions/0018-gru-root-selection.md) |
| Option'lar, "Dynamic Options" | 🔄 | Her beceri bir option; liste elle büyüyor | [v2 §2, §8](../ENS491_Target_Architecture_v2.md) |
| Meta-controller | 🔄 | Ayrı parça olmaktan çıktı, üst becerinin kendisi oldu | [0001](../kb/decisions/0001-v1-to-v2-redesign.md) |
| Task lifecycle manager | 🔄 | İşi üç ayrı parçaya bölündü | [v2 §10](../ENS491_Target_Architecture_v2.md) |
| Option'lar üzerinde planlama | ❌ | "Vakit kalırsa" hedefiydi, kalmadı | Proposal §3.1.4, [status](../kb/status.md) |
| Replay (eski veriyi saklamak) | 🔄 | Proposal dışlamıştı; sadece tanıyıcıda kullandık | [0022](../kb/decisions/0022-recognition-uses-replay.md) |
| Arayüz | 🔄 | Streamlit paneli yerine kayıt izleyicisi | [demo planı](../plans/2026-12-19_demo_viewer.md) |
| **v2 ile gelenler** | | | |
| Beceri düğümü | ✅ | Her şeyin yapı taşı | [0001](../kb/decisions/0001-v1-to-v2-redesign.md) |
| Ağaç değil, DAG | ✅ | Bir beceri birden çok üst beceriye hizmet eder | [0002](../kb/decisions/0002-dag-not-tree.md) |
| Çalışma yığını | ✅ | Kimin kimi çağırdığını tutan liste | [v2 §4](../ENS491_Target_Architecture_v2.md), [0009](../kb/decisions/0009-max-decisions-per-frame.md) |
| Maskeleme | ✅ | Gevşek maske asıl, sıkı maske yalnız kontrol | [W1b-1](../plans/2026-11-15_W1b-1_summary.md) |
| SMDP ve MaskablePPO | ✅ | Ustabaşının bir adımı, bir işçinin tüm işi | [v2 §5.2](../ENS491_Target_Architecture_v2.md), [H-6](../plans/2026-10-02_H6_summary.md) |
| Kabul sınavı | ✅ | 50'de en az 46, iki kez üst üste | [0004](../kb/decisions/0004-stabilisation-rule.md) |
| Eğitim sırası | ✅ | Sabit ve elle | [0005](../kb/decisions/0005-fixed-manual-task-order.md) |
| Çalışma kipi | ✅ | Kararlı kip; zar atma sorusu hâlâ açık | [denetim](../plans/2026-10-02_execution_mode_audit.md), [gözlem](../plans/2026-11-15_system_observation_summary.md) |
| `pickup_box` hikâyesi | 🔄 | Sınavda kaldı, istisnayla alındı | [0011](../kb/decisions/0011-pickup-box-spec-3.md), [0014](../kb/decisions/0014-freeze-without-live-stable.md) |
| Renge bakarak seçim | 🧪 | Doğru renkteki anahtarı seçmek öğrenilemedi | [W3](../plans/2026-11-15_W3_summary.md) |
| Otomatik büyüme | ⏸ | Elle tanımlanan görevle denendi, kendiliğinden olanı bırakıldı | [0007](../kb/decisions/0007-automatic-growth-in-scope.md), [0021](../kb/decisions/0021-mvp-scope.md) |
| Alt hedef keşfi | ⏸ | Hedefleri biz yazıyoruz | [0021](../kb/decisions/0021-mvp-scope.md) |
| Düz PPO kıyasları | ✅ | Hafızasız, hafızalı ve sıralı | [W4a](../plans/2026-11-16_W4a_summary.md), [W4b](../plans/2026-12-08_W4b_sequential_finetune_plan.md) |
| Sınav haritaları (seed setleri) | ✅ | Dört ayrı harita seti; sonuncusu hâlâ kapalı | [0015](../kb/decisions/0015-final-test-set.md) |
| Bilgi tabanı, graphify, iddia tablosu | ✅ | Takımın hafızası | [0008](../kb/decisions/0008-graphify-code-graph.md), [0010](../kb/decisions/0010-decide-empirically.md) |

Aşağıdaki sonuçlar, aksi yazılmadıkça, geliştirme haritalarında ve kararlı kipte ölçüldü. *Geliştirme haritası*: çalışırken baktığımız harita, yani son sınav sorusu değil. *Kararlı kip*: ajan her adımda en olası bulduğu hareketi yapar, zar atmaz. 96–99 gibi aralıklar, aksi yazılmadıkça, aynı deneyin üç ayrı eğitim tekrarından (seed) en düşük ve en yüksek sonuçtur.

### 4.1 İlk plandan gelenler

#### 🔄 Progressive Networks: kolonlar
**Ne demek?** Her yeni göreve ayrı bir ağ (kolon) aç, eskisini dondur. Her ders için yeni bir defter açmak gibi: yeni ders eski defterin üstüne yazılmaz.

**Plan:** Sistemin omurgası buydu. **Ne oldu:** İki kolon eğittik. Boş odadaki kolon 40.000 adımda oturdu (ortalama ödül 0,958). FourRooms'taki 2 milyon adımda oturmadı (ortalama ödül 0,240'ta bitti). Ekim'de kolonların yerine becerileri koyduk. "Ayrı ağ ve dondurma" fikri yaşıyor; yalnız artık görev başına değil, beceri başına.

**Nerede:** `src/continual_learning/`, eski kayıtlar `runs/pn4/`.

#### 🧪 Yan (lateral) bağlantılar
**Ne demek?** Yeni ağın, donmuş eski ağın ara katmanlarını okuyabilmesi. Yeni çırağın eski ustanın not defterine bakması gibi.

**Plan:** Kolonlar arasında bilgi böyle taşınacaktı. **Ne oldu:** `go_to_goal` becerisini üç şekilde onar kez eğittik. Sınavı geçmek için gereken ortanca adım sayısı: bağlantısız 190.464, `open_door`'a bağlı 178.176, hiç eğitilmemiş bir ağa bağlı 184.320. Yani dolu defterle boş defter arasında ölçülebilir fark çıkmadı.

**Neden bıraktık:** Deneyin hassasiyetini de hesapladık: bağlantı gerçekten dörtte bir hızlandırsaydı, bu deney bunu on tekrardan sekizinde fark ederdi. Daha küçük bir etkiyi dışlamıyoruz ve yalnızca bir beceri çiftini denedik.

**Nerede:** `scripts/train_w7_lateral.py`, `runs/v2/w7/`.

#### 🧪 FourRooms görevi
**Ne demek?** Dört odalı, uzun yürüyüşlü bir harita. **Plan:** Boş odadan sonraki ikinci görev. **Ne oldu:** v1 burada tıkandı. Nedenini araştırmak yol haritasında vardı, hiç yapılmadı. Yeni müfredat anahtar–kapı–kutu ailesinden, çünkü bu görevlerin ortak alt işleri var ve yeniden kullanım ölçülebiliyor. *(Geçme eşiğinde kaynaklar çelişiyor: belgeler 0,85, o günkü eğitim kodu 0,75 diyor. Sonucu değiştirmedi; ikisine de uzak kaldık.)*

#### ✅ Unutma ve dondurma
**Ne demek?** Bir ağı yeni işe eğitince eski işi silinebilir: aynı tahtaya yeni dersi yazınca eski ders gider. Buna *catastrophic forgetting* deniyor. Cevabımız laminatlamak: beceri sınavı geçince ağırlıkları kilitlenir. Çalışmaya devam eder, değişmez.

**Plan:** Proposal'ın birinci hedefi. **Ne oldu:** Uygulandı; kolon yerine beceri donduruyoruz.

**Sonuç:** Üç görev sırayla eklendi. Sistemimiz her aşamada Unlock'ta 100'de 98, DoorKey'de 100'de 100 yaptı. Aynı sırayla eğitilen tek düz ağ ise beş denemenin beşinde de DoorKey'de 0'a, dördünde Unlock'ta 0'a indi.

![Görev eklendikçe eski görevlerin başarısı](../../reports/draft-final/figures/fig2_retention.png)

*Sol: Unlock, sağ: DoorKey. Yatay eksen, hangi görev eklendikten sonra ölçtüğümüz; dikey eksen, 100 haritadaki başarı. Mavi düz çizgi biz, turuncu kesik çizgi düz ağ. Üç işaret üç ayrı eğitim denemesi (düz ağın beş denemesinden üçü çizili). DoorKey henüz öğretilmediği için "after Unlock" sütununda DoorKey noktası yok. 43 numaralı düz ağ Unlock'ta 22'ye düşüp sonra 91'e çıktı: UnlockPickup aşamasında ödül bulabilen tek deneme oydu, ama bu sırada DoorKey'i kaybetti. Etiketler rapordan geldiği için İngilizce.*

**Dürüst not:** Donmuş beceri zaten unutamaz, tasarımımız böyle. Burada asıl ölçtüğümüz, tanıyıcı dahil bütün sistemin ayakta kalması.

**Nerede:** `src/skills/node.py`, `runs/v2/w8_w4b_common_map.json`.

#### 🧪 Autoencoder: "bu yeni mi?"
**Ne demek?** Gördüğü sahneyi yeniden çizmeye çalışan bir ağ. Tanıdık sahneyi iyi çizer, yabancı sahnede hata yapar. Hata büyükse "bu yeni" deriz.

**Plan:** Yeni görevi bu fark edecek, öğrenmeyi bu başlatacaktı. **Ne oldu:** Üç görevden birini eğitimde sakladık, sonra "bunu yeni diye işaretliyor mu?" diye baktık. Notu AUC ile verdik: 1 kusursuz, 0,5 yazı tura. İki kurulum denedik: bilinen her göreve ayrı bir autoencoder, ya da hepsi için tek ortak autoencoder. DoorKey saklanınca ikisi de 0,99. Unlock saklanınca görev başına autoencoder ile 0,06–0,18 (tersine çalışıyor), ortak autoencoder ile 0,53 (yazı tura).

**Neden böyle:** Unlock'un bütün sahneleri öbür görevlerin içinde zaten var. Okuduğun bir kitabın tek bölümünü ayrıca basıp "bu yeni mi?" diye sormak gibi; tanıdık geliyor. En olası açıklama bu, ayrıca sınamadık. Önceden koyduğumuz ölçüt karşılanmadı, o yüzden hiçbir şeyi başlatmasına izin vermiyoruz. Yeni görevi biz haber veriyoruz.

*(Küçük çelişki: Draft Final "yenilik skoru gösterilir" diyor. Demo izleyicisinde böyle bir gösterge yok, yalnız eski Streamlit panelinde var.)*

**Nerede:** `src/task_detection/autoencoder.py`, `novelty.py`, `runs/v2/ae_plan_gate.json`.

#### 🔄 GRU: "bu hangisi?"
**Ne demek?** Son gözlemleri sırayla okuyup "bu şu görev" diyen küçük bir ağ. Baştaki tamircimiz bu: önce kapıyı açar, sonra işin ne olduğuna karar verir.

**Plan:** Yalnızca gözlem dizisine bakarak görevi tanımak. **Ne oldu:** İlk denemede tanıyıcıya alt becerilerin adlarını öğrettik. Unlock bölümü de anahtar almakla başladığı için "bu anahtar alma" deyip geçti. Görev doğru verilince 1,00 olan Unlock başarısı, görevi tanıyıcı seçince 0,16 çıktı.

İki şeyi birlikte değiştirdik. Artık etiketler yalnızca üç ana görev. Karar da ortak açılış (`unlock_door`) bittikten sonra veriliyor.

**Ortak açılış şart mı?** Bu üç görevde evet. Unlock ile UnlockPickup'ın bazı haritaları kapı açılana kadar birebir aynı görünüyor. Ajan sadece olduğu yerde dönünce Unlock'u en fazla %41, UnlockPickup'ı en fazla %21 tanıdı.

**Sonuç:** Üç görev eklendikten sonra 100 bölümde doğru tanıma: Unlock 96–99, DoorKey 100, UnlockPickup 97–100. İki uyarı var:

- Unlock'ta ortak açılış, 100 bölümün 98'inde işi zaten bitiriyor. Yani karar, iş bittikten sonra geliyor.
- Görev bölümün ortasında değişirse sistem bunu güvenilir biçimde anlamıyor (adımların %47–57'sinde doğru). Bu özellik kapalı.

**Nerede:** `src/task_detection/gru_identifier.py`, `routing.py`.

#### ✅ Görev adını elle vermek
**Ne demek?** Ajana "şu an DoorKey'desin" demek. Bisikletin yan tekerlekleri. **Plan:** İlk aşamada ver, sonra kaldır. **Ne oldu:** 29 Kasım'a kadar en üst beceriyi elle verdik. Şimdi üç bilinen görevde tanıyıcı seçiyor. Elle verme yalnız kıyas için duruyor: eski görevlerde ikisi arasındaki fark 0 puan çıktı.

#### 🔄 Option'lar ve "Dynamic Options"
**Ne demek?** Option, başı ve sonu belli, çok adımlı bir hareket: "kapıya git" gibi. Birine tek tek adım değil, iş söylersin. "Dynamic" kısmı, her öğrenilen görevle listenin uzaması.

**Plan:** Her donmuş kolon bir option olacaktı. **Ne oldu:** Her donmuş beceri bir option. Liste uzuyor, ama kendiliğinden değil: yeni işi ve parçalarını biz tanımlıyoruz. Var olan bir üst becerinin seçenekleri sonradan değişmiyor; yeni iş için yeni bir üst beceri açılıyor.

**Sonuç:** Bir kere öğrenilen `unlock_door`, hem DoorKey'de hem UnlockPickup'ta hiç değişmeden kullanılıyor. **Nerede:** `src/skills/node.py`.

#### 🔄 Meta-controller
**Ne demek?** Hangi option'ın çalışacağını seçen patron. **Plan:** Ayrı bir modül. **Ne oldu:** v1'deki patron hiç öğrenmiyordu; rastgelelik kapatılınca hep ilk seçeneği alıyordu. v2'de ayrı bir patron yok. Üst becerinin kendi ağı zaten "sıradaki kim?" sorusunu cevaplıyor. Ustabaşı da kadrolu bir eleman oldu; daha üst bir ustabaşı onu da çağırabiliyor.

**Neden:** Seçenek listesi sürekli büyüyen tek bir patronu standart yöntemle eğitmek mümkün değildi. **Nerede:** eskisi `src/options/meta_controller.py`, yenisi `src/skills/`.

#### 🔄 Task lifecycle manager
**Ne demek?** v1'de autoencoder, GRU, seçim ve hareketi sırayla yöneten orkestra şefi. **Plan:** Bütün modülleri birbirine bağlamak. **Ne oldu:** v1 hali tek katlıydı, üstelik GRU'nun cevabını hesaplayıp hiç kullanmıyordu. İşini üçe böldük:

- beceriyi çalıştıran: `src/skills/executor.py`
- görevi seçen: `src/task_detection/routing.py`
- "tanımla → eğit → dondur → kaydet" akışını yürüten: `src/training/lifecycle.py`

#### ❌ Option'lar üzerinde planlama
**Ne demek?** Harekete geçmeden önce "önce şu, sonra bu" diye kafada plan kurmak. **Plan:** Proposal'da bile "vakit kalırsa" hedefiydi. **Ne oldu:** Başlanmadı; çekirdek sistem bütün vakti aldı. Gelecek iş listesinde.

#### 🔄 Replay
**Ne demek?** Eski görevlerin verisini saklayıp yeni eğitime karıştırmak. Eski sınav kâğıtlarını ara ara yeniden çözmek gibi.

**Plan:** Proposal bunu açıkça dışladı. **Ne oldu:** Becerilerde hiç yok. Tanıyıcıyı ise her yeni görevden sonra, eski görevlerin bütün kayıtlarıyla yeniden eğitiyoruz. Bu Proposal'dan bir sapma ve raporda öyle yazıyor.

**Neden:** Kayıtları azaltınca tanıma bozuldu. Görev başına 100 eski bölüm saklayınca Unlock'u doğru tanıma oranı 0,64–0,90'a, 25 bölümle 0,30–0,54'e düştü. Hepsi saklanınca 0,97–0,99. **Nerede:** `scripts/run_gru_incremental.py`.

#### 🔄 Arayüz: Streamlit panelinden izleyiciye
**Ne demek?** Ajanın o an ne düşündüğünü gösteren ekran. **Plan:** Canlı bir Streamlit paneli. **Ne oldu:** Panel Mayıs'ta yapıldı, ama uydurma veriyle çalışıyordu. Sonradan gerçek sistemi oynatan bir canlı kip eklendi; açılıştaki demo kipi hâlâ v1 kavramlarını gösteriyor. Aralık'ta bunun yerine, kayıtlı bölümleri adım adım oynatan bir izleyici yaptık. Maç özeti gibi: canlı değil, ama istediğin karede durdurabiliyorsun.

**Sonuç:** Dört sahne: tam sistem, tam derinlik, eski görevleri koruma, nerede başarısız. Çift tıklayınca açılıyor, kurulum istemiyor. **Nerede:** `demo/viewer/index.html`; eski panel `src/gui/app.py`.

### 4.2 v2 ile gelenler

Bunlar Proposal'da ya hiç yoktu ya da açık bırakılmıştı. Planı Ekim'deki v2 tasarımı koydu.

#### ✅ Beceri düğümü
**Ne demek?** Bitiş çizgisi belli, küçük bir öğrenilmiş rutin. Her birinin beş bilgisi var: nerede başlayabilir, ne olunca bitti sayılır, en çok kaç adım sürebilir, davranışı (ağı) ve varsa kullanabileceği alt beceriler.

Alt becerisi olmayan **temel beceri**dir (işçi): doğrudan hareket seçer. Alt becerisi olan **üst beceri**dir (ustabaşı): sıradaki beceriyi seçer.

**Neden geldi:** v1'de her kat farklı bir parçadan yapılıyordu ve katların nasıl açılacağı belirsizdi. Artık tek parça var, kat sayısı serbest. **Sonuç:** 11 donmuş beceri. Sekizi üç görevde kullanılıyor, üçü aşağıdaki renk deneyinden kaldı. **Nerede:** `src/skills/node.py`; donmuş olanlar `runs/v2/` altında, adlarıyla (örnek: `runs/v2/1-1_unlock_door/`).

#### ✅ Ağaç değil, DAG
**Ne demek?** Ağaçta herkesin tek patronu olur. DAG'da (döngüsüz grafik) aynı usta iki şantiyede çalışabilir. Tek yasak: kimse dönüp dolaşıp kendini çağıramaz.

```mermaid
flowchart TD
    SD["solve_doorkey<br/>(DoorKey görevi)"] --> UD["unlock_door<br/>(Unlock görevi)"]
    SD --> GG["go_to_goal<br/>yeşil kareye yürü"]
    UP["unlock_pickup<br/>(UnlockPickup görevi)"] --> UD
    UP --> DH["drop_held<br/>elindekini bırak"]
    UP --> PB["pickup_box<br/>kutuyu al"]
    UD --> GK["get_key<br/>anahtarı al"]
    UD --> OD["open_door<br/>kapıyı aç"]
```

*Üç görevin kullandığı sekiz beceri. Ok "çağırabilir" demek. `unlock_door`'a iki ok geliyor: projenin yeniden kullanım fikri tam burada.*

**Nereden çıktı:** Fikir eski: Nisan sonunda aynı becerinin birden çok üst beceriye yarayacağını fark ettik. Ama v1'de kurulmadı; tasarıma Ekim'deki v2 ile girdi. Hocanın bu konudaki onayı kayıtlı değil: [EMIR: hoca DAG fikrini onayladı mı?]

**Nerede:** `src/skills/node.py`, `registry.py`.

#### ✅ Çalışma yığını
**Ne demek?** "Şu an kim kimin adına çalışıyor?" listesi. Örnek: DoorKey ustabaşı → kapı açma ustabaşı → anahtar işçisi. Her adımda yukarıdan aşağı bakılır. Hedefine ulaşan ya da süresi dolan, altındakilerle birlikte listeden çıkar ve söz bir üsttekine döner.

Ustabaşı, başarısız işçiyi sonsuza kadar çağırmasın diye her üst becerinin sınırlı sayıda seçim hakkı var. **Sonuç:** En derin yığınımız üç katlı. Tasarım sınır koymuyor, ama gerçek görevde dördüncü katı denemedik. **Nerede:** `src/skills/executor.py`.

#### ✅ Maskeleme
**Ne demek?** Menüde o an seçilemeyecek yemeklerin üstünü çizmek. İki türü var:

- **Gevşek maske (goal-only; asıl kullandığımız):** Yalnızca hedefi zaten gerçekleşmiş olanlar çizilir. Anahtar elindeyse "anahtarı al" çizilir. Ama anahtar yokken "kapıyı aç" menüde kalır; bunun boşa gideceğini ustabaşı kendisi öğrenir.
- **Sıkı maske (strict; yalnızca kontrol deneyi):** O an başlaması mümkün olmayanlar da çizilir. Bizim görevlerde menüde tek seçenek kalır, yani sırayı biz söylemiş oluruz.

**Sonuç (UnlockPickup):**

| Maske | Öğrenen seçici | Rastgele seçici |
|---|---|---|
| Gevşek (500 yeni harita) | 486 başarı, ortalama 31 adım | 359–375 başarı, 139–148 adım |
| Gevşek (50 ayrılmış harita) | 49 başarı | 35–40 başarı |
| Sıkı (50 ayrılmış harita) | 49 başarı | 49 başarı |

Yani sırayı maske veriyorsa öğrenmenin katkısı yok; rastgele seçen de aynı notu alıyor. Öğrenme, sıra verilmediğinde işe yarıyor.

**Nerede:** `src/skills/executor.py`, `src/envs/option_env.py`.

#### ✅ SMDP ve MaskablePPO
**Ne demek?** PPO, deneme yanılmayla öğrenen standart algoritma. İşçi için bir adım, bir hareket. Ustabaşı için bir adım ise bir işçinin baştan sona bütün işi: saniyeleri değil, işleri sayar. Adımları farklı sürelerde biten bu kurguya SMDP deniyor. MaskablePPO da üstü çizili seçeneklere dokunmayan PPO.

**Ödül:** Her beceri kendi bitiş çizgisinden ödül alır: başarırsa 1 − 0,9 × (kullandığı adım / süre sınırı), başaramazsa 0. Yani hızlı bitirirse daha çok. Oyunun kendi ödülü kullanılmaz. **Sonuç:** Ekim'deki asıl eğitimde DoorKey ustabaşı, işçileri hazırken yaklaşık 49–56 bin oyun adımında öğrendi. **Nerede:** `src/envs/option_env.py`, `src/training/node_trainer.py`.

#### ✅ Kabul sınavı
**Ne demek?** Ehliyet sınavı. Beceri hep aynı 50 haritada denenir ve en az 46'sını başarması gerekir. Bunu iki kez üst üste yapmalı; iki sınav arasında en az bir kez daha eğitilmiş olmalı. Geçen **STABLE** olur, sonra dondurulur (**FROZEN**).

46 nereden geliyor? 45/50 de %90 eder, ama yalnızca %90 yetmiyor; bir de şansa karşı emniyet payı istiyoruz: "50 denemeye bakınca gerçek başarının %80'in altında olması pek olası değil" diyebilmek. Bu hesabın adı Wilson alt sınırı. **Neden değişti:** v1 ortalama ödüle bakıyordu; o sayı yolun uzunluğuna göre oynuyordu.

**Dikkat:** Sınavı geçmek kusursuzluk değil. Renk deneyi için eğitilen mavi anahtar becerisi (aşağıda, "Renge bakarak seçim") sınavı geçti, başka 50 haritada 43 yaptı. **Nerede:** `src/training/evaluation.py`.

#### ✅ Eğitim sırası
**Ne demek?** Önce harfler, sonra kelimeler, sonra cümleler; yani önce işçiler, sonra ustabaşları. **Ne oldu:** Sırayı, hedefleri ve kimin kimi kullanacağını biz yazıyoruz; eğitme, sınama ve dondurma otomatik. **Neden elle:** "Beceriler birleşiyor mu?" ile "ajan ne zaman büyüyeceğini biliyor mu?" sorularını ayırmak için. Birincisine baktık, ikincisi kapsam dışına çıktı. **Nerede:** `scripts/train_*.py`.

#### ✅ Çalışma kipi: kararlı mı, zar atarak mı?
**Ne demek?** Ağ her adımda hareketlere olasılık verir. **Kararlı kip** hep en olasıyı seçer. **Zar atan kip** olasılığa göre çeker.

**Sorun:** Hafızası olmayan kararlı bir ajan kısır döngüye girebilir: sola dön, sağa dön, sola dön… Kapıda "önce siz buyurun" diye kilitlenen iki insan gibi. Ekim denetiminde donmuş becerilerin 39 kararlı başarısızlığının 39'u da böyle bir tekrardı. Kasım'da üç ana görevin en üst becerilerini 1.500 bölümde izledik: 13 başarısızlığın 13'ü döngüydü, 12'si `get_key`'de.

**Ne yaptık:** Bütün sistem kararlı kipte çalışıyor. Zar atmaya geçip geçmemek hâlâ açık bir soru. İki kipin sayılarını birbiriyle kıyaslamıyoruz. **Nerede:** `src/skills/executor.py`, `runs/v2/execution_mode_audit.json`.

#### 🔄 `pickup_box` hikâyesi
İş basit görünüyor: kapı açıldı, öbür odaya geç, kutuyu al. Haftalarca süren belamız bu oldu.

Her denemede becerinin *kurulumunu*, yani tarifini değiştirdik: nereden başlar, hedefi ne, ne kadar süresi var.

1. **Birinci kurulum:** Beceri hem kapıdan geçecek, hem anahtarı bırakacak, hem kutuyu alacaktı. 600 bin adımda oturmadı (başarı 0,24–0,40).
2. **İkinci kurulum:** "Anahtarı bırak" işini ayırdık. O `drop_held` oldu ve 30 bin adımda öğrendi. `pickup_box` ise 1 milyon adımda yine kaldı (0,64–0,70).
3. **Teşhis:** Az önce yere bırakılan anahtar işi bozuyordu. İkinci kurulumla eğitilen on modelden dördü kendimize koyduğumuz testte devir noktasında kalmıştı. Aynı denemelerde anahtarı haritadan silince bu dört modelin başarısı 0,88'den 0,985'e çıktı (zar atan kipte).
4. **Üçüncü kurulum:** Eğitimin yarısını gerçek devir anından başlattık: kapı yeni açılmış, anahtar yeni bırakılmış. Bayrak koşucusunu, bayrağı eline aldığı noktadan çalıştırmak gibi. Bu kez kendimize ayrı bir test koymuştuk (zar atan kipte, 500 harita). On eğitimin yedisi geçti; kurulumu başarılı saymak için tam yedi gerekiyordu.
5. **İstisna:** Normal kabul sınavını yine hiçbiri geçmedi. Yeni bir kural yazdık: o ayrı testi geçen ve üst becerisinin işi devrettiği noktadan kararlı kipte de çok iyi olan bir model, **yalnızca o üst beceri için** dondurulabilir. 500 haritanın 488'inde önceki beceriler işi devir noktasına kadar getirebildi; seçtiğimiz model bu 488'in 485'inde kutuyu aldı. Bu sayıyla modeli seçtik, yani bağımsız bir not değil.

**Sonuç:** UnlockPickup hiyerarşisi 50 ayrılmış haritanın 49'unda başardı; 3 milyon adım eğitilen düz ağ 50'de 0. Üç dipnot: bizim tarafta elle yazılmış alt hedefler var, üç eğitim aynı davranışı verdiği için bu tek sonuç sayılır ve içinde istisnayla giren bir beceri var. `pickup_box`'ı bulana kadar toplam yaklaşık 28,5 milyon adım harcadık.

**Nerede:** `scripts/pickup_box_spec3.py`, `runs/v2/0-4_pickup_box/`.

#### 🧪 Renge bakarak seçim
**Ne demek?** Odada iki anahtar var, kapının rengine uyanı almak gerek. Sırayı ezberlemek yetmez, bakıp karar vermek lazım. **Ne oldu:** Yanlış anahtarı alınca geri dönüp değiştiremeyeceği bir deney kurduk. Bu deneyde ilk seçim 0,49–0,55 oranında doğru çıktı; yazı turadan farksız. Nedenini bilmiyoruz. **Anlamı:** Üst becerilerimizin **sırayı** bulduğunu gösterdik, **sahneye bakıp seçtiğini** gösteremedik. **Nerede:** `scripts/train_choice_task.py`.

#### ⏸ Otomatik büyüme
**Ne demek?** Ajanın "bu iş için yeni beceri lazım" deyip kendini büyütmesi. **Plan:** Baştan beri hedefti; Ekim sonunda da "bu dönemin işi" demiştik. **Ne oldu:** Akışı kurduk, ama düğmeye basan hep bizdik. DoorKey'i elle tanımlayıp iki yolu denedik. Hazır dört becerinin üstüne yeni bir ustabaşı 34–47 bin adımda yetişti (Kasım sonundaki ayrı bir deney: bu ustabaşı `unlock_door`'u değil, dört alt beceriyi doğrudan seçebiliyordu; yukarıdaki 49–56 binle doğrudan kıyaslanmaz). Aynı işi sıfırdan tek beceriyle öğrenmek 300–480 bin adım tuttu. İki yol da 100'de 100 yaptı. Ama o dört becerinin 612 bin adımlık eğitim maliyeti ilk sayıda yok.

**Neden bıraktık:** Düğmeye basacak autoencoder sınavda kaldı; 1 Aralık'ta da hoca kapsamı daralttı. **Nerede:** `src/training/lifecycle.py`.

#### ⏸ Alt hedef keşfi
**Ne demek?** "Anahtarı almak faydalı bir ara hedef" bilgisini ajanın kendisinin bulması. **Ne oldu:** Yapmadık. Alt hedefleri biz yazıyoruz ve raporda bunu varsayım olarak söylüyoruz. Literatürde başlı başına bir araştırma alanı; hoca da bunun için vakit olmadığını söyledi.

#### ✅ Düz PPO kıyasları
**Ne demek?** "Bunca zahmete gerek var mıydı?" sorusunu sormanın yolu: hiyerarşisiz tek bir ağı ("düz ağ") aynı işe eğitmek. Üç çeşidini denedik.

| Kıyas | Sonuç | Kaynak |
|---|---|---|
| Her göreve ayrı düz ağ | Unlock ve DoorKey'i öğrendi. UnlockPickup'ta 3 milyon adım sonunda 50'de 0 | [H-7](../plans/2026-10-02_H7_summary.md), [H-6](../plans/2026-10-02_H6_summary.md) |
| Hafızalı düz ağ (LSTM) | UnlockPickup'ta yine 50'de 0; DoorKey'i öğrendi ama daha yavaş | [W4a](../plans/2026-11-16_W4a_summary.md) |
| Görevleri sırayla öğrenen tek düz ağ | Yeni görev gelince eskilerden en az birini kaybetti | [W4b](../plans/2026-12-08_W4b_sequential_finetune_plan.md) |

**Hiyerarşi daha mı ucuz?** Unlock ve DoorKey'i birlikte sayınca hayır: biz 0,56–0,77, düz ağ 0,65–0,90 milyon adım; aralıklar iç içe. UnlockPickup'ta yeni beceriler yaklaşık 2,4 milyon adım, düz ağ ise 3 milyonda hâlâ öğrenememişti. Bu hesapta tarifi ararken harcadığımız 28,5 milyon yok.

**Eksik kalan:** Sıralı düz ağ adil bir rakip değil; unutmaya karşı hiçbir önlemi yok. EWC gibi önlemli bir yöntemle kıyas ilk yol haritamızdaydı, yapılmadı. **Nerede:** `scripts/train_flat_*.py`.

#### ✅ Sınav haritaları (seed setleri)
**Ne demek?** Her harita bir numaradan (seed) üretiliyor. Çalıştığın soruyla sınav olursan notun şişer; o yüzden numaraları ayırdık.

| Set | Benzetme | Ne için |
|---|---|---|
| Durdurma seti (50 harita) | Deneme sınavı | "Beceri oldu mu?" kararı |
| Ayrılmış set (held-out, 50 harita) | Başka hocanın sorusu | Beceri için yazdığımız not |
| Deney setleri (50–500 harita) | Ek alıştırma | Diğer bütün deneyler |
| Final seti (200 harita) | Mühürlü zarf | Bir kere açılacak |

İlk üçüne birden "geliştirme haritaları" diyoruz, çünkü çalışırken hepsine baktık. Zarf hâlâ kapalı; bu belgedeki ve raporlardaki hiçbir sayı ondan gelmiyor. **Nerede:** `docs/protocols/final_test_v1.json`, `scripts/eval_final.py`.

#### ✅ Bilgi tabanı, graphify ve iddia tablosu
Bunlar ajanın değil, bizim hafızamız:

- **Bilgi tabanı (`docs/kb/`):** Geminin seyir defteri. Ne ölçtük, ne karar verdik, neden. Her karar bir dosya ve dayandığı deneye bağlı.
- **graphify:** Kodun haritası. "Bu parçayı kim kullanıyor?" sorusuna cevap verir. Herkes kendi bilgisayarında üretir.
- **İddia tablosu (`claims.md`):** Rapordaki her sayının faturası: hangi dosyadan geldi. Faturası olmayan sayı rapora girmez.

---

## 5. Bugünkü sistem bir bölümde nasıl çalışır?

Demo izleyicisindeki gerçek bir DoorKey bölümü (harita 210000). Toplam 24 adım.

![Bir DoorKey bölümünden üç an](img/doorkey_bolum.png)

*Kırmızı üçgen ajan, açık gri gördüğü alan. Altta o an çalışan beceriler (ustabaşı → işçi) ve tanıyıcının tahmini var. Yüzdeler yuvarlak.*

1. **Adım 0, kapı çalınır.** Ajan hangi görevde olduğunu bilmiyor. Ortak açılış, yani `unlock_door`, işe başlıyor ve `get_key`'i seçiyor. Tanıyıcının ilk tahmini yanlış: %63 UnlockPickup.
2. **Adım 2, fikir değişir (resimde yok).** Ajan iki adım atıp yeni kareler görünce DoorKey tahmini %92'ye çıkıyor. Ama sistem karar vermek için açılışın bitmesini bekliyor; adım 11'de tahmin neredeyse %100 olsa da karar yok.
3. **Adım 11, anahtar elde.** `get_key` hedefine ulaştı ve listeden çıktı. Söz `unlock_door`'a döndü, o da `open_door`'u seçti.
4. **Adım 18, kapı açık, karar anı.** Açılış bitti. Tanıyıcı DoorKey'den neredeyse emin (%99,9; resimde yuvarlanıp %100 görünüyor). Bu modelin güven eşiği 0,5: en yüksek olasılık bunun altındaysa karar verilmez. Göreve `solve_doorkey` başlıyor. Kapı zaten açık olduğu için `go_to_goal`'u seçiyor.
5. **Adım 24, bitti.** Ajan yeşil karede. Kimse ona görevin adını söylemedi.

Kendin görmek için: `demo/viewer/index.html` dosyasına çift tıkla, birinci sahne, DoorKey.

---

## 6. Neler çalışmadı ve ne öğrendik

| Ne denedik | Ne oldu | Ders | Kaynak |
|---|---|---|---|
| v1: önce Progressive Networks, sonra hiyerarşi | İkinci kolon oturmadı, arkasındaki her şey bekledi | Bağımsız işleri tek zincire dizme; asıl fikri en öne koy | [0001](../kb/decisions/0001-v1-to-v2-redesign.md) |
| Yan bağlantılar | Ölçülebilir hızlanma yok | Kontrol grubu koy: boş bir ağa bağlanan da benzer sürede öğrendi | [W7](../plans/2026-11-15_W7_summary.md) |
| Autoencoder ile Unlock'u "yeni" diye yakalamak | Görev başına autoencoder tersine çalıştı: Unlock'u bilinenlerden daha tanıdık buldu | "Yeni görev" ile "yeni görüntü" aynı şey değil | [0019](../kb/decisions/0019-ae-threshold-and-trigger-gate.md) |
| BlockedUnlockPickup: odada top varken eski becerileri kullanmak | Topu kapının önünden biz çektik, yine de `unlock_pickup` 500'de 132; top hiç yokken 483 | Beceri yalnızca eğitimde gördüğü dünyaya dayanıklı | [W2](../plans/2026-12-08_W2_closeout.md) |
| Bunu tamir etmek: topu daha uzağa bırakan iki beceri, topla eğitilmiş iki anahtar becerisi | Dördü de önceden koyduğumuz %90 çıtasını geçemedi; en iyi `unlock_pickup` sonucu 500'de 162 | Tek parçayı yamamak yetmedi; zincirin birkaç halkası topu tanımalı | [W2](../plans/2026-12-08_W2_closeout.md), [0017](../kb/decisions/0017-w2-reuse-with-a-ball.md) |
| Aynı beceriyle büyük oda | DoorKey 6×6'da 50/50, 8×8'de 18/50, 16×16'da 3/50 | 6×6 notu büyük odayı anlatmaz. Sebep süre sınırı mı, yol bulma mı, ayırmadık | [ölçüm](../../runs/v2/scaling_probe_doorkey.json) |
| Renge bakarak seçim | Yazı tura düzeyinde | "Sırayı öğrendi" ile "bakıp karar verdi" farklı iddialar | [W3](../plans/2026-11-15_W3_summary.md) |
| Bölüm ortasında görev değişimini fark etmek | Adımların %47–57'sinde doğru, kapattık | Şimdilik bir bölümde tek görev olduğunu varsayıyoruz | [0018](../kb/decisions/0018-gru-root-selection.md) |
| Geri çekilen planlar: otomatik büyüme; toplu görevi iki farklı hiyerarşiyle kurup kıyaslamak | Biri kapsamdan çıktı, öbürü ön şartı tutmadığı için hiç koşulmadı | Baştan ölçüt koymak, bir yolu zamanında bırakmayı kolaylaştırıyor | [0021](../kb/decisions/0021-mvp-scope.md), [0017](../kb/decisions/0017-w2-reuse-with-a-ball.md) |

---

## 7. Nasıl çalıştık

**Plan ve uygulama ayrıydı.** Deney planlarını bir "danışman sohbeti" yazdı. Bu hocamız değil, yapay zekâyla yürütülen ayrı bir sohbet; kodu çalıştıramıyor. Claude Code oturumları planı önce koda ve eski kararlara karşı gözden geçirdi, sonra adım adım uyguladı. Plan ile ölçüm çelişirse ölçüm kazandı.

**Geçme notu deneyden önce yazıldı.** "Kaç çıkarsa başarılı sayacağız?" sorusunu sonuçları görmeden cevapladık. İstisnayı da yazdık: `pickup_box`'ı kurtaran kural, o becerinin bazı sonuçları görüldükten sonra konuldu ve kayıtta böyle geçiyor.

**Kararlar deneyle verildi.** Yeni bir tasarım kararı önce "öneri" olarak yazılıyor, sonra onaylanıyor. Birkaç kez kod, karar dosyasından önce yazıldı; o da kayıtta duruyor. Olumsuz sonuçları silmedik, çünkü yarın birinin aynı duvara toslamasını önlüyorlar.

**Aralık'ta hoca pusulayı düzeltti.** Mesajı kabaca şuydu: açık araştırma problemlerini çözecek vakit yok, çalışan bir şey gösterin. Bundan çıkan kapsam kararı: alt hedefleri elle yazmak kabul, alt hedef keşfi literatürden varsayım olarak alınacak, küçük bir demo arayüzü öncelikli, büyük haritalara sınırlı emek.

---

## 8. Sırada ne var

- **Final testi.** Mühürlü 200 harita bir kez açılacak. Önce hangi modellerin sınava gireceği kilitlenecek; ne çıkarsa rapora o girecek.
- **Demoya "yeni görev ekle" sahnesi.** Depoda yazılı planı yok: [EMIR: sahnenin kapsamı ve tarihi].
- **Final Report:** 3 Ocak 2027. (Draft Final 19 Aralık'ta hazırdı, teslim tarihi 20 Aralık.)
- **Sunum:** Progress Report II'nin takvimine göre 10 Ocak 2027 Pazar yüklenecek.
- **Makale:** Proposal bir akademik makale hedefliyordu; Draft Final'da sözü geçmiyor. [EMIR: hâlâ hedef mi?]

Proje sonrasına kalanlar: otomatik büyüme, alt hedef keşfi, bölüm ortasında görev değişimi, unutmaya karşı önlemli adil bir rakip, topa ve büyük odaya dayanıklı beceriler, planlama.

---

## 9. Sözlük

| Terim | Düz Türkçesi |
|---|---|
| Adım | Ajanın oyunda yaptığı tek hareket; eğitim maliyetini de bununla sayıyoruz |
| Ağırlık | Ağın öğrendiği sayılar; eğitim bunları değiştirir |
| Ayrılmış set (held-out) | Becerinin eğitimde hiç görmediği 50 harita; raporlanan not buradan |
| AUC | Yeniyi eskiden ayırma notu: 1 kusursuz, 0,5 yazı tura, 0'a yakınsa ters çalışıyor |
| Autoencoder (AE) | Gördüğünü yeniden çizen ağ; kötü çizerse "bu yeni" der |
| Beceri | Bitiş çizgisi belli, öğrenilmiş küçük rutin |
| Bölüm (episode) | Bir haritada baştan sona tek deneme |
| Claude Code | Kodu yazan ve deneyleri koşturan yapay zekâ kodlama aracı |
| Catastrophic forgetting | Yeni işi öğrenirken eskisini silmek |
| DAG | Aynı parçanın birden çok yerde kullanılabildiği, kendine dönmeyen grafik |
| Devir noktası | Bir becerinin bitip sözü sıradakine bıraktığı an |
| Dondurmak (FROZEN) | Ağırlıkları kilitlemek; beceri çalışır ama değişmez |
| Durdurma seti | Kabul sınavının yapıldığı sabit 50 harita |
| Düz ağ (flat PPO) | Hiyerarşisiz tek ağ; kıyas noktamız |
| EWC | Unutmaya karşı başka bir yöntem: eski iş için önemli ağırlıkları değiştirmeyi cezalandırır |
| Geliştirme haritası | Çalışırken baktığımız harita; final setinden olmayan hepsi |
| Gevşek / sıkı maske | Gevşek: yalnız işi zaten bitmiş becerileri gizler. Sıkı: başlaması mümkün olmayanları da gizler |
| GRU | Gözlemleri sırayla okuyan ağ; görevi tanıyan parça |
| Harita (layout) | Anahtar, kapı ve kutunun belli bir yerleşimi; bir numaradan (seed) üretilir |
| Kararlı / zar atan kip | Hep en olası hareketi seçmek / olasılığa göre çekmek |
| Kolon | Progressive Networks'te bir göreve ayrılmış ağ |
| Kurulum | Bir becerinin tarifi: nereden başlar, hedefi ne, ne kadar süresi var |
| LSTM | Geçmişi hatırlayabilen ağ türü |
| Maske | O an seçilemeyecek seçenekleri gizleyen liste |
| MaskablePPO | Maskeye uyan PPO |
| Meta-controller | v1'de hangi ağın çalışacağını seçen ayrı parça |
| Müfredat | Görevlerin öğretilme sırası |
| Ortanca (medyan) | Sıraya dizilen sonuçların tam ortadaki |
| Ödül | Ajanın başarınca aldığı sayı; öğrenme bunu artırmaya çalışır |
| Option | Başı sonu belli, çok adımlı hareket; bizde her beceri bir option |
| Ortak açılış | Her bölümün başında çalışan `unlock_door`; tanıyıcıya bakacak zaman verir |
| PPO | Deneme yanılmayla öğrenen standart algoritma |
| Progressive Networks (PN) | Her göreve ayrı ağ açıp eskileri donduran yöntem |
| Replay | Eski veriyi saklayıp eğitimde yeniden kullanmak |
| Seed | Rastgeleliği sabitleyen numara; hem harita hem eğitim denemesi için var |
| SMDP | Adımları farklı süren karar problemi: ustabaşının gözünden dünya |
| STABLE | Kabul sınavını geçmiş |
| Streamlit | Python ile web paneli yapma aracı |
| Üst beceri / temel beceri | Beceri seçen ustabaşı / hareket seçen işçi |
| v1 / v2 | Mayıs'taki ilk tasarım / Ekim'de kurduğumuz bugünkü tasarım |
| Wilson alt sınırı | "50 denemeye bakarak gerçek başarı en az kaçtır?" sorusuna temkinli cevap |
| Yan (lateral) bağlantı | Yeni ağın donmuş ağın içini okuması |
| Yığın (stack) | Şu an kimin kimin adına çalıştığının listesi |

---

## 10. Nereye bakmalı

| Sorun | Aç |
|---|---|
| Şu an neredeyiz? | [`docs/kb/status.md`](../kb/status.md) |
| Şu sayı nereden çıktı? | [`docs/kb/results.md`](../kb/results.md), rapor sayıları için [`claims.md`](../../reports/draft-final/claims.md) |
| Neden böyle yaptık? | [`docs/kb/decisions/`](../kb/decisions/) |
| Neye hâlâ karar vermedik? | [`docs/kb/open-questions.md`](../kb/open-questions.md) |
| Tasarımın tam tarifi? | [`docs/ENS491_Target_Architecture_v2.md`](../ENS491_Target_Architecture_v2.md) |
| Bir deney tam olarak nasıl yapıldı? | [`docs/plans/`](../plans/) (tarih sırasıyla) |
| Sistemi çalışırken görmek istiyorum | [`demo/viewer/index.html`](../../demo/viewer/index.html) (depoyu indir, çift tıkla) |
| Beceri kodu nerede? | [`src/skills/`](../../src/skills/) ve [`src/envs/`](../../src/envs/) |
| Görev tanıma kodu nerede? | [`src/task_detection/`](../../src/task_detection/) |
| Donmuş beceriler ve sonuç dosyaları? | [`runs/v2/`](../../runs/v2/) |
| Son raporun metni? | [`reports/draft-final/`](../../reports/draft-final/) (Word ve PDF ders klasöründe, depoda değil) |
| v1'in son hali? | git etiketi `pre-v2` (24 Mayıs 2026) |
| Bu belgedeki DoorKey resmini yeniden üretmek | [`docs/hikaye/img/make_figures.py`](img/make_figures.py) |

**Bu belgenin kaynakları:** bilgi tabanı ve karar dosyaları, Proposal (18 Nisan), Progress Report I (24 Mayıs), Progress Report II (15 Kasım), Draft Final Report (20 Aralık), v2 tasarım belgesi, `docs/plans/`, git geçmişi ve takımın toplantı notları (7 Nisan).
