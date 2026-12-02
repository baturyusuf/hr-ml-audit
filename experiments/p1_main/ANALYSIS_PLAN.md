# Proje 1 ana analizleri: ön kayıtlı analiz planı

**Yazılma:** 2026-11-30, 23:25–23:45. Araştırma sorularının hiçbiri çalıştırılmadan önce yazıldı ve bu
haliyle commit edildi. Sonuçlar görüldükten sonra ölçütler değiştirilmeyecek. Sonradan eklenen her analiz
"keşif amaçlı" diye etiketlenecek. Plandan zorunlu sapmalar (hata, süre) çalışma günlüğüne gerekçesiyle yazılacak.

Çalışma başlığı: *An explanation-centred audit of employee performance models: accuracy, explanation
reliability, data quality and fairness on two real workforce datasets* (hedef: Intelligent Data Analysis).

## 0. Genel kurallar
- Tohumlar: 0–4. Bootstrap: B = 1000, yerine koyarak örnekleme, yüzdelik %95 güven aralığı. İki modelin
  farkı için aynı örneklem indeksleri kullanılır (eşleştirilmiş bootstrap).
- Birincil başarı ölçüsü: ROC AUC. Ek ölçüler: PR AUC, Brier, log kaybı.
- Sonuç dosyalarına (`results/*.json`) yalnızca özet istatistik yazılır. Satır düzeyindeki tahminler
  `cache/` klasöründe tutulur; bu klasör git'e girmez.
- Bir model ya da adım hata verirse en fazla iki düzeltme denenir; olmazsa o model ya da adım dışarıda
  bırakılır ve günlüğe yazılır.

## 1. Veri setleri ve bölmeler
| Kod | Veri | Hedef | Eğitim | Doğrulama (ayar) | Test |
|---|---|---|---|---|---|
| D1 | BGH, `titleok == 1`, notu olan satırlar | Aynı yıl en iyi not (`rating == 1`) | ≤ 1984 | iç eğitim ≤ 1982, doğrulama 1983–84 | 1985, 86, 87, 88 |
| D2 | BGH, notu olan ve gelecek yılı gözlenen satırlar | Gelecek yıl terfi (gelecek yılın `promoted > 0`) | ≤ 1983 (1984 boşluk yılı) | iç eğitim ≤ 1982, doğrulama 1983 | 1985, 86, 87 |
| D3 | Çağrı merkezi 2019 haftalık G1 | `grupo_g1_periodo_binario` | 14, 21, 28 Şubat; 14, 31 Mart 2019 (30.000 satırlık rastgele alt örneklem, tohum 0) | iç eğitim 14 Şub – 14 Mar (30.000), doğrulama 31 Mar (10.000) | 14, 21, 30 Nisan 2019 (tümü) |
| D4 | Çağrı merkezi 2020 haftalık G1 | aynı | 14 ve 21 Şubat 2020 | – | 7, 14, 21, 31 Mart 2020 (COVID kırılması) |

- **D1 değişkenleri** (pilotla aynı, 22): yaş, eğitim yılı, kademe, şirkette yıl, kademede yıl, unvanda
  yıl, kadın, beyaz, yıl, şirket ortalama maaş artışı (`cosalinc`, yıl düzeyinde), geçen yılın notu,
  işlev kuklaları. **D2:** aynı değişkenler + bu yılın notu.
- **D2 boşluk yılı:** 1984 satırlarının etiketi 1985 terfisinden gelir; test dönemiyle çakışmaması için
  eğitimden çıkarılır.
- **D3/D4 değişken filtresi:** eğitim penceresinde ya da herhangi bir test haftasında sabit olan
  ("ölü") değişkenler çıkarılır ve listesi raporlanır.
- **Pilottan sapma (gerekçeli):** pilot, çağrı merkezinde 31 Ocak – 21 Şubat 2020 ile eğitip 29 Şubat'ta
  test etti. Aşama 0'da bu haftaların üçünde ölü değişken hatası bulundu (64, 67 ve 43 ölü değişken;
  temiz haftalarda 10–14). Bu yüzden ana çağrı merkezi veri seti D3 (2019, olağan dönem; 21 Mart 2019
  hatalı haftası ve 1000 satırdan küçük haftalar dışarıda) oldu. 2020 serisi D4 olarak yalnızca kayma
  (RQ5) ve veri kalitesi (RQ3) için kullanılır.
- Çağrı merkezi eğitim dosyalarında çalışan kimliği yok; çalışan bazlı grup CV yalnızca BGH'de yapılır.

## 2. RQ1: Doğruluk ve yorumlanabilirliğin bedeli (D1, D2, D3)
**Modeller:** LR (L2, eksik değer için medyan + eksiklik göstergesi, ölçekleme), sıralı logit (yalnızca D1;
notlar 1–5, P(not = 1); statsmodels), EBM (interpret 0.7.8), RF, LightGBM, XGBoost, CatBoost, MLP (sklearn).

**Hiperparametre araması:** Optuna TPE (tohum 0), model ve veri başına 25 deneme ya da 6 dakika (hangisi
önce dolarsa); amaç doğrulama AUC'si.
- LR: C ∈ [1e-3, 10] (log).
- EBM: `interactions` ∈ {0, 10, 25}, diğerleri varsayılan. (Kara kutulardan daha az ayar alır; bu EBM'in
  aleyhine bir yanlılıktır ve H1b için tutucudur.)
- RF: 300 ağaç; `max_depth` ∈ {None, 4–30}, `min_samples_leaf` 1–100 (log), `max_features` 0,05–0,6.
- LightGBM: `num_leaves` 8–128, öğrenme hızı 0,01–0,2 (log), ağaç sayısı 100–1000, `min_child_samples`
  10–200, alt örnekleme 0,5–1, sütun örnekleme 0,3–1, `reg_lambda` 1e-3–10 (log).
- XGBoost (hist): derinlik 3–10, öğrenme hızı 0,01–0,2, ağaç sayısı 100–1000, alt örnekleme 0,5–1,
  sütun örnekleme 0,3–1, `min_child_weight` 1–20, `reg_lambda` 1e-3–10.
- CatBoost: derinlik 4–8, öğrenme hızı 0,01–0,2, iterasyon 200–1000, `l2_leaf_reg` 1–10.
- MLP: gizli katmanlar {(64), (64, 32), (128, 64), (256, 128)}, `alpha` 1e-5–1e-2, öğrenme hızı 1e-4–1e-2;
  erken durdurma.
- En iyi ayarlarla tam eğitim verisinde 5 tohumla yeniden eğitilir. Testte tohumların ortalama
  tahmini kullanılır; tohumlar arası standart sapma ayrıca raporlanır.

**Ölçümler:** test AUC'si (genel ve dönem başına), PR AUC, Brier, log kaybı, eğitim süresi; AUC için
bootstrap güven aralığı. En iyi kara kutu, **doğrulama** AUC'sine göre seçilir (testte seçim yapılmaz).
Friedman testi: bloklar = (veri seti, test dönemi) çiftleri (D1'de 4, D2'de 3, D3'te 3; toplam 10),
modeller = LR, EBM, RF, LightGBM, XGBoost, CatBoost, MLP. Nemenyi kritik farkı α = 0,05.
Çalışan bazlı grup CV: D1 ve D2'de tüm yıllar birlikte, GroupKFold(5), en iyi ayarlar, tohum 0.

**Ölçütler:**
- K1.1 (makullük): en iyi modelin test AUC'si D1 ve D3'te ≥ 0,78, D2'de ≥ 0,75.
- K1.2 (yorumlanabilirliğin bedeli): üç veri setinin en az ikisinde AUC(en iyi kara kutu) − AUC(EBM)
  ≤ 0,01 **ve** bu farkın eşleştirilmiş bootstrap %95 üst sınırı ≤ 0,02.
- K1.3: Friedman p < 0,05 ve EBM'in ortalama sırası, en iyi ortalama sıradan kritik farktan az uzak.
- K1.4 (doğrusal olmama): üç veri setinin en az ikisinde AUC(EBM) − AUC(LR) ≥ 0,01. Raporlanır.
- K1.5: zamansal test AUC'si ile grup CV AUC'si arasındaki fark raporlanır (kayma beklentisi: grup CV daha yüksek).

**Yorum:** K1.2 sağlanırsa "İK kararlarında yorumlanabilir model neredeyse bedelsiz" önerisi yapılır.
Fark ≤ 0,02 ama güven aralığı geniş ise "küçük bir bedel". Sağlanmazsa bedel sayıyla raporlanır ve EBM'in
hangi veri setinde geride kaldığı tartışılır. Friedman anlamlı değilse modeller arası farklar pratikte
önemsiz kabul edilir.

## 3. RQ2: Açıklama güvenilirliği (D1, D3)
**Modeller:** LightGBM (TreeSHAP), MLP (KernelSHAP), EBM (kendi yerel katkıları; etkileşim terimleri iki
değişkene eşit bölünür), LR (doğrusal SHAP = katsayı × (x − eğitim ortalaması), ölçeklenmiş uzayda).
RQ1'in en iyi ayarları kullanılır.
**Örnekler:** D1'de 200, D3'te 200 rastgele test örneği (tohum 1). KernelSHAP: D1'de 100, D3'te 40 örnek;
arka plan 50 küme merkezi (k-means); örnek başına 2·p + 2048 değerlendirme (D3'te süre için 1000'e düşürülebilir).
LIME: 2000 pertürbasyon, 3 tekrar (tohum 1, 2, 3).

**Ölçümler:**
- Küresel kararlılık: LightGBM'in ortalama |SHAP| sıralamasının (a) 5 tohum, (b) eğitim verisinin 5
  bootstrap örneklemi arasındaki Kendall W'su. EBM'in terim önemleri için (b) raporlanır.
- Yerel kararlılık: ilk 5 Jaccard; TreeSHAP için tohum çiftleri arası, LIME için aynı modelde tekrarlar
  arası, KernelSHAP için tekrarlar arası.
- Uyum: aynı modelde TreeSHAP–LIME ve KernelSHAP–LIME (ilk 5 Jaccard, |katkı| üzerinden Kendall τ);
  modeller arası (LightGBM, EBM, LR, MLP) yerel ve küresel uyum. Yorum eşikleri: Jaccard < 0,4 düşük,
  0,4–0,7 orta, > 0,7 yüksek.
- Sadakat: silme ve ekleme eğrileri. Değişkenler, modelin tahmin ettiği sınıfı destekleyen işaretli
  katkıya göre sıralanır. Silmede ilk k değişken eğitim medyanıyla değiştirilir (k = 0…min(10, p));
  eklemede tüm değişkenler medyandan başlar ve ilk k değişken gerçek değerine döner. Eğri altı alan
  tahmin edilen sınıfın olasılığı üzerinden. Karşılaştırma: TreeSHAP, LIME, küresel önem sırası, rastgele
  sıra (5 rastgele sıranın ortalaması). MLP'de KernelSHAP, LIME, rastgele.

**Ölçütler:**
- K2.1: LightGBM küresel önem sıralaması iki veri setinde, tohum ve bootstrap için ayrı ayrı W ≥ 0,8.
- K2.2: iki veri setinde de TreeSHAP'ın tohumlar arası yerel ilk 5 Jaccard'ı, LIME'ın tekrarlar arası
  Jaccard'ını ≥ 0,15 geçer.
- K2.3: iki veri setinde de TreeSHAP sırası silme alanında LIME'dan ve rastgeleden düşük, ekleme alanında
  yüksek (eşleştirilmiş Wilcoxon, Holm düzeltmeli p < 0,01).
- SHAP–LIME uyumu ve modeller arası uyum puanlanmaz, raporlanır.

**Yorum:** K2.1 ve K2.2 sağlanırsa "TreeSHAP tekrarlanabilir, LIME tek çalıştırmayla güvenilmez" sonucu
yazılır. K2.3 LIME lehine çıkarsa bu aynen raporlanır (sadakat ile kararlılık ayrışıyor demektir).

## 4. RQ3: Açıklamalar ve veri kalitesi
- **3a, sistemik ölü değişkenler:** hazır 2020 dosyalarında testte ölü değişken sayısı (Aşama 0),
  modelin kazanç öneminin testte ölü değişkenlere düşen payı, ve hazır dosyalarda GBM ile LR AUC'si.
  Raporlanır.
- **3b, gerçek 2020 çöküşünde yerelleştirme** (`featuresAbs_0`…`_3`, devamsızlık hedefi, eğitimden 60.000 satır):
  - Gerçek neden: son eğitim haftasının dağılımından tek tek geri yüklenince test AUC'sini ≥ 0,01
    artıran değişkenler (pilot T7 tanımı).
  - Açıklama tabanlı yöntemler: SHAP kayması (TreeSHAP Wasserstein), Explanation Shift (SHAP uzayında
    ayırıcı sınıflandırıcının önemi).
  - XAI'siz rakipler: KS, KS × kazanç önemi, PSI × kazanç önemi, adversarial validation önemi ve
    "testte sabit mi × kazanç önemi" kuralı (veri mühendisinin basit kontrolü).
  - Ölçüler: precision@k (k = min(5, gerçek neden sayısı)), ilk 5 çıkarılıp yeniden eğitilince AUC kazancı.
    Tespit sinyalleri (tahmin skoru PSI'si, adversarial AUC) raporlanır.
  - K3.1: SHAP kaymasının precision@k'sı 4 bölmenin ortalamasında KS × önemden ≥ 0,10 yüksek ve hiçbir
    bölmede düşük değil. Sağlanmazsa sonuç "başa baş / katkı yok" diye yazılır.
  - K3.2: SHAP kayması ilk 5'i çıkarılınca AUC 4 bölmenin en az 3'ünde ≥ 0,10 artar.
- **3c, etkileşim sızıntısı** (D1): hedefe XOR ile bağlı iki ikili değişken eklenir (A ⊕ B = y, olasılık
  1 − çevirme; çevirme ∈ {0,1; 0,2; 0,3; 0,4}; 10 tekrar). Tespit: SHAP küresel önem ilk 5'inde ikisi
  birden; tek değişkenli |AUC − 0,5| taraması; karşılıklı bilgi taraması; SHAP etkileşim değerlerinde
  en güçlü çiftin (A, B) olması.
  - K3.3: çevirme ≤ 0,2'de SHAP tespit oranı ≥ 0,8 ve tek değişkenli tarama ≤ 0,2.
- **3d, gereklilik filtresi** (D1; pilot T6, 5 tekrar × 3 sızıntı gücü): benzersiz bilgi taşıyan sızıntı
  (tek değişkenli AUC 0,65 / 0,70 / 0,80) ve `lvl`'nin gürültülü kopyası. SHAP ilk 5'indeki her değişken
  çıkarılıp yeniden eğitilir (eğitim ≤ 1981, doğrulama 1982–84); AUC kaybı ≥ 0,005 ise "gerekli".
  - K3.4: sızıntı ≥ %80 "gerekli", kopya ≥ %80 "fazlalık".

**Yorum:** K3.1 sağlanmazsa makalede "açıklamaların veri hatası bulmada katkısı, basit önem ağırlıklı
kontrollere göre sınırlı" denir ve açıklamaların değer kattığı yerler (etkileşim sızıntısı, çöküşü
açıklama, gereklilik) ayrıca gösterilir.

## 5. RQ4: Adalet
**Modeller:** D1 (LightGBM, ayrıca EBM) ve D3 (LightGBM), RQ1 ayarlarıyla, tohum 0.
**Gruplar:** D1: cinsiyet (kadın / erkek), ırk (beyaz / beyaz olmayan). D3: cinsiyet (`sexo_F` / `sexo_M`),
yaş (≥ 40 / < 40; ikincil: < 25 / ≥ 25).
**Karar kuralı:** eğitimdeki pozitif oranı kadar kişi seçilir (eşik = eğitim skorlarının ilgili yüzdeliği).
Tanı için ikinci kural: test seçilme oranı test pozitif oranına eşitlenir.
**Ölçümler:** seçilme oranı farkı (DP), doğru pozitif oranı farkı (EO), yanlış pozitif oranı farkı, grup
başına AUC, grup başına kalibrasyon (ortalama tahmin − gözlenen oran, ECE). Farklar "grup 1 − grup 0"
(kadın − erkek, beyaz − beyaz olmayan, ≥ 40 − < 40). Bootstrap güven aralıkları; çoklu karşılaştırma
için Bonferroni düzeltmeli aralık da verilir (D1 ve D3'teki tüm grup × DP/EO karşılaştırmaları).
**SHAP ayrıştırması:** gruplar arası ortalama log-odds farkı = Σ_j (ort. φ_j(g1) − ort. φ_j(g0)); en büyük
5 katkı, korunan özelliğin kendi payı ve vekil (proxy) payı.

**Ölçütler:**
- K4.1: en az bir grup × (DP veya EO) için |fark| ≥ 0,03 ve Bonferroni düzeltmeli aralık 0'ı içermez.
- K4.2 (farkındalıksızlık): korunan özellik çıkarılıp yeniden eğitilince |EO| en az %50 düşer ve AUC kaybı
  ≤ 0,01. Sağlanmazsa fark vekil değişkenler üzerinden sürüyor demektir.
- K4.3 (giderme): (i) farkındalıksızlık, (ii) yeniden ağırlıklandırma (Kamiran–Calders), (iii) son eğitim
  döneminde (D1: 1984, D3: 31 Mart) doğru pozitif oranlarını eşitleyecek şekilde ayarlanan grup eşikleri.
  En az biri |EO| ≤ 0,05 ve dengeli doğruluk kaybı ≤ 0,02 sağlar.
- K4.4 (eğitim penceresi duyarlılığı, D1 ırk): ≤ 1979, ≤ 1982, ≤ 1983 ve ≤ 1984 pencereleriyle eğitilen
  modeller 1985–88'de değerlendirilir. EO hem sabit eşikte hem eşitlenmiş seçilme oranında hesaplanır.
  Pencereler arası EO aralığı (en büyük − en küçük) eşitlenmiş seçilme oranında, sabit eşikteki aralığın
  ≤ %50'si ise duyarlılık **esas olarak eşik / kalibrasyon etkisi** sayılır. Değilse modelin gruba
  dayanması pencereyle değişiyor demektir (`white` SHAP farkı ile birlikte yorumlanır). Seçilme oranına
  göre EO eğrisi her pencere için çizilir.

**Yorum:** Farklar anlamlıysa, açıklamaların farkın kaynağını (doğrudan özellik mi, vekil mi) gösterip
göstermediği tartışılır. Hiçbir giderme yöntemi K4.3'ü sağlamazsa bu, İK uygulamaları için bir uyarı
olarak yazılır.

## 6. RQ5: Güvenilir karar
**Bölmeler:**
- D1: asıl eğitim ≤ 1983, kalibrasyon 1984, test 1985–88.
- D3: asıl eğitim 14 Şub – 14 Mar 2019 (30.000), kalibrasyon 31 Mar, test 14, 21, 30 Nisan.
- D4: asıl eğitim 14 Şub 2020, kalibrasyon 21 Şub, test 7, 14, 21, 31 Mart (29 Şubat ölü değişken
  hatası nedeniyle dışarıda).
**Model:** LightGBM; D1 ve D3'te RQ1 ayarları, D4'te pilot ayarları (ayar araması yapılmaz).
**Kalibrasyon:** ham, Platt, isotonic (kalibrasyon kümesinde). Test dönemi başına ECE (10 kutu), Brier, log kaybı.
**Conformal (α = 0,10, LAC skoru 1 − p̂_y):**
- S: standart split; eşik kalibrasyon kümesinden, tüm test dönemleri için sabit.
- R: kayan pencere; t dönemi için eşik t − 1 döneminin etiketlerinden (ilk test dönemi için kalibrasyon kümesi).
- W: ağırlıklı; t − 1'e kadar etiketi bilinen tüm dönemler, dönem yaşına göre 0,5^yaş ağırlıkla
  (ağırlıklı yüzdelik; Barber vd. 2023 tarzı).
- Her biri için sınıf koşullu (Mondrian) sürüm de raporlanır.
- Ölçüler: dönem başına kapsama, en kötü dönem kapsaması, ortalama küme boyutu, sınıf başına kapsama.

**Ölçütler:**
- K5.1: isotonic sonrası ECE, D1 ve D3'ün her test döneminde ≤ 0,05. D4 raporlanır.
- K5.2 (bulgu): S'nin kapsaması D1 ya da D4'ün en az bir test döneminde < 0,87.
- K5.3: R ya da W, üç veri setinin hepsinde en kötü dönem kapsaması ≥ 0,88 sağlar ve ortalama küme
  boyutu S'ye göre en fazla 0,15 artar.

**Yorum:** K5.2 ve K5.3 birlikte sağlanırsa "İK'de zamanla kayan değerlendirme ölçeklerinde standart
conformal yerine kayan pencere / ağırlıklı conformal kullanılmalı" önerisi yapılır. K5.3 sağlanmazsa
uyarlanmış yöntemlerin sınırı raporlanır.

## 7. Çıktılar
- Her RQ için `results/rqN_*.json`; makale tablo ve şekilleri `paper/tables/`, `paper/figures/`;
  İngilizce sonuç taslağı `paper/results_draft.md`.
- Zaman kalırsa (keşif amaçlı): BGH ayrılma hedefi, farklı eğitim pencereleri, 2020 serisinde RQ1.
