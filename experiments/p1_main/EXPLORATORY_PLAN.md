# Keşif amaçlı analizler (E1–E5): plan

**Yazılma:** 2026-12-01 09:35, analizler çalıştırılmadan önce. Bu analizler ön kayıtta (`ANALYSIS_PLAN.md`)
yoktu; ana analizlerin sonuçları görüldükten sonra eklendi. Bu yüzden **geçme ölçütü yoktur**; sonuçlar
betimsel olarak ve "keşif amaçlı" etiketiyle raporlanır. Ana analizlerin ayarları (`results/rq1_params.json`)
değiştirilmeden kullanılır; yeni ayar araması yalnızca E4'te (yeni hedef) yapılır.

| Kod | Soru | Yöntem | Çıktı |
|---|---|---|---|
| E1 | Terfi kararlarında (D2) grup farkı var mı? | RQ4 ile aynı: LightGBM (D2 ayarları), sabit eşik (eğitim pozitif oranı), DP / EO / YPO farkı, Bonferroni (4 karşılaştırma), SHAP ayrıştırması, farkındalıksızlık / yeniden ağırlıklandırma / grup eşikleri (1983'te ayarlı) | `results/e1_promo_fairness.json` |
| E2 | Çağrı merkezinde LIME ve KernelSHAP'ın kararsızlığı örneklem azlığından mı? | D3 LightGBM (tohum 0), 100 test örneği: LIME `num_samples` ∈ {1000, 2000, 5000, 10000}, 3 tekrar; ilk 5 Jaccard (tekrarlar arası ve TreeSHAP ile). D3 MLP, 20 örnek: KernelSHAP `nsamples` ∈ {500, 1000, 2000, 4000}, 2 tekrar. D1 için LIME aynı ızgara (karşılaştırma). | `results/e2_sample_size.json` |
| E3 | EBM'in bedeli ve model sıralaması zamanla sabit mi? | Kayan başlangıç: BGH en iyi not, eğitim ≤ t, test t + 1 (t = 1984…1987); çağrı merkezi 2019, eğitim önceki 4 temiz hafta (30.000 satır), test sonraki hafta (31 Mar, 14, 21, 30 Nis). 7 model, D1/D3 ayarları, tohum 0. Başlangıç başına AUC, EBM farkı, Friedman. | `results/e3_rolling_origin.json` |
| E4 | Ayrılma (bir yıl içinde şirketten çıkış) tahmini ve adaleti | BGH, `yrtoquit == 1`; değişkenler D2 ile aynı (bu yılın notu dahil). Eğitim ≤ 1983 (1984 boşluk), test 1985–87. 7 model, Optuna 15 deneme; EBM farkı; TreeSHAP küresel önem; ırk ve cinsiyet DP / EO. | `results/e4_exit.json` |
| E5 | COVID kırılmasında modeller nasıl bozuluyor? | D4: eğitim 14 ve 21 Şubat 2020, test 7, 14, 21, 31 Mart. 7 model, D3 ayarları (değişken kümesi farklı olduğu için ağaç ayarları aynen, EBM / LR aynı). Hafta başına AUC, EBM farkı. | `results/e5_covid_accuracy.json` |
