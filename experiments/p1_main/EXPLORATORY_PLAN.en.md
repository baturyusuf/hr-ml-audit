# Exploratory analyses (E1–E5): plan (English translation)

> English translation of `EXPLORATORY_PLAN.md`; the Turkish original applies wherever the two differ.

**Written:** 2026-12-01 09:35, before the analyses were run. These analyses were not in the pre-registration
(`ANALYSIS_PLAN.md`); they were added after the results of the main analyses were seen. They therefore have **no
pass criteria**; their results are reported descriptively and labelled "exploratory". The settings of the main
analyses (`results/rq1_params.json`) are used unchanged; a new hyperparameter search is run only in E4 (new
target).

| Code | Question | Method | Output |
|---|---|---|---|
| E1 | Are there group gaps in promotion decisions (D2)? | As in RQ4: LightGBM (D2 settings), fixed threshold (training positive rate), DP / EO / FPR gaps, Bonferroni (4 comparisons), SHAP decomposition, unawareness / reweighing / group thresholds (fitted on 1983) | `results/e1_promo_fairness.json` |
| E2 | Is the instability of LIME and KernelSHAP in the call centre due to too few samples? | D3 LightGBM (seed 0), 100 test instances: LIME `num_samples` ∈ {1000, 2000, 5000, 10000}, 3 reruns; top-5 Jaccard (across reruns and with TreeSHAP). D3 MLP, 20 instances: KernelSHAP `nsamples` ∈ {500, 1000, 2000, 4000}, 2 reruns. The same LIME grid for D1 (comparison). | `results/e2_sample_size.json` |
| E3 | Are the EBM's price and the model ranking stable over time? | Rolling origin: BGH top rating, training ≤ t, test t + 1 (t = 1984…1987); call centre 2019, training on the previous 4 clean weeks (30,000 rows), test on the next week (31 Mar, 14, 21, 30 Apr). 7 models, D1/D3 settings, seed 0. AUC per origin, EBM gap, Friedman test. | `results/e3_rolling_origin.json` |
| E4 | Predicting exit (leaving the firm within one year) and its fairness | BGH, `yrtoquit == 1`; the same features as D2 (including this year's rating). Training ≤ 1983 (1984 gap), test 1985–87. 7 models, Optuna 15 trials; EBM gap; TreeSHAP global importance; race and gender DP / EO. | `results/e4_exit.json` |
| E5 | How do models degrade at the COVID-19 break? | D4: training 14 and 21 February 2020, test 7, 14, 21, 31 March. 7 models, D3 settings (tree settings unchanged because the feature set differs; EBM / LR the same). AUC per week, EBM gap. | `results/e5_covid_accuracy.json` |
