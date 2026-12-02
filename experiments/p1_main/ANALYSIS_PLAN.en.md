# Main analyses: pre-registered analysis plan (English translation)

> English translation of `ANALYSIS_PLAN.md`. The Turkish original is the pre-registered version and applies
> wherever the two differ. Deviations that the plan asks to record in the working log are listed in
> `DEVIATIONS.md`.

**Written:** 2026-11-30, 23:25–23:45. Written before any of the research questions was run and committed in
this form. The criteria will not be changed after the results are seen. Every analysis added later will be
labelled "exploratory". Deviations from the plan that become necessary (errors, run time) will be recorded with
their justification in the working log.

Working title: *An explanation-centred audit of employee performance models: accuracy, explanation
reliability, data quality and fairness on two real workforce datasets* (target: Intelligent Data Analysis).

## 0. General rules
- Seeds: 0–4. Bootstrap: B = 1000, resampling with replacement, percentile 95% confidence interval. Differences
  between two models use the same resample indices (paired bootstrap).
- Primary performance measure: ROC AUC. Additional measures: PR AUC, Brier score, log loss.
- Result files (`results/*.json`) contain summary statistics only. Row-level predictions are kept in the
  `cache/` folder, which is not tracked by git.
- If a model or a step fails, at most two fixes are attempted; otherwise that model or step is left out and
  recorded in the log.

## 1. Datasets and splits
| Code | Data | Target | Training | Validation (tuning) | Test |
|---|---|---|---|---|---|
| D1 | BGH, `titleok == 1`, rows with a rating | Top rating in the same year (`rating == 1`) | ≤ 1984 | inner training ≤ 1982, validation 1983–84 | 1985, 86, 87, 88 |
| D2 | BGH, rows with a rating whose next year is observed | Promotion next year (next year's `promoted > 0`) | ≤ 1983 (1984 gap year) | inner training ≤ 1982, validation 1983 | 1985, 86, 87 |
| D3 | Call centre 2019, weekly G1 | `grupo_g1_periodo_binario` | 14, 21, 28 February; 14, 31 March 2019 (random subsample of 30,000 rows, seed 0) | inner training 14 Feb – 14 Mar (30,000), validation 31 Mar (10,000) | 14, 21, 30 April 2019 (all rows) |
| D4 | Call centre 2020, weekly G1 | same | 14 and 21 February 2020 | – | 7, 14, 21, 31 March 2020 (COVID-19 break) |

- **D1 features** (as in the pilot, 22): age, years of education, level, years at the firm, years at the level,
  years in the job title, female, white, year, firm-wide average salary increase (`cosalinc`, year level), last
  year's rating, function dummies. **D2:** the same features plus this year's rating.
- **D2 gap year:** the labels of the 1984 rows come from the 1985 promotions; they are removed from training so
  that they do not overlap with the test period.
- **D3/D4 feature filter:** features that are constant ("dead") in the training window or in any test week are
  removed, and their list is reported.
- **Change relative to the pilot (justified):** the pilot trained on 31 January – 21 February 2020 in the call
  centre and tested on 29 February. In Stage 0 a dead-feature defect was found in three of these weeks (64, 67
  and 43 dead features; 10–14 in clean weeks). The main call-centre dataset is therefore D3 (2019, a normal
  period; the defective week of 21 March 2019 and weeks with fewer than 1000 rows excluded). The 2020 series is
  used, as D4, only for drift (RQ5) and data quality (RQ3).
- The call-centre training files contain no employee identifier; employee-grouped CV is done on BGH only.

## 2. RQ1: Accuracy and the price of interpretability (D1, D2, D3)
**Models:** LR (L2; median imputation with missing-value indicators, scaling), ordered logit (D1 only; ratings
1–5, P(rating = 1); statsmodels), EBM (interpret 0.7.8), RF, LightGBM, XGBoost, CatBoost, MLP (sklearn).

**Hyperparameter search:** Optuna TPE (seed 0), 25 trials or 6 minutes per model and dataset (whichever comes
first); objective: validation AUC.
- LR: C ∈ [1e-3, 10] (log).
- EBM: `interactions` ∈ {0, 10, 25}, other settings at their defaults. (It receives less tuning than the black
  boxes; this bias works against the EBM and is conservative for H1b.)
- RF: 300 trees; `max_depth` ∈ {None, 4–30}, `min_samples_leaf` 1–100 (log), `max_features` 0.05–0.6.
- LightGBM: `num_leaves` 8–128, learning rate 0.01–0.2 (log), number of trees 100–1000, `min_child_samples`
  10–200, subsampling 0.5–1, column subsampling 0.3–1, `reg_lambda` 1e-3–10 (log).
- XGBoost (hist): depth 3–10, learning rate 0.01–0.2, number of trees 100–1000, subsampling 0.5–1, column
  subsampling 0.3–1, `min_child_weight` 1–20, `reg_lambda` 1e-3–10.
- CatBoost: depth 4–8, learning rate 0.01–0.2, iterations 200–1000, `l2_leaf_reg` 1–10.
- MLP: hidden layers {(64), (64, 32), (128, 64), (256, 128)}, `alpha` 1e-5–1e-2, learning rate 1e-4–1e-2;
  early stopping.
- With the best settings, each model is refitted on the full training data with 5 seeds. The test predictions
  are the mean over seeds; the standard deviation across seeds is reported separately.

**Measurements:** test AUC (overall and per test period), PR AUC, Brier score, log loss, training time; bootstrap
confidence intervals for AUC. The best black box is chosen by **validation** AUC (no selection on test data).
Friedman test: blocks = (dataset, test period) pairs (4 in D1, 3 in D2, 3 in D3; 10 in total), models = LR, EBM,
RF, LightGBM, XGBoost, CatBoost, MLP. Nemenyi critical difference at α = 0.05.
Employee-grouped CV: D1 and D2 with all years together, GroupKFold(5), best settings, seed 0.

**Criteria:**
- K1.1 (plausibility): the best model's test AUC is ≥ 0.78 on D1 and D3 and ≥ 0.75 on D2.
- K1.2 (price of interpretability): on at least two of the three datasets, AUC(best black box) − AUC(EBM)
  ≤ 0.01 **and** the upper bound of the paired bootstrap 95% interval of this difference ≤ 0.02.
- K1.3: Friedman p < 0.05 and the EBM's mean rank lies within the critical difference of the best mean rank.
- K1.4 (non-linearity): on at least two of the three datasets, AUC(EBM) − AUC(LR) ≥ 0.01. Reported.
- K1.5: the difference between the temporal test AUC and the grouped-CV AUC is reported (expected with drift:
  grouped CV higher).

**Interpretation:** if K1.2 is met, the recommendation "an interpretable model costs almost nothing in HR
decisions" is made. If the difference is ≤ 0.02 but the interval is wide, "a small price". If it is not met,
the price is reported as a number and the dataset on which the EBM falls behind is discussed. If the Friedman
test is not significant, the differences between models are taken as practically negligible.

## 3. RQ2: Reliability of explanations (D1, D3)
**Models:** LightGBM (TreeSHAP), MLP (KernelSHAP), EBM (its own local contributions; interaction terms are split
equally between their two features), LR (linear SHAP = coefficient × (x − training mean), in the scaled space).
The best settings from RQ1 are used.
**Instances:** 200 random test instances on D1 and 200 on D3 (seed 1). KernelSHAP: 100 instances on D1 and 40 on
D3; background of 50 cluster centres (k-means); 2·p + 2048 evaluations per instance (may be reduced to 1000 on D3
for run time). LIME: 2000 perturbations, 3 reruns (seeds 1, 2, 3).

**Measurements:**
- Global stability: Kendall's W of LightGBM's mean |SHAP| ranking across (a) 5 seeds and (b) 5 bootstrap
  samples of the training data. For the EBM's term importances, (b) is reported.
- Local stability: top-5 Jaccard; for TreeSHAP between pairs of seeds, for LIME between reruns on the same model,
  for KernelSHAP between reruns.
- Agreement: TreeSHAP–LIME and KernelSHAP–LIME on the same model (top-5 Jaccard, Kendall τ over |contribution|);
  local and global agreement between models (LightGBM, EBM, LR, MLP). Interpretation thresholds: Jaccard < 0.4
  low, 0.4–0.7 moderate, > 0.7 high.
- Faithfulness: deletion and insertion curves. Features are ordered by their signed contribution towards the
  class the model predicts. In deletion the first k features are replaced with their training medians
  (k = 0…min(10, p)); in insertion all features start at their medians and the first k features return to their
  true values. The area under the curve is computed on the probability of the predicted class. Compared orderings:
  TreeSHAP, LIME, global importance order, random order (mean of 5 random orders). For the MLP: KernelSHAP, LIME,
  random.

**Criteria:**
- K2.1: on both datasets, LightGBM's global importance ranking has W ≥ 0.8, separately for seeds and bootstrap.
- K2.2: on both datasets, TreeSHAP's local top-5 Jaccard across seeds exceeds LIME's Jaccard across reruns by
  ≥ 0.15.
- K2.3: on both datasets, the TreeSHAP ordering has a lower deletion area and a higher insertion area than LIME
  and random (paired Wilcoxon, Holm-corrected p < 0.01).
- SHAP–LIME agreement and agreement between models are reported, not scored.

**Interpretation:** if K2.1 and K2.2 are met, the conclusion "TreeSHAP is repeatable, LIME cannot be trusted from
a single run" is written. If K2.3 favours LIME, this is reported as such (faithfulness and stability diverge).

## 4. RQ3: Explanations and data quality
- **3a, systemic dead features:** number of features dead in the test week in the ready-made 2020 files
  (Stage 0), the share of the model's gain importance that falls on features dead in the test week, and the GBM
  and LR AUC on the ready-made files. Reported.
- **3b, localisation on the real 2020 collapse** (`featuresAbs_0`…`_3`, absenteeism target, 60,000 rows from
  training):
  - True cause: features that raise test AUC by ≥ 0.01 when restored one at a time from the distribution of the
    last training week (definition of pilot T7).
  - Explanation-based methods: SHAP shift (TreeSHAP Wasserstein), Explanation Shift (importance of a
    discriminating classifier in SHAP space).
  - Non-XAI competitors: KS, KS × gain importance, PSI × gain importance, adversarial-validation importance and
    the rule "constant in test × gain importance" (a data engineer's simple check).
  - Measures: precision@k (k = min(5, number of true causes)), AUC gain after dropping the top 5 and retraining.
    Detection signals (PSI of the prediction score, adversarial AUC) are reported.
  - K3.1: the precision@k of SHAP shift is ≥ 0.10 higher than that of KS × importance on average over the 4 splits
    and not lower on any split. If not met, the result is written as "on a par / no added value".
  - K3.2: dropping the SHAP-shift top 5 raises AUC by ≥ 0.10 on at least 3 of the 4 splits.
- **3c, interaction leak** (D1): two binary features linked to the target by XOR are added (A ⊕ B = y with
  probability 1 − flip; flip ∈ {0.1, 0.2, 0.3, 0.4}; 10 repetitions). Detection: both in the top 5 of SHAP
  global importance; univariate |AUC − 0.5| screening; mutual-information screening; (A, B) being the strongest
  pair in the SHAP interaction values.
  - K3.3: at flip ≤ 0.2 the SHAP detection rate is ≥ 0.8 and that of univariate screening ≤ 0.2.
- **3d, necessity filter** (D1; pilot T6, 5 repetitions × 3 leak strengths): a leak carrying unique information
  (univariate AUC 0.65 / 0.70 / 0.80) and a noisy copy of `lvl`. Each feature in the SHAP top 5 is dropped and the
  model is retrained (training ≤ 1981, validation 1982–84); an AUC loss ≥ 0.005 makes it "necessary".
  - K3.4: the leak is "necessary" in ≥ 80% and the copy "redundant" in ≥ 80% of the runs.

**Interpretation:** if K3.1 is not met, the article states that "the contribution of explanations to finding
data defects is limited compared with simple importance-weighted checks", and the places where explanations add
value (interaction leak, explaining the collapse, necessity) are shown separately.

## 5. RQ4: Fairness
**Models:** D1 (LightGBM, also EBM) and D3 (LightGBM), with the RQ1 settings, seed 0.
**Groups:** D1: gender (female / male), race (white / non-white). D3: gender (`sexo_F` / `sexo_M`), age (≥ 40 /
< 40; secondary: < 25 / ≥ 25).
**Decision rule:** as many people are selected as the positive rate in training (threshold = the corresponding
quantile of the training scores). Second rule, for diagnosis: the test selection rate is set equal to the test
positive rate.
**Measurements:** selection-rate gap (DP), true-positive-rate gap (EO), false-positive-rate gap, AUC per group,
calibration per group (mean prediction − observed rate, ECE). Gaps are "group 1 − group 0" (female − male, white −
non-white, ≥ 40 − < 40). Bootstrap confidence intervals; for multiple comparisons, Bonferroni-adjusted intervals
are also given (all group × DP/EO comparisons on D1 and D3).
**SHAP decomposition:** gap in mean log-odds between groups = Σ_j (mean φ_j(g1) − mean φ_j(g0)); the 5 largest
contributions, the share of the protected attribute itself and the proxy share.

**Criteria:**
- K4.1: for at least one group × (DP or EO), |gap| ≥ 0.03 and the Bonferroni-adjusted interval excludes 0.
- K4.2 (unawareness): when the protected attribute is removed and the model retrained, |EO| falls by at least
  50% and the AUC loss is ≤ 0.01. If not met, the gap persists through proxy features.
- K4.3 (mitigation): (i) unawareness, (ii) reweighing (Kamiran–Calders), (iii) group thresholds set to equalise
  true-positive rates on the last training period (D1: 1984, D3: 31 March). At least one achieves |EO| ≤ 0.05
  with a balanced-accuracy loss ≤ 0.02.
- K4.4 (training-window sensitivity, D1 race): models trained with the windows ≤ 1979, ≤ 1982, ≤ 1983 and ≤ 1984
  are evaluated on 1985–88. EO is computed both at the fixed threshold and at a matched selection rate. If the
  range of EO across windows (largest − smallest) at the matched selection rate is ≤ 50% of the range at the
  fixed threshold, the sensitivity is taken to be **mainly a threshold / calibration effect**. Otherwise the
  model's reliance on the group changes with the window (interpreted together with the SHAP gap of `white`). An
  EO curve against the selection rate is drawn for each window.

**Interpretation:** if the gaps are significant, it is discussed whether the explanations show the source of the
gap (the attribute itself or a proxy). If no mitigation meets K4.3, this is written as a warning for HR practice.

## 6. RQ5: Reliable decisions
**Splits:**
- D1: proper training ≤ 1983, calibration 1984, test 1985–88.
- D3: proper training 14 Feb – 14 Mar 2019 (30,000), calibration 31 Mar, test 14, 21, 30 April.
- D4: proper training 14 Feb 2020, calibration 21 Feb, test 7, 14, 21, 31 March (29 February excluded because of
  the dead-feature defect).
**Model:** LightGBM; RQ1 settings on D1 and D3, pilot settings on D4 (no hyperparameter search).
**Calibration:** raw, Platt, isotonic (on the calibration set). ECE (10 bins), Brier score and log loss per test
period.
**Conformal (α = 0.10, LAC score 1 − p̂_y):**
- S: standard split; threshold from the calibration set, fixed for all test periods.
- R: rolling window; the threshold for period t comes from the labels of period t − 1 (the calibration set for
  the first test period).
- W: weighted; all periods whose labels are known up to t − 1, weighted 0.5^age by the age of the period
  (weighted quantile; in the style of Barber et al. 2023).
- A class-conditional (Mondrian) version of each is also reported.
- Measures: coverage per period, worst-period coverage, mean set size, coverage per class.

**Criteria:**
- K5.1: ECE after isotonic calibration is ≤ 0.05 in every test period of D1 and D3. D4 is reported.
- K5.2 (finding): the coverage of S is < 0.87 in at least one test period of D1 or D4.
- K5.3: R or W achieves a worst-period coverage ≥ 0.88 on all three datasets, and its mean set size increases by
  at most 0.15 relative to S.

**Interpretation:** if K5.2 and K5.3 are met together, the recommendation "with evaluation scales that drift over
time in HR, rolling-window / weighted conformal should be used instead of standard conformal" is made. If K5.3 is
not met, the limits of the adapted methods are reported.

## 7. Outputs
- `results/rqN_*.json` for each RQ; the article's tables and figures in `paper/tables/` and `paper/figures/`;
  an English draft of the results in `paper/results_draft.md`.
- If time allows (exploratory): BGH exit target, different training windows, RQ1 on the 2020 series.
