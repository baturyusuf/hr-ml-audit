# Pilot study

Before the analysis plan of the main study (`../p1_main/ANALYSIS_PLAN.md`) was written, a pilot study checked
each audit module on both datasets. Every test had a pass criterion fixed before it was run. The outcomes were
then used to design the main analyses: which questions to test, against which baselines, on which data and with
which criteria. The main results do not rest on the pilot. Its results are released so that each step from the
pilot to the plan can be traced.

## Files

| File | Content |
|---|---|
| `pilot_common.py` | Data loaders and the LightGBM and TreeSHAP helpers shared by both scripts |
| `pilot_audit.py` | Part 1, feasibility of the audit modules: tests A–D |
| `pilot_data_quality.py` | Part 2, explanations as a data-quality tool: tests T1, T2, T6 and T7 |
| `results/pilot_audit.json` | Results of Part 1 |
| `results/dq_t1_real_defect.json` … `dq_t7_baselines.json` | Results of Part 2, one file per test |

Each result file records the measured values and whether the criterion was met.

## Running

The pilot uses the environment and data locations of the main analyses (see the main `README.md`). Run from
the repository root:

```
python experiments/pilot/pilot_audit.py
python experiments/pilot/pilot_data_quality.py
```

A single Part 2 test can be run on its own, for example `python experiments/pilot/pilot_data_quality.py T7`.
On a desktop computer Part 1 takes about 1 minute and Part 2 about 8 minutes.

## Data

- **BGH, top rating.** Rows with a valid job title (`titleok == 1`) and a rating. The target is the top
  rating (`rating == 1`) in the same year. There are 22 features: age, years of education, level, years at the
  firm, at the level and in the job title, female, white, year, the firm-wide salary increase (`cosalinc`), last
  year's rating and function dummies. Training covers ≤ 1984 (23,560 rows) and testing ≥ 1985 (16,293 rows, 28.4%
  positive).
- **Call centre, Part 1.** The 2020 weekly series with the G1 target (`grupoG1PeriodoBinario`). Training uses
  the weeks ending 31 January to 21 February 2020 (30,000 sampled rows) and testing the week ending 29 February
  (18,326 rows, 71.0% positive). Features that are constant in the training or the test weeks are removed,
  which leaves 250.
- **Call centre, Part 2.** The ready-made 2020 train–test splits of the data providers: `featuresAbs_0`–`_3`
  (absenteeism target) and `grupoG1PeriodoBinario_0`–`_2` (G1 target). At most 60,000 training rows are used.

No hyperparameters were tuned. LightGBM uses fixed settings (300 trees, learning rate 0.05, 31 leaves, at least 50
rows per leaf, row and column subsampling 0.8).

## Part 1: feasibility of the audit modules

| Test | Question | Criterion (fixed in advance) | Result | Outcome |
|---|---|---|---|---|
| A | Accuracy, and the cost of a glass-box model | Best test AUC ≥ 0.78 on both datasets, and EBM within 0.02 AUC of LightGBM on at least one | BGH: LightGBM 0.801, EBM 0.795, MLP 0.781, LR 0.773. Call centre: LightGBM 0.918, EBM 0.913, LR 0.901, MLP 0.893 | Met |
| B | Are explanations stable on BGH? | Kendall's W of the global TreeSHAP ranking across 5 seeds ≥ 0.8, and the local top-5 stability of TreeSHAP (across seeds) and LIME (across reruns) differs by ≥ 0.10 | W = 0.996. Mean top-5 Jaccard: TreeSHAP 0.861, LIME 0.393; agreement between the two 0.348 | Met |
| C | Group gaps at a fixed selection rate | At least one gap in selection rate (DP) or true-positive rate (EO) with absolute value ≥ 0.03 and a 95% bootstrap interval excluding 0; in addition, either the three largest SHAP contributions carry ≥ 50% of the log-odds gap between groups, or group thresholds halve the absolute EO with a balanced-accuracy loss ≤ 0.02 | BGH race (white − non-white): DP +0.155 [0.138, 0.170], EO +0.216 [0.170, 0.260]. BGH gender (female − male): EO −0.045 [−0.074, −0.017]. Call-centre gender: no significant gap. The race gap is carried by `lvl`, `white` and `lag_rating`, whose contributions exceed the total gap (119%) because other features offset them. Group thresholds, fitted on 1983–84 for a model trained without those years: EO +0.016 at the single threshold and −0.060 with group thresholds | Met (thresholds: not met) |
| D | Calibration and conformal coverage on a later period | Split-conformal coverage (α = 0.10) ≥ 0.87 on both datasets, and ECE ≤ 0.05 after isotonic calibration on both | BGH: coverage 0.849, mean set size 1.28, ECE 0.223 raw and 0.046 isotonic. Call centre: coverage 0.913, mean set size 1.14, ECE 0.017 raw and 0.022 isotonic | Not met |

Gaps are given with bootstrap 95% intervals (500 resamples). In D and in the threshold check of C, the
calibration period is the last part of the training data (BGH 1983–84, call centre the week ending 21 February).
The model is fitted on the rest.

## Part 2: explanations as a data-quality tool

| Test | Question | Criterion (fixed in advance) | Result | Outcome |
|---|---|---|---|---|
| T1 | On the 2020 absenteeism splits where LightGBM collapses, do shifts in TreeSHAP attributions point to the features behind the collapse? | On at least two collapsed splits (LightGBM AUC more than 0.05 below LR), dropping the five features with the largest SHAP shift and retraining raises AUC by ≥ 0.10. The result must also beat the ranking by input KS and come within 0.01 of the ranking by adversarial validation | Three splits collapsed (LightGBM 0.559, 0.442, 0.563; LR 0.745, 0.758, 0.748). Dropping the SHAP-shift top 5 gave 0.808, 0.756 and 0.740 (+0.25, +0.31, +0.18). Dropping the KS top 5 gave 0.604, 0.563 and 0.534; the adversarial top 5 gave 0.551, 0.551 and 0.468 | Met |
| T2 | Does SHAP importance find leaked features that univariate screening misses? | (1) Direct leak (univariate AUC 0.55–0.90): the SHAP detection rate rises with leak strength and lies strictly between 0.2 and 0.8 at one strength at least. (2) Interaction leak, two features that encode the target only jointly (XOR, label-flip rate 0.1–0.4): at flip rates ≤ 0.2 SHAP detects both in ≥ 80% of runs and univariate screening in ≤ 20% | (1) SHAP and univariate screening found the direct leak equally often: 0, 0, 1, 1, 1 and 1 at AUC 0.55–0.90, with no intermediate level. (2) SHAP detection rate 1.0 at flip 0.1 and 0.2, 0.8 at 0.3. Univariate screening: 0. In addition, `cosalinc` ranked third by SHAP but ninth by univariate screening, and dropping it changed test AUC by less than 0.001 | Partial ((2) met) |
| T6 | Can drop-and-refit separate a leak that carries unique information from a redundant copy of an existing feature? | Over 9 runs (3 seeds × leak AUC 0.65, 0.70, 0.80), the leak is necessary (validation AUC loss ≥ 0.005 when dropped) in ≥ 80% of runs and the noisy copy of `lvl` is redundant in ≥ 80% | The leak was necessary in 9 of 9 runs. The copy was redundant in 9 of 9, although it was in the SHAP top 5 in all of them. `cosalinc` was redundant in 8 of 9 | Met |
| T7 | Does SHAP-based localisation beat non-XAI drift statistics? | One SHAP variant, the same in every setting, exceeds the mean precision of the best non-XAI method by ≥ 0.15 in at least two of three settings | Table below. Largest margins: SHAP shift +0.07 and SHAP excess shift +0.13 (injected defects in BGH) | Not met |

T7 compares the last training period with the test period in three settings.

- **Real defect.** The four 2020 absenteeism splits. A feature counts as a culprit if resampling its test values
  from the last training week raises test AUC by ≥ 0.01. Precision is taken at k = min(5, number of culprits).
- **BGH, injected.** Three of the 20 most important features are set to 0 in the test period. The draw is repeated
  until AUC drops by ≥ 0.01 (5 repetitions), and 1985 is compared with the last training year. Precision is
  taken at 3.
- **G1, injected.** The same injection on the three 2020 G1 splits (2 repetitions each).

SHAP excess shift subtracts from each feature's SHAP shift the mean plus two standard deviations of its
period-to-period shifts in training. Explanation Shift is the importance of a classifier that separates the two
periods in SHAP space. Adversarial validation is the same classifier on the inputs.

Mean precision of localisation in T7:

| Setting | SHAP shift | SHAP excess shift | Explanation Shift | KS | KS × importance | PSI × importance | Adversarial |
|---|---|---|---|---|---|---|---|
| Real defect (4 splits) | 0.50 | 0.55 | 0.05 | 0.10 | **0.50** | 0.40 | 0.00 |
| BGH, injected (5) | 0.53 | 0.60 | 0.60 | **0.47** | 0.47 | 0.33 | 0.47 |
| G1, injected (6) | 0.67 | 0.89 | 0.67 | **0.89** | 0.72 | 0.83 | 0.83 |

Bold marks the best non-XAI method in each setting.

## From the pilot to the analysis plan

| Pilot outcome | Decision in the analysis plan |
|---|---|
| A: EBM came within about 0.005 AUC of LightGBM on both datasets, with untuned models | RQ1 tunes every model (LR, EBM, random forest, LightGBM, XGBoost, CatBoost and an MLP) on three tasks. It tests the price of interpretability with a tighter margin (0.01 AUC) and paired bootstrap bounds (K1.1–K1.4) |
| B: TreeSHAP was stable across seeds, LIME was not across reruns, and the two agreed little; tested on BGH only | RQ2 tests stability on both datasets, across seeds and bootstrap samples, with a margin of 0.15 between TreeSHAP and LIME (K2.1, K2.2). It adds deletion and insertion tests of faithfulness (K2.3) |
| C: a significant race gap, carried by `white` and by the proxies `lvl` and `lag_rating`. For a model trained without 1983–84, EO fell from +0.216 to +0.016. Group thresholds did not halve EO | RQ4 uses Bonferroni-adjusted intervals (K4.1) and tests removal of the protected attribute (K4.2). It compares three mitigations (K4.3) and measures how EO depends on the training window, at a fixed threshold and at a matched selection rate (K4.4) |
| D: on BGH, standard split-conformal coverage fell to 0.849 in a later period; isotonic calibration brought ECE to 0.046 | RQ5 measures coverage per test period for standard, rolling-window and weighted conformal prediction, with class-conditional versions (K5.2, K5.3). It checks isotonic ECE in every period (K5.1) |
| Data check after the pilot (`../p1_main/s0_data_check.py`): 64, 67 and 43 constant features in three of the 2020 weeks the pilot used, against 10–14 in other weeks | The main call-centre benchmark is the 2019 series (D3). The 2020 series (D4) serves only the data-quality and uncertainty analyses |
| T1: removing the SHAP-shift top 5 restored AUC on all three collapsed splits | RQ3a and RQ3b repeat this on all four 2020 absenteeism splits (K3.2) |
| T7: SHAP-based localisation did not clearly beat simple drift statistics | RQ3b tests SHAP shift against KS × importance with a margin of 0.10 (K3.1). It keeps Explanation Shift, PSI × importance and adversarial validation as competitors, adds the rule "constant in test × importance", and takes its definition of a culprit from T7 |
| T2: univariate screening found direct leaks as well as SHAP did; only SHAP found the interaction leak. `cosalinc` ranked high by SHAP without being needed | RQ3c tests only the interaction leak, with 10 repetitions, mutual-information screening and SHAP interaction values (K3.3) |
| T6: drop-and-refit separated the leak from the redundant copy | RQ3d keeps the necessity filter, with 5 repetitions (K3.4) |

The pilot was a design tool, not evidence for the article's claims. Two of its findings did not hold in the
main analyses with tuned models and the pre-registered splits:

- **BGH coverage.** Coverage fell to 0.849 in the pilot, but the worst-period coverage in RQ5 was 0.888.
- **Race gap in EO.** The gap was +0.216 in the pilot, but ranged from −0.03 to +0.12 across training windows
  and thresholds in RQ4.

## Notes on this release

- The scripts were consolidated for release from the code used during the pilot. With the same seeds they
  reproduce the original results. The one exception is the bootstrap intervals of test C: they now use 500
  resamples drawn with replacement, as specified before the pilot, where the original code drew 300
  subsamples. No outcome changed.
- Test labels follow the pilot protocol. Tests T3–T5 are not part of this release. They covered label-noise
  detection and further variants of shift localisation on synthetic defects, and the excess-shift score used
  in T7 was developed in them.
