# Auditing the machine-learning components of intelligent HR information systems

Analysis code, pre-registered analysis plan, pilot study and aggregate results for the article

> Muhammed Yusuf Batur and Mehmet Göktürk. *Auditing the machine-learning components of intelligent HR
> information systems: accuracy, explanation reliability, data quality, fairness and uncertainty on two
> workforce datasets.* Manuscript submitted for publication.

The article audits prediction models for employee performance on two real workforce datasets. It covers
five research questions: accuracy and the price of interpretability (RQ1), explanation reliability (RQ2),
explanations as a data-quality tool (RQ3), fairness (RQ4) and reliable decisions under drift (RQ5). The two
datasets are the Baker–Gibbs–Holmström personnel records of a US firm (1969–1988) and weekly records of
agents in a Brazilian call centre (2019–2020).

## Contents

| Folder | Purpose |
|---|---|
| `experiments/pilot/` | Pilot study, run before the analysis plan was written; see its `README.md` |
| `experiments/p1_main/` | Main analyses (below) |

Main analyses, `experiments/p1_main/`:

| File | Purpose |
|---|---|
| `ANALYSIS_PLAN.md` | Pre-registered analysis plan with 18 pass/fail criteria (K1.1–K5.3) |
| `EXPLORATORY_PLAN.md` | Exploratory analyses E1–E5, specified after the main results were known |
| `ANALYSIS_PLAN.en.md`, `EXPLORATORY_PLAN.en.md` | English translations of the two plans |
| `DEVIATIONS.md` | Deviations from the plan, with their justification |
| `p1common.py` | Data loaders, model factory and shared metrics |
| `s0_data_check.py` | Data audit (run before the plan was written) |
| `s2_rq1.py` … `s6_rq5.py` | Main analyses for RQ1–RQ5 (`s5b_…` is an exploratory interval analysis for RQ4) |
| `e1_…` … `e4_…`, `e3_e5_…` | Exploratory analyses E1–E5 |
| `s7_paper.py` | Result tables (Markdown, CSV) and working figures; the tables of Online Resource 1 are built from them |
| `s8_article_figures.py` | Figures 1–6 of the article |
| `results/*.json` | Aggregate results behind every number in the article |

The plans were written in Turkish. The English translations are provided for readers; the Turkish originals
apply wherever the two differ. The 18 criteria and their outcomes are also given in Online Resource 1 of the
article (Table S1).

## Pilot study and pre-registration

This repository contains the files released with the article. The analysis history is kept in the
authors' private working repository.

- **Pilot study.** Before the plan was written, a pilot study tested the audit modules on both datasets
  against pass criteria fixed before each test was run. Its outcomes shaped the plan. The pilot's
  `README.md` lists each test, its result and the decision it led to.
- **Data audit.** The data audit (`s0_data_check.py`) also ran before the plan was written. The plan
  records what the audit found.
- **Pre-registration.** `ANALYSIS_PLAN.md` was committed in the working repository before any RQ1–RQ5
  analysis ran.
- **Deviations.** Deviations from the plan are listed in `DEVIATIONS.md` and in Online Resource 1
  (Section S9).
- **Exploratory analyses.** These were specified and run after the main results were known.

The plan was committed to version control but not lodged with an external registry.

## Data (not included)

Neither dataset is redistributed here.

- **BGH personnel records.** Baker, Gibbs and Holmström, *The Internal Economics of the Firm: Evidence From
  Personnel Data*, Research Data Center of IZA (IDSC), <https://doi.org/10.15185/bgh.1>.
  - The data were obtained from the IDSC under an academic-use licence that does not permit
    redistribution and forbids attempts to identify the firm or its employees.
  - IZA closed its Bonn institute at the end of 2025. At the time of this release the IDSC data repository
    was offline, and the IZA network is now coordinated by the Luxembourg Institute of Socio-Economic
    Research (LISER).
  - Researchers who hold the public-use file should place it at
    `data/bgh_iza/public/BGH data for public use.dta`.
- **Call-centre records.** Oliveira, Torres and Moreira (2026), *A machine learning based pipeline for
  predicting performance of call center operators*, Systems and Soft Computing 8:200484,
  <https://doi.org/10.1016/j.sasc.2026.200484>.
  - The data are available from the authors' repository
    <https://github.com/josemctorres/ProjetoPredicaoDesempenho>.
  - Place its `Storage` folder at `data/brazil_callcenter/Storage/`.

## Running

The analyses were run with Python 3.13. Install the dependencies:

```
pip install -r requirements.txt
```

Then run the scripts from the repository root in this order. RQ2, RQ4 and RQ5 use the tuned settings that
RQ1 writes to `results/rq1_params.json`.

```
python experiments/pilot/pilot_audit.py
python experiments/pilot/pilot_data_quality.py
python experiments/p1_main/s0_data_check.py
python experiments/p1_main/s2_rq1.py
python experiments/p1_main/s3_rq2.py
python experiments/p1_main/s4_rq3.py
python experiments/p1_main/s5_rq4.py
python experiments/p1_main/s5b_rq4_window_ci_exploratory.py
python experiments/p1_main/s6_rq5.py
python experiments/p1_main/e1_promo_fairness.py
python experiments/p1_main/e2_sample_size.py
python experiments/p1_main/e3_e5_rolling_covid.py
python experiments/p1_main/e4_exit.py
python experiments/p1_main/s7_paper.py
python experiments/p1_main/s8_article_figures.py
```

- Intermediate predictions are cached in `experiments/p1_main/cache/` and are not tracked.
- Tables and figures are written to `paper/`, which is not tracked.
- Result files contain aggregate statistics only, never row-level data.

## Use of generative AI

The article states (Section 4.9, "Use of generative AI"):

> The authors designed and directed the study. They defined the research topic and its scope, selected the
> two datasets and obtained access to them, chose the study design among the alternatives considered, and
> made the decisions at each stage, including the primary data series, the exploratory analyses and the
> interpretation of the results. Claude Opus 5.5 (Anthropic), a large language model and the only
> generative AI tool used, assisted under the authors' supervision: it drafted the analysis plan, wrote and
> ran the analysis code, drafted the manuscript text and checked the references against bibliographic
> databases. Every reported number was checked against the version-controlled result files. The authors
> reviewed the analyses and the text, directed their revisions and take full responsibility for the
> content.

## Licence

The code is released under the Apache License 2.0 (`LICENSE`). The licence does not cover the datasets,
which remain subject to their providers' terms.
