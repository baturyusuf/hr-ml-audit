# Auditing the machine-learning components of intelligent HR information systems

Analysis code, pre-registered analysis plan and aggregate results for the article

> Muhammed Yusuf Batur and Mehmet Göktürk. *Auditing the machine-learning components of intelligent HR
> information systems: accuracy, explanation reliability, data quality, fairness and uncertainty on two
> workforce datasets.* Manuscript submitted for publication.

The article audits prediction models for employee performance on two real workforce datasets. It covers
five research questions: accuracy and the price of interpretability (RQ1), explanation reliability (RQ2),
explanations as a data-quality tool (RQ3), fairness (RQ4) and reliable decisions under drift (RQ5). The two
datasets are the Baker–Gibbs–Holmström personnel records of a US firm (1969–1988) and weekly records of
agents in a Brazilian call centre (2019–2020).

## Contents

Everything is in `experiments/p1_main/`.

| File | Purpose |
|---|---|
| `ANALYSIS_PLAN.md` | Pre-registered analysis plan with 18 pass/fail criteria (K1.1–K5.3) |
| `EXPLORATORY_PLAN.md` | Exploratory analyses E1–E5, specified after the main results were known |
| `p1common.py` | Data loaders, model factory and shared metrics |
| `s0_data_check.py` | Data audit (run before the plan was written) |
| `s2_rq1.py` … `s6_rq5.py` | Main analyses for RQ1–RQ5 (`s5b_…` is an exploratory interval analysis for RQ4) |
| `e1_…` … `e4_…`, `e3_e5_…` | Exploratory analyses E1–E5 |
| `s7_paper.py` | Writes the tables (Markdown, CSV) and figures (PNG, PDF) used in the article to `paper/` |
| `results/*.json` | Aggregate results behind every number in the article |

The plans and the code comments are in Turkish. The 18 criteria and their outcomes
are given in English in Online Resource 1 of the article (Table S1).

## Pre-registration

This repository contains the files released with the article. The analysis history is kept in the
authors' private working repository.

- `ANALYSIS_PLAN.md` was committed there before any RQ1–RQ5 analysis ran.
- The data audit (`s0_data_check.py`) ran before the plan was written. The plan records what the audit
  found.
- The exploratory analyses were specified and run after the main results were known.

The plan was committed to version control but not lodged with an external registry.

## Data (not included)

Neither dataset is redistributed here.

- **BGH personnel records.** Baker, Gibbs and Holmström, *The Internal Economics of the Firm: Evidence From
  Personnel Data*, Research Data Center of IZA (IDSC), <https://doi.org/10.15185/bgh.1>.
  - Access is by request and under an academic-use licence that forbids attempts to identify the firm or
    its employees.
  - Place the public-use file at `data/bgh_iza/public/BGH data for public use.dta`.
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
```

- Intermediate predictions are cached in `experiments/p1_main/cache/` and are not tracked.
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
