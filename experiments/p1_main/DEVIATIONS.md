# Deviations from the analysis plan

The pre-registered plan (`ANALYSIS_PLAN.md`; English translation in `ANALYSIS_PLAN.en.md`) requires every
deviation forced by an error or by run time to be recorded with its justification. This file is that record.
The same information is given in Online Resource 1 of the article (Section S9).

## Deviation from the plan

**EBM bootstrap refits (RQ2, plan §3).**

- **Plan.** The global stability of the EBM term importances is measured across five bootstrap samples of the
  training data.
- **Problem.** On D3 the EBM refits on bootstrap samples did not finish in reasonable time. EBM holds out part
  of its training data for early stopping. Duplicated rows fell into both parts, so the validation loss kept
  improving and early stopping never triggered.
- **Change.** EBM bootstrap refits use multinomial sample weights on the unique rows: each row is weighted by the
  number of times it was drawn. This gives the same bootstrap distribution without duplicated rows. LightGBM
  bootstrap refits keep duplicated rows as planned, because LightGBM has no internal validation split.
- **Effect.** The first BGH value (W = 0.962), computed with duplicated rows, was discarded. The EBM rows of
  the reliability results use the weighted refits. No pass/fail criterion depends on them: K2.1 concerns
  LightGBM.

## Change relative to the pilot study (part of the plan)

The pilot study (`../pilot/`) trained the call-centre models on the 2020 weeks ending 31 January to 21 February
and tested them on the week ending 29 February. The data audit (`s0_data_check.py`) ran before the plan was
written. It found 64, 67 and 43 constant features in the weeks ending 31 January, 7 February and 29 February
2020, against 10–14 in the other 2020 weeks. The plan therefore made the 2019 series (D3) the main call-centre
dataset and used the 2020 series (D4) only for the data-quality (RQ3) and uncertainty (RQ5) analyses. The plan
records this change in §1, so it is not a deviation from the plan.

## Choices the plan allowed

- **D1 tuning.** D1 was tuned on the validation years 1983–84, as specified in §1. The previous-year rating is
  missing for 95% of the 1983 records, because ratings are sparse in 1982.
- **KernelSHAP on D3.** KernelSHAP used 1,000 coalition samples per instance on D3, the reduction the plan
  allows for run time (§3). On D1 it used the planned 2,048 + 2p.
