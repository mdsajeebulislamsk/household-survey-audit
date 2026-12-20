# Decision-support rules for budget-constrained household survey planning in Bangladesh

This repository accompanies the retrospective survey audit of the BRAC–LSE panel. It includes the original modelling workflow adapted from the research notebooks, aggregate reference tables, and scripts for additional evaluations. It excludes household records, individual predictions, survey identifiers and model weights.

## Check the published tables without microdata

Run `python check.py` from this directory using Python 3.12. The check uses only the standard library. It recomputes all 48 equally weighted scores from the four outcome errors for each of 24 predictors and two protocols. See `reference/` for the original aggregate results. The independent computations in `results/` use regenerated predictions and separate rolling evaluations.

## Data and environment

1. Obtain **5-wave panel (2007–2018)** for all ultra-poor households from the [BRAC–LSE data portal](https://braclseultrapovertyenvironment.org/data) under the provider's terms. Save the unmodified Stata file locally as `private/panel.dta`. Use the portal's questionnaires to interpret roster responses. Never commit the private directory.
2. Obtain [TabPFN-v2 regression weights](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/tree/4972a65a1b30806315c6f92499959ffbfc69a673) under the model provider's terms. Save `tabpfn-v2-regressor-v2_default.ckpt` from that revision as `private/model.ckpt`. Input digests are checked in panel.py and forward.py.
3. In a clean Python 3.12 environment install PyTorch 2.5.1 with CUDA 12.4 for compatible NVIDIA hardware, then run `python -m pip install -r requirements.txt`. The original training environment is documented separately in reference/initial_environment.json. Record GPU and package versions for comparisons. Do not expect bitwise equivalence across devices or numerical libraries. The original summary counted 589 negative land estimates, while the targeted replication counted 582. The paired floor comparison uses the replication only. Both rankings identified 34 cases among 182.
4. Run all commands from the repository root. Use a fresh private output directory for each experiment. The programs generate local files containing household data, including run manifests. Keep these private.

## Additional evaluations

```sh
python forward.py
python audit.py
python blocked.py
```

- `panel.py` reads the Stata metadata and selects source fields. See read_panel for the variable map and documented handling of missing responses. It aggregates earnings, livestock sales, poultry sales, savings, loans, land and food energy. The included CPI series is World Bank FP.CPI.TOTL for Bangladesh. Money is expressed in 2018 BDT. The original branch, location and household number determine the split with seed 20261016. Transformations and training windows are fitted on the relevant history.
- `forward.py` regenerates the two relevant TabPFN-v2 forward targets from data through 2014 with seeds 11, 29 and 47, two estimators and batches of 256. No recursion is needed for a single wave. Each target is fitted separately. `audit.py` averages predictions in original units, checks alignment and compares raw and floored land amounts. The pre-2018 threshold is frozen at 1067.159056514206 BDT.
- For 909 observed earnings outcomes the budget is 182. Each of four allocations uses 10,000 simple random draws without replacement from outside a fixed priority list. A hit in an audit of size m from N represents N/m cases in that pool, including the hit itself. Error is measured against the actual cases left after both stages. The code also computes exact hypergeometric benchmarks. These simulations condition on the observed sample and fixed rankings.
- `blocked.py` partitions 40 branches into five disjoint groups and repeats estimation for 2009→2011, 2011→2014 and 2014→2018. Compare median, persistence, ridge and single-seed TabPFN-v2 forecasts on the same earnings sample within each split. Weight fold MAEs by n. Recompute the training quantile within each fold. Round the 20% budget up within each fold and compare TabPFN-v2 and ridge case counts with expected random yield. The branch analysis tests geographic transfer within this cohort. Earlier test inspection still precludes a prospective interpretation.

## Original 24-predictor workflow

These scripts adapt the archived notebook, CUDA selection cell, evaluation cell and follow-up analyses. They require more resources than the targeted evaluations. The benchmark retrieves the pinned weights using the Hugging Face client. Run `python benchmark.py`, then substitute the directory printed at startup for RUN_DIR below.

```sh
python followup.py RUN_DIR
python closure.py RUN_DIR
```

The first stage fits conventional benchmarks, attention and ablations. The second stage adds matched neural objectives and architectures, constants, paired comparisons, subgroup checks and ADASYN. The last stage checks measurement and computes rankings with boundary ties. Use a clean directory to avoid mixing cached results. These scripts preserve the historical workflow. The full training campaign was not repeated for the revision. The original aggregate results remain separate from the newly executed analyses.

## Scope

All evaluations are exploratory. A low-earnings proxy is not a programme eligibility decision. The audit simulation assumes complete response in the observed evaluation frame. See VALIDATION.md for an independent evaluation design.
