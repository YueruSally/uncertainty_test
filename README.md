# Freight optimisation reproduction

<!-- experiment-guide:start -->
## Experiment guide

| Manuscript | Experiment | Results |
|---|---|---|
| Table 9 | Algorithm performance on the development instances | [development_performance.csv](freight_reproduction/results/tables/development_performance.csv) |
| Table 10 | Generalisation to S9–S11 | [generalisation_performance.csv](freight_reproduction/results/tables/generalisation_performance.csv) · [generalisation_contrast.csv](freight_reproduction/results/tables/generalisation_contrast.csv) |
| Table 11 | Sensitivity to the coefficient of variation | [cv_sensitivity.csv](freight_reproduction/results/tables/cv_sensitivity.csv) · [cv_water_change.csv](freight_reproduction/results/tables/cv_water_change.csv) |
| Table 12 | Algorithm performance on the previous and expanded networks | [network_performance.csv](freight_reproduction/results/tables/network_performance.csv) |
| Table 13 | Use of the added links in the expanded network | [network_expansion.csv](freight_reproduction/results/tables/network_expansion.csv) |
| Table 14 | Coverage of the objective bounds and on-time delivery | [coverage_1000.csv](freight_reproduction/results/tables/coverage_1000.csv) |
| Table 15 | Comparison of EV, CCP and worst-case formulations | [formulations_1000.csv](freight_reproduction/results/tables/formulations_1000.csv) · [formulations_S10_intervals.csv](freight_reproduction/results/tables/formulations_S10_intervals.csv) |
| Table B.1 | Changes in objective bounds across confidence levels | [confidence_changes_S0.csv](freight_reproduction/results/tables/confidence_changes_S0.csv) · [confidence_changes_S10.csv](freight_reproduction/results/tables/confidence_changes_S10.csv) · [confidence_changes_S7.csv](freight_reproduction/results/tables/confidence_changes_S7.csv) |
| Table B.2 | Minimum objective bounds | [minimum_bounds_S0.csv](freight_reproduction/results/tables/minimum_bounds_S0.csv) · [minimum_bounds_S10.csv](freight_reproduction/results/tables/minimum_bounds_S10.csv) · [minimum_bounds_S7.csv](freight_reproduction/results/tables/minimum_bounds_S7.csv) |
| Table B.3 | Changes in on-time delivery across confidence levels | [on_time_changes_1000.csv](freight_reproduction/results/tables/on_time_changes_1000.csv) |
| Table B.4 | Paired significance tests by batch group | [paired_significance_1000_m002.csv](freight_reproduction/results/tables/paired_significance_1000_m002.csv) |

### S10 selector diagnostics

| Experiment | Question | Results |
|---|---|---|
| E1 | How do EV and CCP compare under Enhanced NSGA-II with all selectors disabled? | [Summary](data/s10_diagnostics/SUMMARY.csv) · [Paired runs](data/s10_diagnostics/PER_RUN.csv) |
| E2 | How does disabling the crossover gate affect Shared-CCP? | [Comparison columns and controls](data/s10_diagnostics/README.md) · [HV audit](data/s10_diagnostics/HV_AUDIT.csv) |
<!-- experiment-guide:end -->

This package contains the experiment records, model checkpoints,
evaluation data and analysis scripts used to reproduce the numerical
results reported in the manuscript.

## Requirements and execution

Use Python 3.10. From the extracted `freight_reproduction`
directory, run the following commands.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r engine/code/requirements.txt
.venv/bin/python -B reproduce.py --out reproduced --reevaluate
```

The output directory must be new.

## Reproduction procedure

The reproduction script reconstructs the numerical results from
the included experiment records, final solution sets and evaluation
data. It recalculates the relevant hypervolume values, paired
percentage changes, confidence intervals and statistical tests.

The reconstructed tables are saved in `reproduced/tables/` and
checked against the corresponding reference tables in
`results/tables/`. Intermediate results are saved in
`reproduced/details/`.

The `--reevaluate` option recomputes the supported objective
evaluations using the stored solutions and uncertainty
realisations. Omitting this option uses the included evaluation
arrays and coverage counts for the statistical calculations.

No external spreadsheet is required to generate the result tables.
Search times are obtained from the original execution records.

## Manuscript results

The following files correspond to the numerical results reported
in the manuscript.

| Manuscript table | Output file |
|---|---|
| Table 9 | `development_performance.csv` |
| Table 10 | `generalisation_performance.csv` |
| Table 11 | `cv_sensitivity.csv` |
| Table 12 | `network_performance.csv` |
| Table 13 | `network_expansion.csv` |
| Table 14 | `coverage_1000.csv` |
| Table 15 | `formulations_1000.csv` |
| Table B.1 | `confidence_changes_S0.csv`, `confidence_changes_S7.csv`, `confidence_changes_S10.csv` |
| Table B.2 | `minimum_bounds_S0.csv`, `minimum_bounds_S7.csv`, `minimum_bounds_S10.csv` |
| Table B.3 | `on_time_changes_1000.csv` |
| Table B.4 | `paired_significance_1000_m002.csv` |

## Experimental settings

Development performance is calculated from 54 matched runs per
method. Generalisation performance is calculated from 27 matched
runs per method. The final solution sets are evaluated using
independent sets of 100 and 1,000 realisations.

The single-component Transformer (M) experiment uses a mutation
threshold of 0.02. The joint supervised models use their
validation-selected component gates, as recorded in the
corresponding model configuration files.

The component validation diagnostic evaluates the three training
checkpoints at a fixed threshold of 0.05.

The coefficient-of-variation experiment uses 1,000 held-out
realisations for each of the nine settings.

## Supplementary records

Files ending in `archived` retain the original statistical
analysis for traceability. The manuscript comparison in Table B.4
uses `paired_significance_1000_m002.csv`, which corresponds to
the development experiment reported in Table 8.

## Method labels in the experiment files

| File label | Manuscript name |
|---|---|
| `BASE` or `Adapted NSGA-II` | Enhanced NSGA-II |
| `STANDARD` | Standard NSGA-II |
| `I_RULE` | Rule (I) |
| `C_RULE` | Rule (C) |
| `M_RULE` | Rule (M) |
| `I_LEARN` | Transformer (I) |
| `C_LEARN` | Transformer (C) |
| `M_LEARN` | Transformer (M) |
| `ICM_HEURISTIC` | Rule (I+C+M) |
| `ICM_INDEPENDENT` | Separate (I+C+M) |
| `ICM_SHARED_SUPERVISED` or `ICM Transformer (shared SL)` | Shared (I+C+M) |
| `ICM_TERMINAL_PPO` | Shared+PPO (I+C+M) |
| `ICM_RANDOM_RATE_CONTROLLED` | Random (I+C+M) |
