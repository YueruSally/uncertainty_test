# Freight optimisation reproduction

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
| Table 8 | `development_performance.csv` |
| Table 9 | `generalisation_performance.csv` |
| Table 10 | `cv_sensitivity.csv` |
| Table 11 | `network_performance.csv` |
| Table 12 | `network_expansion.csv` |
| Table 13 | `coverage_1000.csv` |
| Table 14 | `formulations_1000.csv` |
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
