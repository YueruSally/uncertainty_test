# S10 selector diagnostics

<!-- experiment-guide:start -->
## Reading the S10 diagnostics

Each comparison uses two instances and three paired search seeds. The `1000` suffix denotes the independent evaluation panel. The `100` suffix denotes evaluation on the original optimisation scenarios.

| Experiment | Rows and columns | Interpretation |
|---|---|---|
| E1 · EV versus CCP without selectors | In [per-run results](PER_RUN.csv), select `arm=Enhanced_CCP`. Read `Enhanced_CCP_vs_Enhanced_EV_pct_1000` or `Enhanced_CCP_vs_Enhanced_EV_pct_100`. | Percentage change in P80 HV against `Enhanced_EV` for the same instance and seed. |
| E2 · Shared-CCP with the C gate disabled | In [per-run results](PER_RUN.csv), select `arm=Shared_C_off`. Read `HV_1000`, `vs_Table15_EV_pct_1000` and `C_replacement_pct`. | The percentage-change column uses the archived Table 15 Shared-EV baseline. `C_switches` and `C_calls` give the replacement count and its denominator. |

**Effect of disabling C in Shared-CCP.** Match each `Shared_C_off` row to the [archived Shared-CCP controls](reference/Table15_S10_controls.csv) by `instance` and `seed`. Select `combination=a80_80_80`, `statistic=P80` and `realisations=1000`. Compute `100 × (HV_1000 / hv − 1)`, where `hv` is the archived Shared-CCP value.

[Six-run means](SUMMARY.csv) · [Per-front HV verification](HV_AUDIT.csv) · [Initial search driver](scripts/original_run.py) · [Resumed search driver](scripts/resumed_run.py) · [Verification and summary script](scripts/verify_and_summarise.py)
<!-- experiment-guide:end -->

PER_RUN.csv contains the 18 diagnostic runs. SUMMARY.csv reports six-run means and the arithmetic mean of paired percentage changes for each panel. Panel 1000 is independent. Panel 100 uses the original optimisation scenarios.

HV_AUDIT.csv links each recomputed HV to a package-relative points file and the archived instance bounds. Table15_S10_controls.csv contains the twelve independent-panel reference rows in reference/. Original absolute paths in the run receipts identify their sources on server 41.

scripts/original_run.py and scripts/resumed_run.py are the exact server drivers. Re-executing the search drivers requires the original server archive. scripts/verify_and_summarise.py records the packaging checks.

Original run directory: <server>/uncertainty-learning-components/expanda/results/s10_diagnostic_resume_V3SxHK

Reference ZIP: <server>/freight_verified_vulZqn/freight_reproduction_m002_cv1000.zip

Archived bounds SHA-256: 4d15a956380660ece4e9ef7a3f0f0e59acc975cdbcd24887a34d368fa5f0d2ed
