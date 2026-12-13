# Freight optimisation reproduction

Use Python 3.10. From the extracted freight_reproduction directory, install the pinned dependencies into a new virtual environment and run the table checks.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r engine/code/requirements.txt
.venv/bin/python -B reproduce.py --out reproduced --reevaluate
```

The command rebuilds the result tables under `reproduced/tables` and compares every reported field with `results/tables`. `reproduced/details` contains the pair, run and selection records. The output directory must be new. Omit `--reevaluate` to use the included per-plan evaluation arrays and coverage counts.

Development performance uses the single-component Transformer mutation gate at 0.02, 54 matched final fronts, and the independent 100- and 1,000-realisation P80 evaluations. Search time uses recorded optimisation seconds. Component validation uses the original validation states, three checkpoints, and the fixed 0.05 threshold for the diagnostic. The S0 coefficient-of-variation study uses 1,000 held-out realisations in each of nine settings.

The 1,000-realisation significance file ending in `m002` uses the development performance panel. The significance files ending in `archived` reproduce the separate original inference panel using its saved decimal HV values and original mutation gate. Each filename identifies the analysis used. The confidence and formulation tables use the original matched runs and instance-specific HV bounds.
