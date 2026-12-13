# S0 CV sensitivity

Run `python3 -B code/cv_replay.py reproduced` from this directory with NumPy installed. The output directory must be new. The archive includes the plan-level P80 values, paired run records, instance-specific HV bounds and source digests. The calculation uses the first 1,000 of the original 5,000 held-out realisations in every setting, two instances and three paired search seeds. Intervals use 50,000 hierarchical bootstrap draws. Cost is expressed in thousand USD, emissions in tonnes of CO2 and makespan in hours.

To repeat the objective evaluation with access to the original experiment store, use a new directory and run `python3 -B code/reevaluate_cv.py /path/to/expanda /path/to/new_output`.
