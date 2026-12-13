"""Generate two replacement appendix tables from saved optimisation results only."""
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

EXP = Path.home() / "uncertainty-learning-components/expanda"
CONF = EXP / "transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1"
S10 = EXP / "joint_cm_runs/s10_report_repair/run_20261210T161349Z_X7crSw/report"
OUT = Path(sys.argv[1]).resolve()
CONFIGS = ("S0", "S7", "S10")
OBJECTIVES = ("cost", "emission", "makespan")
LEVELS = (.5, .8, 1.)
SEEDS = (993001, 993002, 993003)
DIVISORS = np.array([1000., 1e6, 1.])
HASHES = {}
START = time.monotonic()

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def retain(p):
    require(p.is_file(), "Missing source: " + str(p))
    HASHES[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p

def read(p):
    return json.loads(retain(p).read_text(encoding="utf-8-sig"))

def csv_read(p):
    with retain(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def csv_write(name, rows):
    with (OUT / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write(name, text):
    with (OUT / name).open("x", encoding="utf-8") as f:
        f.write(text)

def status(stage, **kw):
    p = OUT / "STATUS.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(stage=stage, pid=os.getpid(),
        elapsed_seconds=time.monotonic()-START, **kw), indent=2) + "\n")
    tmp.replace(p)

def tag(combo):
    return "a" + "_".join(str(round(100*x)) for x in combo)

def number(x):
    return "1" if x == 1 else str(x)

def signed(x):
    if round(x, 2) == 0:
        return "0.00"
    return ("$-$" if x < 0 else "+") + f"{abs(x):.2f}"

def cell(values):
    med, q1, q3 = values
    return f"{signed(med)} [{signed(q1)}, {signed(q3)}]"

def main():
    require(OUT.is_dir() and not (OUT / "STATUS.json").exists(),
            "Output directory missing or already used")
    status("reading_saved_fronts", completed=False)
    retain(Path(__file__).resolve())
    data, run_rows, paired_rows = {}, [], []
    combos = list(itertools.product(LEVELS, repeat=3))
    for combo in combos:
        t = tag(combo)
        variant = read(CONF / "variants" / t / "VARIANT_COMPLETE.json")
        for location in variant["evaluations"]:
            ev = read(Path(location))
            cfg = ev["configuration"]
            if cfg not in ("S0", "S7"):
                continue
            require(ev.get("completed") is True, "Incomplete evaluation record")
            instance = ev["instance"]
            for run in ev["runs"]:
                require(run["method"] == "ICM_SHARED_SUPERVISED", "Unexpected method")
                seed = int(run["seed"])
                front_path = Path(run["source"]["front_path"])
                front = read(front_path)
                require(isinstance(front, list) and len(front) > 0, "Invalid front")
                require(len(front) == int(run["final_plans"]), "Front size mismatch")
                vectors = np.asarray([[r["optimisation_objectives"][o]
                                       for o in OBJECTIVES] for r in front], dtype=float)
                require(vectors.shape == (len(front), 3) and np.isfinite(vectors).all(),
                        "Invalid objective values")
                minimum = vectors.min(axis=0)
                key = (cfg, combo, instance, seed)
                require(key not in data, "Duplicate run")
                data[key] = minimum
                run_rows.append(dict(configuration=cfg, combination=t,
                    instance=instance, seed=seed, final_plans=len(front),
                    minimum_cost_usd=float(minimum[0]),
                    minimum_emission_g=float(minimum[1]),
                    minimum_makespan_h=float(minimum[2]), source_front=str(front_path)))
        print("READ " + t, flush=True)
    expected = {(cfg, combo, f"joint-confirm-{cfg}-{i:03d}", seed)
                for cfg in ("S0", "S7") for combo in combos
                for i in (1, 2) for seed in SEEDS}
    require(set(data) == expected, "Expected exactly 324 saved S0/S7 runs")

    bounds, changes = {}, {}
    for cfg in ("S0", "S7"):
        for combo in combos:
            values = [data[cfg, combo, f"joint-confirm-{cfg}-{i:03d}", seed]
                      for i in (1, 2) for seed in SEEDS]
            bounds[cfg, tag(combo)] = np.median(values, axis=0) / DIVISORS
        for axis, changed in enumerate(OBJECTIVES):
            other_axes = [i for i in range(3) if i != axis]
            for level in (.5, 1.):
                values = []
                for other in itertools.product(LEVELS, repeat=2):
                    baseline = [.8, .8, .8]
                    for i, value in zip(other_axes, other):
                        baseline[i] = value
                    target = baseline.copy()
                    target[axis] = level
                    for instance_number in (1, 2):
                        instance = f"joint-confirm-{cfg}-{instance_number:03d}"
                        for seed in SEEDS:
                            a = data[cfg, tuple(target), instance, seed]
                            b = data[cfg, tuple(baseline), instance, seed]
                            require(np.all(b > 0), "Nonpositive denominator")
                            delta = 100 * (a / b - 1)
                            values.append(delta)
                            for j, objective in enumerate(OBJECTIVES):
                                paired_rows.append(dict(configuration=cfg,
                                    changed_alpha=changed, level=level, objective=objective,
                                    instance=instance, seed=seed, target=tag(target),
                                    baseline=tag(baseline), paired_percent=float(delta[j])))
                require(len(values) == 54, "Expected 54 paired changes")
                q1, med, q3 = np.quantile(values, [.25, .5, .75], axis=0, method="linear")
                for j, objective in enumerate(OBJECTIVES):
                    changes[cfg, changed, level, objective] = (
                        float(med[j]), float(q1[j]), float(q3[j]))

    s10_bounds = csv_read(S10 / "APPENDIX_OWN_BOUNDS.csv")
    s10_changes = csv_read(S10 / "POOLED_54_BOUND_CHANGES.csv")
    require(len(s10_bounds) == 27 and len(s10_changes) == 18, "S10 summaries incomplete")
    for r in s10_bounds:
        require(r["configuration"] == "S10" and int(r["runs"]) == 6, "S10 identity mismatch")
        key = ("S10", r["combination"])
        require(key not in bounds, "Duplicate S10 bound")
        bounds[key] = np.array([float(r[o+"_median"]) for o in OBJECTIVES])
    for r in s10_changes:
        require(r["configuration"] == "S10" and int(r["pairs"]) == 54, "S10 pairs mismatch")
        key = ("S10", r["changed_alpha"], float(r["level"]), r["objective"])
        require(key not in changes, "Duplicate S10 change")
        changes[key] = tuple(float(r[k]) for k in ("median", "q25", "q75"))
    require(set(bounds) == {(c, tag(v)) for c in CONFIGS for v in combos},
            "Missing bound combinations")
    require(set(changes) == {(c, a, l, o) for c in CONFIGS for a in OBJECTIVES
                             for l in (.5, 1.) for o in OBJECTIVES}, "Missing paired changes")
    require(all(np.isfinite(v).all() for v in bounds.values()), "Non-finite bounds")
    require(all(all(math.isfinite(x) for x in v) and v[1] <= v[0] <= v[2]
                for v in changes.values()), "Invalid change quartiles")

    old_reference_rows = {"S0": [5702.6, 4673.5, 518.1],
                          "S7": [9510.3, 7706.5, 553.6]}
    for cfg, reference in old_reference_rows.items():
        require(np.all(np.abs(bounds[cfg, "a80_80_80"] - reference) <= .05000001),
                "STOP: source or unit mismatch against the old appendix reference row: " + cfg)
    status("writing_tables", completed=False, verified_original_runs=324)

    a = [
        r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Median paired changes (\%) in minimum objective bounds relative to a confidence level of 0.8, with interquartile ranges in brackets. Each entry summarises 54 changes: nine combinations of the other two confidence levels, two instances and three search seeds. Bounds are obtained using 100 optimisation realisations. Bold entries indicate responses to the corresponding objective's own confidence level.}",
        r"\label{tab:conf_changes}", r"\begin{tabular}{llccc}", r"\toprule",
        r"Configuration & Change & Cost & Emissions & Makespan \\",
    ]
    for cfg in CONFIGS:
        a.append(r"\midrule")
        first = True
        for axis, changed in enumerate(OBJECTIVES):
            for level in (.5, 1.):
                cells = []
                for objective in OBJECTIVES:
                    text = cell(changes[cfg, changed, level, objective])
                    cells.append(r"\textbf{" + text + "}" if changed == objective else text)
                label = "$" + r"\alpha_" + "CET"[axis] + "=" + number(level) + "$"
                a.append(" & ".join([cfg if first else "", label, *cells]) + r" \\")
                first = False
    a += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    b = [
        r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Median minimum objective bounds across six runs (two instances and three search seeds) for the 27 confidence combinations, obtained using 100 optimisation realisations. Cost is in thousand USD, emissions in tCO$_2$ and makespan in h. The minimum is taken separately for each objective over the final front, so the three minima need not belong to the same plan. The reference vector is shown in bold.}",
        r"\label{tab:conf_bounds}", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
        r" & \multicolumn{3}{c}{S0: 20 batches} & \multicolumn{3}{c}{S7: 30 batches} & \multicolumn{3}{c}{S10: 50 batches} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"$(\alpha_C,\alpha_E,\alpha_T)$ & Cost & Emissions & Makespan & Cost & Emissions & Makespan & Cost & Emissions & Makespan \\",
        r"\midrule",
    ]
    for combo in combos:
        cells = ["$(" + ",".join(number(x) for x in combo) + ")$"]
        for cfg in CONFIGS:
            cells.extend(f"{v:,.1f}" for v in bounds[cfg, tag(combo)])
        if combo == (.8, .8, .8):
            cells = [r"\textbf{" + v + "}" for v in cells]
        b.append(" & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_a, tex_b = "\n".join(a) + "\n", "\n".join(b) + "\n"
    write("BOUND_CHANGES.tex", tex_a)
    write("MINIMUM_BOUNDS.tex", tex_b)
    write("APPENDIX_BOUND_TABLES.tex", tex_a + "\n" + tex_b)

    csv_write("RUN_MINIMA_S0_S7.csv", run_rows)
    csv_write("PAIRED_CHANGES_S0_S7.csv", paired_rows)
    csv_write("BOUND_CHANGES.csv", [
        dict(configuration=c, changed_alpha=a, level=l, objective=o, pairs=54,
             median=changes[c,a,l,o][0], q25=changes[c,a,l,o][1], q75=changes[c,a,l,o][2])
        for c in CONFIGS for a in OBJECTIVES for l in (.5, 1.) for o in OBJECTIVES])
    csv_write("MINIMUM_BOUNDS.csv", [
        dict(configuration=c, combination=tag(v), runs=6,
             cost_thousand_usd=float(bounds[c,tag(v)][0]),
             emission_tco2=float(bounds[c,tag(v)][1]),
             makespan_h=float(bounds[c,tag(v)][2]))
        for c in CONFIGS for v in combos])
    for p, digest in HASHES.items():
        require(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest,
                "Original file changed during analysis: " + p)
    write("SOURCE_FILES.json", json.dumps(HASHES, indent=2) + "\n")
    write("SUMMARY.txt",
        "PASS: two replacement appendix tables generated for S0/S7/S10.\n"
        "S0/S7: 324 saved runs; old reference rows match to reported precision.\n"
        "S10: 27 six-run bound summaries and 18 matched-change summaries used.\n"
        "Changes: 54 pairs per entry; medians and linear-interpolation quartiles.\n"
        "Bounds: original 100 optimisation realisations, not OOS coverage.\n"
        "New searches/training/evaluations: 0/0/0; original files unchanged.\n"
        f"Elapsed: {time.monotonic()-START:.1f} seconds.\n"
        f"Combined LaTeX: {OUT/'APPENDIX_BOUND_TABLES.tex'}\n")
    status("complete", completed=True, new_searches=0, training_updates=0,
           new_objective_evaluations=0)
    print((OUT / "SUMMARY.txt").read_text(), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("stopped", completed=False, error=f"{type(error).__name__}: {error}")
        raise
