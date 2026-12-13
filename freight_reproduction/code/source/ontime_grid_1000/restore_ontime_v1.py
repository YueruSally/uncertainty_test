"""Restore confidence/on-time tables from frozen fronts and original 1000 draws."""
import os
import sys
import csv
import json
import time
import math
import hashlib
import itertools
import fcntl
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

EXP = Path.home() / "uncertainty-learning-components/expanda"
ROOT = EXP / "joint_cm_runs"
WORK = ROOT / "ontime_grid_1000"
OLD = EXP / "transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1"
CONF = EXP / "transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1"
S10 = EXP / "results/s10_confidence_ev_20261208T134640Z_15729"
COMPLETE = ROOT / "tables_1000/complete_20261211T102258Z_7c0W5E"
HALF = ROOT / "tables_1000/s10_alpha05_20261210T170750Z_UDK57k"
OUT = Path(sys.argv[1]).resolve()
PHASE = sys.argv[2]
START = time.monotonic()
SOURCES = {}
SELECTORS = ("front_median", "minimum_makespan", "minimum_cost")
CONFIGS = ("S0", "S7", "S10")
SEEDS = (993001, 993002, 993003)
LEVELS = (50, 80, 100)
NEW = REUSED = CALIBRATIONS = 0

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def keep(p):
    p = Path(p)
    if str(p) not in SOURCES:
        SOURCES[str(p)] = sha(p)
    return p

def read(p):
    return json.loads(keep(p).read_text(encoding="utf-8-sig"))

def save(name, value):
    p = OUT / name
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    q.replace(p)

def csvout(name, rows):
    with (OUT / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def progress(message):
    with (ROOT / "progress.md").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write("\n- " + datetime.now(timezone.utc).isoformat() +
                " | ontime_grid_1000 | " + message + "\n")

def status(stage, **kw):
    save("STATUS.json", dict(stage=stage, pid=os.getpid(), completed=False,
        elapsed_seconds=time.monotonic()-START, new_searches=0, training_updates=0,
        new_plan_evaluations=NEW, reused_plan_arrays=REUSED,
        calibration_evaluations=CALIBRATIONS, **kw))

def resources():
    cpus = len(os.sched_getaffinity(0))
    mem = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
               if x.startswith("MemAvailable:")) / 1024**2
    load = os.getloadavg()[0]
    v = os.statvfs(OUT)
    free = v.f_bavail * v.f_frsize / 1024**3
    require(cpus >= 3 and load < cpus-2 and mem >= 8 and free >= 20,
            "Insufficient spare resources; no further work started")
    return dict(allowed_cpu=cpus, load1=load, available_memory_gib=mem,
                free_disk_gib=free, workers=1)

def canonical(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def exact_id(row):
    blocks = []
    for b in row["decision"]:
        aa = [dict(nodes=a["nodes"], modes=a["modes"], share=a["share"])
              for a in b["allocations"]]
        blocks.append(dict(origin=b["origin"], destination=b["destination"],
            batch_id=b["batch_id"], allocations=sorted(aa, key=canonical)))
    return canonical(sorted(blocks, key=canonical))

def tag(v):
    return "a" + "_".join(map(str, v))

def selected_counts(front, values):
    pts = np.array([[r["optimisation_objectives"][k]
                    for k in ("cost", "emission", "makespan")] for r in front])
    require(np.isfinite(pts).all(), "Invalid optimisation bounds")
    return [float(np.median(values)), float(values[int(np.argmin(pts[:, 2]))]),
            float(values[int(np.argmin(pts[:, 0]))])]

def paired(rows):
    idx = {(r["configuration"], r["combination"], r["instance"],
            int(r["seed"]), r["selection"]): r for r in rows}
    require(len(idx) == len(rows), "Duplicate per-run records")
    out = []
    for cfg in sorted({r["configuration"] for r in rows}):
        for axis, label in enumerate(("C", "E", "T")):
            for level in (50, 100):
                for other in itertools.product(LEVELS, repeat=2):
                    b = [80, 80, 80]
                    for j, x in zip([j for j in range(3) if j != axis], other):
                        b[j] = x
                    t = b.copy()
                    t[axis] = level
                    for i in (1, 2):
                        name = f"joint-confirm-{cfg}-{i:03d}"
                        for seed in SEEDS:
                            for sel in SELECTORS:
                                a = idx[cfg, tag(t), name, seed, sel]
                                z = idx[cfg, tag(b), name, seed, sel]
                                if "ontime_units2" in a:
                                    require(a["denominator"] == z["denominator"],
                                            "Different batch/realisations counts within pair")
                                    difference = (a["ontime_units2"]-z["ontime_units2"]) * 50 / a["denominator"]
                                else:
                                    difference = a["ontime_percent"]-z["ontime_percent"]
                                out.append(dict(configuration=cfg, changed_alpha=label,
                                    level=level/100, instance=name, seed=seed, selection=sel,
                                    target=tag(t), baseline=tag(b), change_pp=difference))
    return out

def summarise(pairs):
    out = []
    for cfg in sorted({r["configuration"] for r in pairs}):
        for axis in ("C", "E", "T"):
            for level in (.5, 1.):
                for sel in SELECTORS:
                    values = [r["change_pp"] for r in pairs if
                        (r["configuration"], r["changed_alpha"], r["level"], r["selection"])
                        == (cfg, axis, level, sel)]
                    require(len(values) == 54, "Expected 54 paired changes")
                    q = np.quantile(values, [.25, .5, .75], method="linear")
                    out.append(dict(configuration=cfg, changed_alpha=axis, level=level,
                        selection=sel, pairs=54, median=float(q[1]), q25=float(q[0]),
                        q75=float(q[2]), decreases=sum(x < 0 for x in values),
                        ties=sum(x == 0 for x in values), increases=sum(x > 0 for x in values)))
    return out

def inventory():
    jobs, historical, cache, contexts = {}, [], {}, {}
    def add(cfg, t, name, run, evaluation):
        key = (cfg, t, name, int(run["seed"]))
        require(key not in jobs, "Duplicate search run")
        front = read(run["source"]["front_path"])
        require(front and len(front) == int(run["final_plans"]), "Invalid saved front")
        job = dict(configuration=cfg, combination=t, instance=name,
                   seed=int(run["seed"]), front=front, source=run["source"])
        jobs[key] = job
        if cfg in ("S0", "S7"):
            lookup = {r["decision"]:r for r in evaluation["summaries"]}
            values = [float(lookup[exact_id(r)]["ontime_percent"]) for r in front]
            for sel, value in zip(SELECTORS, selected_counts(front, values)):
                historical.append(dict(configuration=cfg, combination=t, instance=name,
                    seed=int(run["seed"]), selection=sel, ontime_percent=value))
    for combo in itertools.product(LEVELS, repeat=3):
        t = tag(combo)
        v = read(CONF / "variants" / t / "VARIANT_COMPLETE.json")
        for location in v["evaluations"]:
            e = read(location)
            if e["configuration"] in ("S0", "S7"):
                require(e["completed"] and e["scenario_count"] == 5000, "Old evaluation differs")
                for run in e["runs"]:
                    add(e["configuration"], t, e["instance"], run, e)
    saved_sources = read(COMPLETE / "SOURCE_FILES.json")
    with keep(COMPLETE / "COVERAGE_PER_RUN.csv").open(encoding="utf-8-sig", newline="") as f:
        saved_digests = {}
        for r in csv.DictReader(f):
            require(int(r["realisations"]) == 1000, "Wrong coverage record size")
            require(saved_digests.setdefault(r["instance"], r["scenario_digest"]) == r["scenario_digest"],
                    "Conflicting coverage digests")
    plan = read(S10 / "PLAN.json")
    s10_evaluations = [Path(x["evaluation"]) for x in read(HALF / "EVALUATIONS.json")]
    for task in read(S10 / "TASKS.json")["tasks"]:
        if task["tag"] == "EV":
            continue
        name, seed, t = task["entry"]["instance_id"], int(task["seed"]), task["tag"]
        mark = read(S10 / "tasks" / t / name / str(seed) / "DONE.json")
        attempt = Path(mark["attempt"])
        ep = attempt / "evaluation_5000/EVALUATION.json"
        e = read(ep)
        require(e["completed"] and len(e["runs"]) == 1, "Incomplete S10 run")
        run = e["runs"][0]
        fp = str(Path(run["source"]["front_path"]))
        require(fp in mark["files"] and sha(fp) == mark["files"][fp], "S10 front hash differs")
        add("S10", t, name, run, e)
        if (attempt / "evaluation_1000/EVALUATION.json").exists():
            s10_evaluations.append(attempt / "evaluation_1000/EVALUATION.json")
    expected = {(cfg, tag(v), f"joint-confirm-{cfg}-{i:03d}", seed)
        for cfg in CONFIGS for v in itertools.product(LEVELS, repeat=3)
        for i in (1, 2) for seed in SEEDS}
    require(set(jobs) == expected, "Expected exactly 486 frozen search runs")
    for cfg in CONFIGS:
        for i in (1, 2):
            name = f"joint-confirm-{cfg}-{i:03d}"
            if cfg == "S10":
                stem = Path(plan["scenarios"][name]["fresh_1000"])
                context = dict(instance_file=str(S10 / "instances" / (name+".json")),
                    config=read(jobs[cfg, "a80_80_80", name, SEEDS[0]]["source"]["config_path"]),
                    workbook=plan["workbook"])
            else:
                d = OLD / "oos/instances/Table5" / name
                packet = read(d / "INPUTS.json")
                stem = d / "scenarios/fresh_1000"
                context = dict(instance_file=str(d / "instance.json"),
                    config=packet["source_config"], workbook=packet["workbook"])
            meta = read(stem.with_suffix(".json"))
            if cfg == "S10":
                require(meta["size"] == 1000 and meta["stochastic"], "Wrong frozen realisations")
                expected_hash, digest = meta["data_sha256"], meta["scenario_digest"]
            else:
                expected_hash = saved_sources[str(stem.with_suffix(".npz"))]
                digest = saved_digests[name]
                require(sha(stem.with_suffix(".json")) == saved_sources[str(stem.with_suffix(".json"))],
                        "Scenario metadata changed since the verified table")
            require(sha(keep(stem.with_suffix(".npz"))) == expected_hash, "Scenario hash mismatch")
            context.update(stem=str(stem), digest=digest)
            keep(context["instance_file"])
            keep(context["workbook"])
            contexts[name] = context
            cache[name] = {}
            if cfg != "S10":
                for raw in (COMPLETE / "raw" / name, EXP / "results/ev/evaluations" / name / "raw"):
                    if raw.is_dir():
                        for p in raw.glob("*.npz"):
                            cache[name].setdefault(p.stem, (str(p), None))
    for p in s10_evaluations:
        e = read(p)
        name = e["instance"]
        require(e["completed"] and e["scenario_count"] == 1000 and
            e["scenario_digest"] == contexts[name]["digest"], "S10 cached realisations differ")
        for r in e["summaries"]:
            raw = p.parent / "raw" / (r["decision"]+".npz")
            require(raw.is_file(), "Missing S10 raw cache")
            cache[name].setdefault(r["decision"], (str(raw), float(r["ontime_percent"])))
    return jobs, historical, cache, contexts

def check_historical(rows):
    # Published old appendix medians, 5000 realisations; regression fixtures only.
    expected = {
        "S0": [[-.13,-2.07,-.33],[.33,.13,1.71],[-.25,.94,-.11],
               [.18,-.70,.06],[.33,.94,.33],[-.90,-4.94,-.45]],
        "S7": [[-.31,.02,-2.20],[-.62,-.27,1.42],[.19,-.54,1.08],
               [.36,.25,.13],[.86,1.67,.17],[-2.18,-2.21,-.75]]
    }
    stats = summarise(paired(rows))
    lookup = {(r["configuration"],r["changed_alpha"],r["level"],r["selection"]):r
              for r in stats}
    checks = []
    for cfg, entries in expected.items():
        for (axis, level), values in zip(itertools.product(("C","E","T"),(.5,1.)), entries):
            for sel, value in zip(SELECTORS, values):
                actual = lookup[cfg,axis,level,sel]["median"]
                checks.append(dict(configuration=cfg, axis=axis, level=level,
                    selection=sel, actual=actual, published=value))
                require(abs(actual-value) <= .00500001,
                    "Historical on-time selection rule did not reproduce: " +
                    str((cfg,axis,level,sel,actual,value)) +
                    "; STOP before new evaluations")
    save("HISTORICAL_SELECTION_CHECK.json", checks)
    return len(checks)

def estimate(jobs, cache):
    missing = {cfg:set() for cfg in CONFIGS}
    for (cfg,t,name,seed), job in jobs.items():
        for row in job["front"]:
            k = exact_id(row)
            if k not in cache[name]:
                missing[cfg].add((name,k))
    oldstatus = read(COMPLETE / "STATUS.json")
    rate07 = oldstatus["elapsed_seconds"] / oldstatus["new_plan_evaluations"]
    text = keep(HALF / "SUMMARY.txt").read_text()
    seconds10 = float(next(x.split("Elapsed:")[1].split()[0]
        for x in text.splitlines() if x.startswith("Elapsed:")))
    evaluations = [read(x["evaluation"]) for x in read(HALF / "EVALUATIONS.json")]
    plans10 = sum(int(r["final_plans"]) for e in evaluations for r in e["runs"])
    rate10 = seconds10 / plans10
    require(rate07 > 0 and rate10 > 0, "Missing timing evidence")
    seconds = (len(missing["S0"])+len(missing["S7"]))*rate07 + len(missing["S10"])*rate10
    result = dict(missing_unique_plans={k:len(v) for k,v in missing.items()},
        historical_seconds_per_plan_S0_S7=rate07,
        historical_seconds_per_plan_S10=rate10,
        nominal_minutes=seconds/60, planning_minutes_with_2x_allowance=seconds/30,
        note="Historical wall time per plan; includes mixed overhead. New cache loading, calibration and shared load can change this estimate.")
    save("ESTIMATE.json", result)
    return result

def load_cache(p, context, batch_ids, deadlines):
    p = keep(p)
    with np.load(p, allow_pickle=False) as z:
        values, arrivals = z["objectives"].copy(), z["batch_arrivals"].copy()
        require(np.array_equal(z["batch_ids"], batch_ids) and
            np.array_equal(z["batch_deadlines"], deadlines), "Cached batch identity differs")
        if "scenario_digest" in z.files:
            digest = str(z["scenario_digest"].item())
        elif p.with_suffix(".json").is_file():
            digest = read(p.with_suffix(".json"))["identity"]["scenario"]
        else:
            meta = read(p.parent.parent / "EVALUATION.json")
            require(meta["completed"] and meta["scenario_count"] == 1000, "Wrong old cache size")
            digest = meta["scenario_digest"]
    require(digest == context["digest"], "Cached realisations differ")
    require(values.shape == (3,1000) and arrivals.shape == (len(batch_ids),1000)
        and np.isfinite(values).all() and np.isfinite(arrivals).all(), "Invalid cached arrays")
    return values, arrivals

def evaluate(jobs, cache, contexts):
    global NEW, REUSED, CALIBRATIONS
    sys.path.insert(0, str(EXP / "sensitivity_phase2_v1"))
    import evaluation as module
    np2, ev, hv, full, inv, io = module.runtime()
    for m in (module, ev, full, inv, io):
        keep(m.__file__)
    rows, audits = [], []
    total_unique = sum(len({exact_id(r) for j in jobs.values() if j["instance"]==name
                           for r in j["front"]}) for name in contexts)
    count = 0
    for name, context in sorted(contexts.items()):
        resource = resources()
        progress("evaluating " + name + "; one CPU worker; " + json.dumps(resource))
        stem = Path(context["stem"])
        sc = full.load_scenarios(np, ev, stem.with_suffix(".json"), stem.with_suffix(".npz"))
        require(sc.size == 1000 and ev.scenario_digest(sc) == context["digest"], "Scenario activation differs")
        evaluator = full.evaluator(ev, Path(context["instance_file"]),
            context["config"], str(context["workbook"]), .8)
        full.activate(ev, sc)
        ev.base.RISK_METRIC = "ccp"
        ev.base.CONFIDENCE_COST = ev.base.CONFIDENCE_EMISSION = ev.base.CONFIDENCE_TIME = .8
        bids = np.array([b.batch_id for b in evaluator.batches])
        deadlines = np.array([b.LT for b in evaluator.batches])
        require(np.isfinite(deadlines).all(), "Invalid deadlines")
        group = [j for j in jobs.values() if j["instance"] == name]
        points = {}
        for job in group:
            for r in job["front"]:
                k = exact_id(r)
                require(inv.exact_id(r) == k, "Decision identity differs from original evaluator")
                points.setdefault(k, r)
        anchor = next((k for k in points if k in cache[name]), None)
        require(anchor is not None, "No saved 1000-realisation calibration anchor")
        oldvalues, oldarrivals = load_cache(cache[name][anchor][0], context, bids, deadlines)
        values, ontime, arrivals = module.sample_values(np, ev, evaluator, points[anchor], True)
        CALIBRATIONS += 1
        require(np.allclose(values, oldvalues, rtol=full.RTOL, atol=full.ATOL) and
            np.allclose(arrivals, oldarrivals, rtol=full.RTOL, atol=full.ATOL),
            "Historical objective/arrival calibration failed")
        require(np.array_equal(arrivals <= deadlines[:,None], oldarrivals <= deadlines[:,None]),
                "Historical on-time indicators differ")
        counts = {}
        target = OUT / "raw" / name
        target.mkdir(parents=True)
        for k, row in points.items():
            if k in cache[name]:
                p, expected = cache[name][k]
                values, arrivals = load_cache(p, context, bids, deadlines)
                REUSED += 1
            else:
                values, reported, arrivals = module.sample_values(np, ev, evaluator, row, True)
                require(values.shape == (3,1000) and arrivals.shape == (len(bids),1000)
                    and np.isfinite(values).all() and np.isfinite(arrivals).all(), "Invalid new arrays")
                require(abs(reported - float(np.mean(arrivals <= deadlines[:,None]))) <= 1e-12,
                    "On-time definition differs")
                p = target / (k+".npz")
                with p.open("xb") as f:
                    np.savez_compressed(f, objectives=values, batch_arrivals=arrivals,
                        batch_ids=bids, batch_deadlines=deadlines,
                        scenario_digest=np.array(context["digest"]))
                NEW += 1
                expected = None
            require(np.allclose(arrivals.max(0), values[2], rtol=full.RTOL, atol=full.ATOL),
                    "Makespan/arrival mismatch")
            counts[k] = int(np.count_nonzero(arrivals <= deadlines[:,None]))
            if expected is not None:
                require(abs(100*counts[k]/arrivals.size-expected) <= 1e-9,
                        "Historical S10 on-time rate mismatch")
            audits.append(dict(instance=name, decision=k, source=str(p),
                ontime_count=counts[k], denominator=int(arrivals.size),
                scenario_digest=context["digest"]))
            count += 1
            if count % 100 == 0:
                resources()
                elapsed = time.monotonic()-START
                status("evaluating", instance=name, plans_done=count, plans_total=total_unique,
                    completed_runs=len(rows)//3,
                    estimated_remaining_minutes=elapsed/max(count,1)*(total_unique-count)/60)
        for job in group:
            vals = [counts[exact_id(r)] for r in job["front"]]
            for sel, value in zip(SELECTORS, selected_counts(job["front"], vals)):
                units2 = int(round(2*value))
                require(abs(units2-2*value) < 1e-9, "Invalid count median")
                rows.append(dict(configuration=job["configuration"], combination=job["combination"],
                    instance=name, seed=job["seed"], selection=sel,
                    ontime_percent=units2*50/(len(bids)*1000),
                    ontime_units2=units2, denominator=len(bids)*1000,
                    realisations=1000, scenario_digest=context["digest"],
                    source_front=job["source"]["front_path"]))
        save("PARTIAL_PER_RUN.json", rows)
        print(f"PASS {name}; completed runs={len(rows)//3}/486; new plans={NEW}", flush=True)
    return rows, audits

def report(rows):
    pairs = paired(rows)
    stats = summarise(pairs)
    idx = {(r["configuration"],r["changed_alpha"],r["level"],r["selection"]):r for r in stats}
    csvout("ONTIME_PER_RUN.csv", rows)
    csvout("ONTIME_PAIRED_CHANGES.csv", pairs)
    csvout("ONTIME_SUMMARY.csv", stats)
    def signed(x):
        return "0.00" if round(x,2)==0 else f"{x:+.2f}"
    lines = [r"\begin{table}[htbp]",r"\centering",r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Median paired changes in whole-batch on-time rates (percentage points) on 1,000 independent realisations when one confidence level varies from 0.8, with interquartile ranges in brackets. Each entry summarises 54 paired changes: nine combinations of the other two confidence levels, two instances and three search seeds. Negative values indicate a lower on-time rate than at 0.8.}",
        r"\label{tab:conf_ontime}",r"\begin{tabular}{llccc}",r"\toprule",
        r"Configuration & Change & Whole front & Smallest makespan bound & Smallest cost bound \\"]
    for cfg in CONFIGS:
        lines.append(r"\midrule")
        first = True
        for axis in ("C","E","T"):
            for level in (.5,1.):
                cells = []
                for sel in SELECTORS:
                    r = idx[cfg,axis,level,sel]
                    cells.append(f"{signed(r['median'])} [{signed(r['q25'])}, {signed(r['q75'])}]")
                lines.append(" & ".join([cfg if first else "",
                    r"$\alpha_"+axis+"="+f"{level:g}"+r"$"]+cells)+r" \\")
                first = False
    lines += [r"\bottomrule",r"\end{tabular}",r"\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"\textit{Note:} Whole front denotes the median across final-front plans within each run. Minimum-bound plans are selected using optimisation bounds, before out-of-sample evaluation. Exact ties use the first plan in the saved front, following the verified selection rule. Whole-batch on-time rates are averaged over batches and realisations; they are not probabilities that all batches arrive on time simultaneously.",
        r"\end{minipage}",r"\end{table}"]
    (OUT/"CONF_ONTIME.tex").write_text("\n".join(lines)+"\n")
    trows = [idx[c,"T",1.,"minimum_makespan"] for c in CONFIGS]
    cvalues = [idx[c,"C",1.,"minimum_makespan"]["median"] for c in CONFIGS]
    claim = all(r["median"] < 0 and all(r["median"] <
        idx[c,a,1.,"minimum_makespan"]["median"] for a in ("C","E"))
        for c,r in zip(CONFIGS,trows))
    filled = {k:-r["median"] for k,r in zip(("n","o","p"),trows)}
    filled.update({k:r["decreases"] for k,r in zip(("q","r","s"),trows)})
    filled.update(t=min(cvalues),u=max(cvalues),largest_reduction_claim_supported=claim)
    save("PLACEHOLDERS.json", filled)
    if claim:
        text = (
            r"Among the comparisons that raised one confidence level from 0.8 to 1, "
            r"raising $\alpha_T$ gave the largest median reductions in whole-batch on-time rates "
            r"for the plans with the smallest makespan bound. The reductions were "
            f"{filled['n']:.2f}, {filled['o']:.2f} and {filled['p']:.2f} percentage points "
            r"in S0, S7 and S10, respectively (Table~\ref{tab:conf_ontime}). "
            f"The on-time rate fell in {filled['q']}, {filled['r']} and {filled['s']} "
            r"of the 54 paired comparisons, respectively. Raising $\alpha_C$ to 1 changed "
            r"the median on-time rate of these plans by "
            f"{filled['t']:+.2f} to {filled['u']:+.2f} percentage points across the three configurations."
        )
    else:
        text = ("The proposed largest-reduction statement is not supported for every configuration. "
                "Use ONTIME_SUMMARY.csv to revise the wording; do not insert the proposed paragraph unchanged.")
    (OUT/"FILLED_PARAGRAPH.tex").write_text(text+"\n")
    return filled, text

def main():
    require(PHASE in ("preflight","run") and OUT.parent == WORK and OUT.is_dir(),
            "Invalid command or output directory")
    lock = Path(__file__).open()
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(np.__version__ == "1.23.5", "Unexpected NumPy version")
    resources_now = resources()
    keep(Path(__file__))
    if PHASE == "run":
        require((OUT/"PREFLIGHT.json").is_file() and not (OUT/"STATUS.json").exists(),
                "Preflight missing or output already used")
        for p,h in read(OUT/"PREFLIGHT_SOURCES.json").items():
            require(sha(p)==h, "Input changed since preflight: "+p)
    jobs, historical, cache, contexts = inventory()
    checks = check_historical(historical)
    prediction = estimate(jobs,cache)
    if PHASE == "preflight":
        save("PREFLIGHT.json", dict(passed=True, resources=resources_now,
            runs=len(jobs), historical_checks=checks, estimate=prediction))
        save("PREFLIGHT_SOURCES.json", SOURCES)
        print("PREFLIGHT PASS; frozen runs=486; historical selection checks=36/36.")
        print("Resources:", json.dumps(resources_now))
        print("Missing unique plans:", prediction["missing_unique_plans"])
        print(f"Historical-rate estimate: {prediction['nominal_minutes']:.1f} minutes; "
              f"2x planning allowance: {prediction['planning_minutes_with_2x_allowance']:.1f} minutes.")
        print("Estimate excludes unmeasured extra cache-loading/calibration costs; shared load can change it.")
        return
    progress("started; output="+str(OUT)+"; "+json.dumps(prediction))
    status("starting", total_runs=486)
    rows,audits = evaluate(jobs,cache,contexts)
    require(len(rows)==486*3,"Incomplete final panel")
    filled,text = report(rows)
    csvout("PLAN_AUDIT.csv",audits)
    for p,h in SOURCES.items():
        # Newly generated preflight files can be refreshed by this process.
        if not Path(p).is_relative_to(OUT):
            require(sha(p)==h, "Original input changed: "+p)
    save("SOURCE_FILES.json", SOURCES)
    summary = ("PASS: 486/486 frozen-front runs; original 1000 realisations.\n"
        "New searches/training: 0/0; original files unchanged.\n"
        f"New unique-plan evaluations={NEW}; reused={REUSED}; calibrations={CALIBRATIONS}.\n"
        f"Historical selection-rule checks={checks}/36.\n"+
        json.dumps(filled,ensure_ascii=False)+"\n\n"+text+"\n\n"+
        f"LaTeX table: {OUT/'CONF_ONTIME.tex'}\n"
        f"Full paired records: {OUT/'ONTIME_PAIRED_CHANGES.csv'}\n"
        f"Elapsed: {time.monotonic()-START:.1f} seconds.\n")
    (OUT/"SUMMARY.txt").write_text(summary)
    save("STATUS.json",dict(stage="complete",completed=True,completed_runs=486,
        new_searches=0,training_updates=0,new_plan_evaluations=NEW,
        elapsed_seconds=time.monotonic()-START))
    progress("complete; "+str(OUT/"SUMMARY.txt"))
    print(summary,flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        message = f"STOP: {type(e).__name__}: {e}"
        save("PREFLIGHT_ERROR.json" if PHASE=="preflight" else "ERROR.json",
             dict(error=message,elapsed_seconds=time.monotonic()-START))
        if PHASE=="run":
            status("stopped",error=message)
            (OUT/"SUMMARY.txt").write_text(message+"\n")
            progress(message+"; "+str(OUT))
        print(message,flush=True)
        raise
