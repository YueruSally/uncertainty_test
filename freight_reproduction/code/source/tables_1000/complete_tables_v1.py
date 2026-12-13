"""Complete two 1000-realisation tables; reuse fronts and evaluate missing arrivals only."""
import sys
import os
import csv
import json
import time
import hashlib
import fcntl
from pathlib import Path
import numpy as np

EXP = Path.home()/"uncertainty-learning-components/expanda"
BASE = EXP/"joint_cm_runs/tables_1000"
OUT = Path(sys.argv[1]).resolve()
OLD = EXP/"transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1"
CONF = EXP/"transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1"
EV = EXP/"results/ev"
CMP = EXP/"results/ev_ccp_worst_1000_20261204T200322Z_210469"
S10 = EXP/"results/s10_confidence_ev_20261208T134640Z_15729"
S10HALF = BASE/"s10_alpha05_20261210T170750Z_UDK57k"
S10REPORT = EXP/"joint_cm_runs/s10_report_repair/run_20261210T161349Z_X7crSw/report"
TAGS = ("a50_50_50","a80_80_80","a100_100_100")
METRICS = ("coverage_cost","coverage_emission","coverage_makespan","ontime_percent")
SEEDS = (993001,993002,993003)
SOURCES = {}
START = time.monotonic()
COUNTS = dict(new_plan_evaluations=0,reused_plan_arrays=0,calibration_evaluations=0)


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()


def keep(p):
    p = Path(p)
    if str(p) not in SOURCES:
        SOURCES[str(p)] = sha(p)


def read(p):
    keep(p)
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def csvread(p):
    keep(p)
    with Path(p).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(p,x):
    with Path(p).open("x") as f:
        f.write(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n")


def csvwrite(p,rows):
    with Path(p).open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def status(stage,**extra):
    p = OUT/"STATUS.tmp"
    p.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),elapsed_seconds=time.monotonic()-START,
        new_searches=0,training_updates=0,**COUNTS,**extra),indent=2)+"\n")
    p.replace(OUT/"STATUS.json")


def resources():
    mem = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
               if s.startswith("MemAvailable:"))/1024**2
    require(mem>=6 and os.getloadavg()[0]<len(os.sched_getaffinity(0))-1,"Insufficient spare resources")


def find_bound(data,name):
    found = []
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in (name,"Table5/"+name) and isinstance(v,dict) and {"minimum","maximum"}<=set(v):
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(x,list):
            for v in x:
                walk(v)
    walk(data)
    require(len(found)==1,"Cannot uniquely locate saved bounds for "+name)
    return found[0]


def main():
    require(OUT.parent==BASE and OUT.name.startswith("complete_"),"Wrong output directory")
    lock = Path(__file__).open("r")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(np.__version__=="1.23.5","Unexpected NumPy version")
    resources()
    keep(Path(__file__))
    status("checking_saved_inputs",completed_runs=0,total_runs=36)
    require(read(CMP/"COMPLETE.json")["completed"] and read(CMP/"INPUT_AUDIT.json")["passed"],
            "Original comparison incomplete")
    per = csvread(CMP/"PER_RUN_HV.csv")
    perindex = {(r["instance"],int(r["seed"]),r["method"]):r for r in per}
    require(len(perindex)==len(per)==54,"Original comparison panel differs")
    jobs = {}
    for tag in TAGS:
        v = read(CONF/"variants"/tag/"VARIANT_COMPLETE.json")
        require(v["confidence_vector"]==[int(tag.split("_")[-1])/100]*3,"Confidence vector differs")
        for path in v["evaluations"]:
            e = read(path)
            if e["configuration"] not in ("S0","S7"):
                continue
            require(e["completed"] and len(e["runs"])==3,"Original confidence record incomplete")
            for r in e["runs"]:
                name = e["instance"]
                require(r["seed"] in SEEDS,"Unexpected search seed")
                jobs.setdefault(name,[]).append(dict(tag=tag,seed=r["seed"],source=r["source"]))
    require(len(jobs)==4 and all(len(v)==9 for v in jobs.values()),"Expected 36 saved fronts")
    sys.path.insert(0,str(EXP/"sensitivity_phase2_v1"))
    import evaluation as module
    require(Path(module.__file__).resolve()==EXP/"sensitivity_phase2_v1/evaluation.py","Wrong evaluation module")
    np2,ev,hv,full,inv,io = module.runtime()
    for m in (module,full,inv,io,ev):
        keep(Path(m.__file__))
    allrows,checks = [],[]
    completed = 0
    (OUT/"raw").mkdir()
    for name,group in sorted(jobs.items()):
        resources()
        original = OLD/"oos/instances/Table5"/name
        packet = read(original/"INPUTS.json")
        require(packet["instance"]["instance_id"]==name and packet["alpha"]==.8,"Original instance differs")
        workbook = Path(packet["workbook"])
        keep(workbook)
        keep(original/"instance.json")
        stem = original/"scenarios/fresh_1000"
        keep(stem.with_suffix(".json"))
        keep(stem.with_suffix(".npz"))
        scenario = full.load_scenarios(np,ev,stem.with_suffix(".json"),stem.with_suffix(".npz"))
        digest = ev.scenario_digest(scenario)
        require(scenario.size==1000 and scenario.stochastic,"Wrong realisations")
        refs = [r for r in per if r["instance"]==name]
        require(len(refs)==9 and all(int(r["evaluation_scenarios"])==1000 and
            r["scenario_digest"]==digest and Path(r["scenario_source"]).resolve()==stem.resolve()
            for r in refs),"Realisations differ from EV comparison")
        evaluator = full.evaluator(ev,original/"instance.json",packet["source_config"],str(workbook),.8)
        full.activate(ev,scenario)
        require(all(getattr(ev.base,k)==.8 for k in
            ("CONFIDENCE_COST","CONFIDENCE_EMISSION","CONFIDENCE_TIME")),"P80 not active")
        ev.base.RISK_METRIC = "ccp"
        saved = full.load_pack(original,packet,"fresh_1000")
        byid = {str(k):i for i,k in enumerate(saved["decision_ids"])}
        anchor = packet["decisions"][0]
        samples,reported,feasible,violation = evaluator.evaluate(anchor)
        COUNTS["calibration_evaluations"] += 1
        q = full.order_quantiles(np,samples,.8)
        require(np.allclose(q,saved["quantiles"][byid[anchor["exact_decision_id"]]],
                rtol=full.RTOL,atol=full.ATOL),"Historical P80 calibration failed")
        checks.append(dict(instance=name,kind="calibration",seed=None,
            maximum_error=float(np.max(np.abs(q-saved["quantiles"][byid[anchor["exact_decision_id"]]])))))
        old_ev = read(EV/"evaluations"/name/"EVALUATION.json")
        require(old_ev["completed"] and old_ev["scenario_count"]==1000
                and old_ev["scenario_digest"]==digest,"EV cache realisations differ")
        target = OUT/"raw"/name
        target.mkdir()
        cache = {}
        expected_ids = np.array([b.batch_id for b in evaluator.batches])
        expected_deadlines = np.array([b.LT for b in evaluator.batches])
        for job in sorted(group,key=lambda x:(x["tag"],x["seed"])):
            path = Path(job["source"]["front_path"])
            front = read(path)
            cfg = read(Path(job["source"]["config_path"]))
            require(front and all(r["training_feasible"] for r in front),"Invalid saved front")
            run_values = []
            quantiles = []
            for j,row in enumerate(front):
                key = inv.exact_id(row)
                if key not in cache:
                    oldraw = EV/"evaluations"/name/"raw"/(key+".npz")
                    if oldraw.is_file():
                        keep(oldraw)
                        with np.load(oldraw,allow_pickle=False) as z:
                            require(np.array_equal(z["batch_ids"],expected_ids) and
                                    np.array_equal(z["batch_deadlines"],expected_deadlines),"Cached batch order differs")
                            values = z["objectives"].copy()
                            arrivals = z["batch_arrivals"].copy()
                        require(arrivals.shape==(len(expected_ids),1000),"Cached arrivals shape differs")
                        ontime = float(np.mean(arrivals<=expected_deadlines[:,None]))
                        COUNTS["reused_plan_arrays"] += 1
                        source = oldraw
                    else:
                        values,ontime,arrivals = module.sample_values(np,ev,evaluator,row,True)
                        COUNTS["new_plan_evaluations"] += 1
                        source = target/(key+".npz")
                        with source.open("xb") as f:
                            np.savez_compressed(f,objectives=values,batch_arrivals=arrivals,
                                batch_ids=expected_ids,batch_deadlines=expected_deadlines,
                                scenario_digest=np.array(digest))
                    require(values.shape==(3,1000) and np.isfinite(values).all(),"Invalid objective samples")
                    require(np.allclose(arrivals.max(0),values[2],rtol=full.RTOL,atol=full.ATOL),
                            "Arrival/objective mismatch")
                    old_objectives = CMP/"new_evaluations"/name/(key+".npz")
                    if old_objectives.is_file():
                        keep(old_objectives)
                        with np.load(old_objectives,allow_pickle=False) as z:
                            require(str(z["scenario_digest"].item())==digest and
                                np.allclose(values,z["objectives"],rtol=full.RTOL,atol=full.ATOL),
                                "Previously saved objective samples did not reproduce")
                    cache[key] = (values,ontime,str(source))
                values,ontime,source = cache[key]
                planned = np.asarray(inv.vector(row),float)
                run_values.append([100*float(np.mean(values[k]<=planned[k])) for k in range(3)]+[100*ontime])
                quantiles.append(np.sort(values,axis=1)[:,799])
                if (j+1)%50==0:
                    status("evaluating_missing_arrivals",completed_runs=completed,total_runs=36,
                        instance=name,combination=job["tag"],seed=job["seed"],plans_done=j+1,plans_total=len(front))
            if job["tag"] in ("a80_80_80","a100_100_100"):
                method = "CCP" if job["tag"]=="a80_80_80" else "WORST"
                ref = perindex[name,job["seed"],method]
                require(Path(ref["source_front"]).resolve()==path.resolve(),"Comparison front differs")
                b = find_bound(read(Path(ref["bounds_source"])),name)
                lo,hi = np.asarray(b["minimum"]),np.asarray(b["maximum"])
                z = (np.asarray(quantiles)-lo)/np.where(hi>lo,hi-lo,1.)
                value = float(hv(z.tolist(),[1.1]*3)/1.331)
                error = abs(value-float(ref["hv"]))
                require(error<=1e-9,"Historical comparison HV failed: "+name+" "+method)
                checks.append(dict(instance=name,kind=method,seed=job["seed"],maximum_error=error))
            med = np.median(np.asarray(run_values),axis=0)
            allrows.append(dict(configuration=packet["instance"]["configuration"],instance=name,
                seed=job["seed"],alpha=int(job["tag"].split("_")[-1])/100,
                **dict(zip(METRICS,map(float,med))),realisations=1000,source=str(path),scenario_digest=digest))
            completed += 1
            status("evaluating_missing_arrivals",completed_runs=completed,total_runs=36)
            print(f"PASS {completed}/36 {name} {job['tag']} {job['seed']}",flush=True)
    extra = read(S10HALF/"EVALUATIONS.json")
    s10files = [(Path(r["evaluation"]),.5) for r in extra]
    tasks = read(S10/"TASKS.json")["tasks"]
    for task in tasks:
        if task["tag"] in ("a80_80_80","a100_100_100"):
            mark = read(S10/"tasks"/task["tag"]/task["entry"]["instance_id"]/str(task["seed"])/"DONE.json")
            s10files.append((Path(mark["attempt"])/"evaluation_1000/EVALUATION.json",
                            int(task["tag"].split("_")[-1])/100))
    require(len(s10files)==18,"S10 panel incomplete")
    digests = {}
    for path,alpha in s10files:
        e = read(path)
        require(e["completed"] and e["scenario_count"]==1000 and e["confidence_vector"]==[alpha]*3,
                "S10 evaluation differs")
        name = e["instance"]
        require(digests.setdefault(name,e["scenario_digest"])==e["scenario_digest"],"S10 samples differ across alpha")
        lookup = {r["decision"]:r for r in e["summaries"]}
        ids = [m["decision"] for m in e["memberships"]]
        require(len(ids)==e["runs"][0]["final_plans"],"S10 membership differs")
        allrows.append(dict(configuration="S10",instance=name,seed=e["runs"][0]["seed"],alpha=alpha,
            **{k:float(np.median([lookup[i][k] for i in ids])) for k in METRICS},
            realisations=1000,source=str(path),scenario_digest=e["scenario_digest"]))
    require(len(allrows)==54,"Coverage panel incomplete")
    summaries = []
    for cfg in ("S0","S7","S10"):
        for alpha in (.5,.8,1.):
            rr = [r for r in allrows if r["configuration"]==cfg and r["alpha"]==alpha]
            require({(r["instance"],r["seed"]) for r in rr}==
                {(f"joint-confirm-{cfg}-{i:03d}",s) for i in (1,2) for s in SEEDS},
                "Coverage pairing incomplete")
            out = dict(configuration=cfg,alpha=alpha,runs=6,realisations=1000)
            for k in METRICS:
                q = np.quantile([r[k] for r in rr],[.25,.5,.75],method="linear")
                out.update({k+"_q25":float(q[0]),k+"_median":float(q[1]),k+"_q75":float(q[2])})
            summaries.append(out)
    treatments = []
    for cfg in ("S0","S7"):
        for method in ("EV","CCP","WORST"):
            rr = [r for r in per if r["configuration"]==cfg and r["method"]==method]
            require(len(rr)==6,"Treatment panel incomplete")
            delta = [100*(float(r["hv"])/float(perindex[r["instance"],int(r["seed"]),"EV"]["hv"])-1) for r in rr]
            treatments.append(dict(configuration=cfg,method=method,
                mean_hv=float(np.mean([float(r["hv"]) for r in rr])),paired_percent=float(np.mean(delta))))
    old_summary = csvread(CMP/"SUMMARY.csv")
    for r in treatments:
        ref = next(x for x in old_summary if x["configuration"]==r["configuration"] and x["method"]==r["method"])
        require(abs(r["mean_hv"]-float(ref["mean_HV"]))<=1e-9,"Treatment mean differs")
        if r["method"]!="EV":
            require(abs(r["paired_percent"]-float(ref["paired_delta_HV_percent"]))<=1e-9,"Treatment paired change differs")
    for r in csvread(S10REPORT/"TREATMENTS_S10.csv"):
        if r["statistic"]=="P80":
            treatments.append(dict(configuration="S10",method={"EV":"EV","CCP":"CCP","Worst case":"WORST"}[r["formulation"]],
                mean_hv=float(r["mean_HV"]),paired_percent=float(r["paired_delta_percent_mean"])))
    require(len(treatments)==9,"Treatment summary incomplete")
    csvwrite(OUT/"COVERAGE_PER_RUN.csv",allrows)
    csvwrite(OUT/"COVERAGE_SUMMARY.csv",summaries)
    csvwrite(OUT/"TREATMENTS_SUMMARY.csv",treatments)
    csvwrite(OUT/"HISTORICAL_CHECKS.csv",checks)
    coverage = [r"\begin{table}[htbp]",r"\centering",r"\footnotesize",r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Out-of-sample coverage of the objective bounds and whole-batch on-time rates for symmetric confidence vectors on 1,000 independent realisations. Entries are medians [first quartile, third quartile] across six runs, using the median across final-front plans within each run.}",
        r"\label{tab:conf_coverage}",r"\begin{tabular}{lccccc}",r"\toprule",
        r"& & \multicolumn{3}{c}{Coverage (\%)} & \\",r"\cmidrule(lr){3-5}",
        r"Configuration & $\alpha_C=\alpha_E=\alpha_T$ & Cost & Emissions & Makespan & On-time rate (\%) \\",
        r"\midrule"]
    for index,r in enumerate(summaries):
        if index and index%3==0:
            coverage.append(r"\midrule")
        cells = [f"{r[k+'_median']:.2f} [{r[k+'_q25']:.2f}, {r[k+'_q75']:.2f}]" for k in METRICS]
        coverage.append(f"{r['configuration'] if index%3==0 else ''} & {r['alpha']:g} & "+" & ".join(cells)+r" \\")
    coverage += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    treatment = [r"\begin{table}[htbp]",r"\centering",r"\footnotesize",r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Mean HV computed from marginal P80 objective values on 1,000 independent realisations, and mean paired relative HV changes against EV, across six runs per configuration.}",
        r"\label{tab:treatments}",r"\begin{tabular}{lrrrrrr}",r"\toprule",
        r"& & \multicolumn{3}{c}{Mean HV} & \multicolumn{2}{c}{Mean paired change (\%)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
        r"Configuration & Batches & EV & CCP & Worst case & CCP & Worst case \\",r"\midrule"]
    for cfg,batches in (("S0",20),("S7",30),("S10",50)):
        rr = {r["method"]:r for r in treatments if r["configuration"]==cfg}
        treatment.append(f"{cfg} & {batches} & "+" & ".join(f"{rr[m]['mean_hv']:.4f}" for m in ("EV","CCP","WORST"))+
            " & "+" & ".join(f"{rr[m]['paired_percent']:.2f}" for m in ("CCP","WORST"))+r" \\")
    treatment += [r"\bottomrule",r"\end{tabular}",r"\smallskip",r"\begin{minipage}{\linewidth}\footnotesize",
        r"\textit{Note:} All formulations share evaluation realisations and HV bounds within each instance. Relative changes are computed for matched instance--seed pairs and then averaged. Absolute HV values are not directly comparable across configurations.",
        r"\end{minipage}",r"\end{table}"]
    for filename,lines in (("COVERAGE_TABLE.tex",coverage),("TREATMENTS_TABLE.tex",treatment)):
        (OUT/filename).write_text("\n".join(lines)+"\n")
    for path,digest in SOURCES.items():
        require(sha(path)==digest,"Original input changed: "+path)
    save(OUT/"SOURCE_FILES.json",SOURCES)
    summary = ("PASS: coverage 54/54 runs; historical CCP/WORST HV checks 24/24.\n"
        "Searches and training: 0. Existing realisations and reporting bounds retained.\n"+
        json.dumps(COUNTS)+"\n\n"+"\n".join(coverage)+"\n\n"+"\n".join(treatment)+
        f"\n\nElapsed: {time.monotonic()-START:.1f} seconds.\nOutput: {OUT}\n")
    (OUT/"SUMMARY.txt").write_text(summary)
    status("complete",completed=True,completed_runs=36,total_runs=36)
    print(summary,flush=True)


if __name__=="__main__":
    try:
        main()
    except BaseException as error:
        message = f"STOP: {type(error).__name__}: {error}"
        status("stopped",completed=False,error=message)
        (OUT/"SUMMARY.txt").write_text(message+"\n")
        raise
