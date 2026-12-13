"""Add only S10 alpha=.5 evaluation on the original shared 1000 realisations."""
import sys
import os
import csv
import json
import time
import shutil
import hashlib
import subprocess
import fcntl
from pathlib import Path
import numpy as np

EXP = Path.home() / "uncertainty-learning-components/expanda"
ROOT = EXP/"results/s10_confidence_ev_20261208T134640Z_15729"
HERE = ROOT/"code/expanda/s10_frozen_extension_v1"
WORKER = HERE/"worker.py"
OUT = Path(sys.argv[1]).resolve()
START = time.monotonic()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write(p, value):
    with Path(p).open("x") as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def status(stage, **extra):
    p = OUT/"STATUS.json"
    temp = OUT/"STATUS.tmp"
    temp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),
        elapsed_seconds=time.monotonic()-START,new_searches=0,training_updates=0,
        **extra),indent=2)+"\n")
    temp.replace(p)


def inspect_old():
    ev = EXP/"results/ev_ccp_worst_1000_20261204T200322Z_210469"
    conf = EXP/"transformer_ppo_runs/diagnostics/ccp_confidence_grid_shared_sl_phase2_v1"
    lines = []
    for name in ("REPORT.txt","SUMMARY.csv"):
        p = ev/name
        if p.exists():
            lines += ["FILE: "+str(p),p.read_text(encoding="utf-8-sig")[:14000]]
    p = ev/"PER_RUN_HV.csv"
    with p.open(encoding="utf-8-sig",newline="") as f:
        rr = list(csv.DictReader(f))
    lines += ["PER_RUN fields: "+", ".join(rr[0]),"PER_RUN count: "+str(len(rr))]
    for cfg in ("S0","S7"):
        rows = [r for r in rr if r.get("configuration")==cfg]
        lines += [json.dumps(r,ensure_ascii=False) for r in rows[:2]]
    p = ev/"SOURCE_FILES.json"
    if p.exists():
        x = read(p)
        lines += ["SOURCE_FILES type: "+type(x).__name__]
        if isinstance(x,dict):
            interesting = [str(k) for k in x if any(w in str(k) for w in
                (".py","EVALUATION.json","PLAN.json","INPUTS.json","SCENARIOS"))]
            lines += interesting[:60]
    for name in ("INPUT_AUDIT.json","COMPLETE.json"):
        p = ev/name
        if p.exists():
            lines += ["FILE: "+str(p),json.dumps(read(p),ensure_ascii=False)[:5000]]
    lines += ["EV top-level: "+", ".join(p.name for p in sorted(ev.iterdir()))]
    for tag in ("a50_50_50","a80_80_80","a100_100_100"):
        p = conf/"variants"/tag/"VARIANT_COMPLETE.json"
        if not p.exists():
            lines += ["MISSING: "+str(p)]
            continue
        v = read(p)
        lines += ["VARIANT: "+str(p),"KEYS: "+", ".join(v)]
        for name in v.get("evaluations",[]):
            x = read(name)
            if x.get("configuration") not in ("S0","S7"):
                continue
            lines += ["EVALUATION: "+str(name),
                json.dumps({k:x.get(k) for k in ("configuration","instance","scenario_count",
                    "scenario_seed","scenario_digest","scenario_source")},ensure_ascii=False),
                "KEYS: "+", ".join(x)]
            if x.get("runs"):
                lines += ["FIRST RUN: "+json.dumps(x["runs"][0],ensure_ascii=False)[:3500]]
            if x.get("summaries"):
                m = x["summaries"][0]
                lines += ["FIRST SUMMARY: "+json.dumps(m,ensure_ascii=False)[:2500]]
            break
    (OUT/"OLD_RESULTS_AUDIT.txt").write_text("\n".join(lines)+"\n")


def main():
    require(OUT.parent==EXP/"joint_cm_runs/tables_1000","Wrong output directory")
    lock = Path(__file__).open("r")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(np.__version__=="1.23.5","Unexpected NumPy version")
    require(sha(WORKER)=="5054dd9a15eb2bc66b79b1f18963bfbf617a111761b6d41903200e09e25ca849",
            "Original evaluation worker hash differs")
    status("checking_inputs",completed_runs=0,total=6)
    try:
        inspect_old()
    except Exception as error:
        (OUT/"OLD_RESULTS_AUDIT.txt").write_text(
            f"Old-results inspection incomplete: {type(error).__name__}: {error}\n")
        print("Old-results inspection incomplete; details saved separately.",flush=True)
    sys.path.insert(0,str(HERE))
    import s10_common as common
    plan = read(ROOT/"PLAN.json")
    tasks = read(ROOT/"TASKS.json")["tasks"]
    chosen = [t for t in tasks if t["tag"]=="a50_50_50"]
    require(len(chosen)==6,"Expected six alpha=.5 tasks")
    protected = {str(p):sha(p) for p in
        (ROOT/"PLAN.json",ROOT/"TASKS.json",ROOT/"STATUS.json",ROOT/"FAILED_TASKS.json",
         WORKER,HERE/"s10_common.py")}
    rows = []
    finished = []
    for number,task in enumerate(chosen,1):
        memory = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
                      if x.startswith("MemAvailable:"))/1024**2
        require(memory>=4 and os.getloadavg()[0]<len(os.sched_getaffinity(0))-1,
                "Insufficient spare resources; previous completed evaluations retained")
        name,seed = task["entry"]["instance_id"],task["seed"]
        td = ROOT/"tasks"/task["tag"]/name/str(seed)
        mark = common.done(td,common.canonical(dict(plan=plan["sha256"],task=task)))
        require(mark is not None,"Original task incomplete")
        reference = next(t for t in tasks if t["tag"]=="a80_80_80"
                         and t["entry"]["instance_id"]==name and t["seed"]==seed)
        refmark = common.done(ROOT/"tasks"/"a80_80_80"/name/str(seed),
                             common.canonical(dict(plan=plan["sha256"],task=reference)))
        require(refmark is not None,"CCP comparison record incomplete")
        ref = read(Path(refmark["attempt"])/"evaluation_1000/EVALUATION.json")
        require(ref["scenario_count"]==1000,"Reference realisations differ")
        stem = Path(plan["scenarios"][name]["fresh_1000"])
        meta = read(stem.with_suffix(".json"))
        require(meta["size"]==1000 and sha(stem.with_suffix(".npz"))==meta["data_sha256"],
                "Frozen realisations invalid")
        protected[str(stem.with_suffix(".json"))] = sha(stem.with_suffix(".json"))
        protected[str(stem.with_suffix(".npz"))] = meta["data_sha256"]
        folder = OUT/(name+"_"+str(seed))
        (folder/"search").mkdir(parents=True)
        for filename in ("configuration.json","RUN_COMPLETE.json","final_feasible_nondominated.json"):
            src = Path(mark["attempt"])/"search"/filename
            dst = folder/"search"/filename
            protected[str(src)] = sha(src)
            shutil.copyfile(src,dst)
            require(sha(dst)==protected[str(src)],"Search record copy differs")
        write(folder/"TASK.json",task)
        log = folder/"evaluation.log"
        status("evaluating_saved_front",completed_runs=number-1,total=6,instance=name,
               seed=seed,log=str(log))
        with log.open("x") as f:
            subprocess.run([sys.executable,"-B","-u",str(WORKER),"--root",str(ROOT),
                "--task",str(folder/"TASK.json"),"--attempt",str(folder),
                "--mode","evaluate","--count","1000"],stdout=f,stderr=subprocess.STDOUT,check=True)
        x = read(folder/"evaluation_1000/EVALUATION.json")
        require(x["completed"] and x["scenario_count"]==1000 and
                x["scenario_digest"]==ref["scenario_digest"] and
                x["confidence_vector"]==[.5,.5,.5],"Completed evaluation identity differs")
        lookup = {r["decision"]:r for r in x["summaries"]}
        ids = [r["decision"] for r in x["memberships"]]
        for metric in ("coverage_cost","coverage_emission","coverage_makespan","ontime_percent"):
            values = np.asarray([lookup[k][metric] for k in ids],float)
            require(np.isfinite(values).all(),"Nonfinite coverage")
            rows.append(dict(configuration="S10",alpha=.5,instance=name,seed=seed,
                metric=metric,front_median=float(np.median(values)),realisations=1000))
        finished.append(dict(instance=name,seed=seed,evaluation=str(folder/"evaluation_1000/EVALUATION.json"),
                             seconds=x["evaluation_seconds"],scenario_digest=x["scenario_digest"]))
        write(folder/"COMPLETE.json",finished[-1])
        print(f"PASS {number}/6 {name} {seed}; shared 1000 realisations.",flush=True)
    for path,digest in protected.items():
        require(sha(path)==digest,"Original input changed: "+path)
    write(OUT/"SOURCE_FILES.json",protected)
    write(OUT/"EVALUATIONS.json",finished)
    with (OUT/"COVERAGE_PER_RUN.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = []
    for metric in ("coverage_cost","coverage_emission","coverage_makespan","ontime_percent"):
        v = [r["front_median"] for r in rows if r["metric"]==metric]
        require(len(v)==6,"Incomplete coverage panel")
        q = np.quantile(v,[.25,.5,.75],method="linear")
        cells.append(f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]")
    line = "S10 & 0.5 & "+" & ".join(cells)+r" \\"
    text = ("PASS: 6/6 saved alpha=.5 fronts evaluated on original shared 1000 realisations.\n"
            "New searches: 0; training: 0; original files unchanged.\n"
            "Coverage row (cost, emissions, makespan, on-time):\n"+line+"\n"
            f"Elapsed: {time.monotonic()-START:.1f} seconds.\n"
            "S0/S7 source audit: "+str(OUT/"OLD_RESULTS_AUDIT.txt")+"\n")
    (OUT/"SUMMARY.txt").write_text(text)
    status("complete",completed_runs=6,total=6,completed=True)
    print(text,flush=True)


if __name__=="__main__":
    try:
        main()
    except BaseException as error:
        message = f"STOP: {type(error).__name__}: {error}"
        status("stopped",completed=False,error=message)
        (OUT/"SUMMARY.txt").write_text(message+"\n")
        raise
