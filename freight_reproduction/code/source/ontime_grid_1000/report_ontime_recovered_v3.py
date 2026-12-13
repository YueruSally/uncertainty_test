"""Report saved 1000-realisation arrivals with the recovered original tie rule."""
import sys
import csv
import ast
import json
import time
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path.home() / "uncertainty-learning-components/expanda/joint_cm_runs"
WORK = ROOT / "ontime_grid_1000"
EVAL = WORK / "run_eval_v2_20261211T135455Z_W9kCuk"
ORIGINAL = WORK / "restore_ontime_v1.py"
SELECTOR = ROOT.parent / "analysis_check/pooled/coverage_pooled54_20261207T124855906989Z/pooled_coverage.py"
ATTR = ROOT.parent / "analysis_check/pooled/confidence_attribution_5000_20261207T123111031064Z/attribute.py"
OUT = Path(sys.argv[1]).resolve()
START = time.monotonic()
NS = None

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def csvread(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(name, data):
    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(p)

def main():
    global NS
    require(OUT.parent == WORK and OUT.is_dir() and not (OUT/"STATUS.json").exists(),
            "Output directory already used or incorrect")
    write("STATUS.json", dict(stage="checking_original_selection", completed=False,
          pid=__import__("os").getpid(), new_searches=0, new_evaluations=0, training_updates=0))
    expected = {
        ORIGINAL:"762dc26c7a3a6aea5885f56e5dcb39a96195ba6f5268b9be15da7613260b1d94",
        SELECTOR:"7ce5ee19274ce5a5a5921955ed85348d3c2215259636c949fafe4e32e19baf76",
        ATTR:"b0cabc423e8073c2ed16dc85046671b648eb418f607fd1af6a9c69d964b25dc6"
    }
    for p,h in expected.items():
        require(sha(p)==h, "Source hash mismatch: "+str(p))
    status = read(EVAL/"STATUS.json")
    require(status["completed"] and status["completed_runs"]==486,
            "All-plan evaluation incomplete")
    source = ORIGINAL.read_text()
    old_note = "Exact ties use the first plan in the saved front, following the verified selection rule."
    new_note = "Ties are resolved lexicographically by decision ID, source solution ID and saved front order, following the original reporting code."
    require(source.count(old_note)==1, "Caption marker differs")
    source = source.replace(old_note,new_note,1)
    saved_argv = sys.argv[:]
    sys.argv = [str(ORIGINAL),str(OUT),"report"]
    NS = {"__name__":"saved_reporting_library","__file__":str(ORIGINAL)}
    exec(compile(source,str(ORIGINAL)+"[reporting-only]","exec"),NS)
    sys.argv = saved_argv
    for p in (*expected, Path(__file__), EVAL/"STATUS.json",
              EVAL/"SUMMARY.txt", EVAL/"PLAN_AUDIT.csv",
              EVAL/"VERIFIED_FRONT_AND_COST_PER_RUN.csv"):
        NS["keep"](p)

    selectors = []
    for p,name in ((SELECTOR,"select"),(ATTR,"selected")):
        text = p.read_text()
        nodes = [n for n in ast.parse(text).body
                 if isinstance(n,ast.FunctionDef) and n.name==name]
        require(len(nodes)==1,"Original selection function not unique")
        node = nodes[0]
        fragment = "\n".join(text.splitlines()[node.lineno-1:node.end_lineno])+"\n"
        env = {}
        exec(compile(fragment,str(p)+":"+str(node.lineno),"exec"),env)
        selectors.append(env[name])

    def selected_indices(front):
        rows = []
        for i,r in enumerate(front):
            require("source_solution_id" in r, "Missing source solution ID")
            rows.append(dict(
                makespan_bound=float(r["optimisation_objectives"]["makespan"]),
                cost_bound=float(r["optimisation_objectives"]["cost"]),
                decision_id=NS["exact_id"](r),
                source_solution_id=r["source_solution_id"],
                front_row=i
            ))
        picks = {}
        for objective in ("makespan","cost"):
            a = selectors[0](rows,objective)
            b = selectors[1](rows,objective)
            require(a==b,"Original selector implementations disagree")
            picks[objective] = int(a["front_row"])
        return picks

    def recovered_counts(front, values):
        picks = selected_indices(front)
        return [float(np.median(values)),float(values[picks["makespan"]]),
                float(values[picks["cost"]])]

    NS["selected_counts"] = recovered_counts
    jobs,historical,cache,contexts = NS["inventory"]()
    checks = NS["check_historical"](historical)
    require(checks==36,"Expected all 36 historical checks")
    print("PASS: original selection rule; historical appendix 36/36.",flush=True)

    audit = {}
    for r in csvread(EVAL/"PLAN_AUDIT.csv"):
        key = (r["instance"],r["decision"])
        require(key not in audit,"Duplicate per-plan record")
        count,den = int(r["ontime_count"]),int(r["denominator"])
        require(den>0 and den%1000==0 and 0<=count<=den,"Invalid saved rate counts")
        require(r["scenario_digest"]==contexts[r["instance"]]["digest"],
                "Saved realisations differ")
        require(Path(r["source"]).is_file(),"Saved plan-array file is missing")
        audit[key] = (count,den)
    verified = {}
    for r in csvread(EVAL/"VERIFIED_FRONT_AND_COST_PER_RUN.csv"):
        key = (r["configuration"],r["combination"],r["instance"],
               int(r["seed"]),r["selection"])
        require(key not in verified,"Duplicate verified per-run record")
        verified[key] = r
    require(len(verified)==972,"Verified panel incomplete")

    rows, selection_audit = [], []
    seen = set()
    checked = 0
    for (cfg,tag,name,seed),job in sorted(jobs.items()):
        front = job["front"]
        ids = [NS["exact_id"](r) for r in front]
        entries = [audit[name,k] for k in ids]
        seen.update((name,k) for k in ids)
        denoms = {v[1] for v in entries}
        require(len(denoms)==1,"Inconsistent run denominators")
        den = denoms.pop()
        require(den=={"S0":20,"S7":30,"S10":50}[cfg]*1000,"Batch count differs")
        values = [v[0] for v in entries]
        picks = selected_indices(front)
        oldcost = min(range(len(front)),
            key=lambda i:float(front[i]["optimisation_objectives"]["cost"]))
        for sel,value in (("front_median",float(np.median(values))),
                          ("minimum_cost",float(values[oldcost]))):
            old = verified[cfg,tag,name,seed,sel]
            require(int(old["ontime_units2"])==int(round(2*value))
                and int(old["denominator"])==den,"Saved verified counts do not reproduce")
            checked += 1
        for selector,objective in (("minimum_makespan","makespan"),("minimum_cost","cost")):
            i = picks[objective]
            minimum = float(front[i]["optimisation_objectives"][objective])
            first = min(range(len(front)),
                key=lambda j:float(front[j]["optimisation_objectives"][objective]))
            selection_audit.append(dict(configuration=cfg,combination=tag,
                instance=name,seed=seed,selection=selector,selected_decision=ids[i],
                source_solution_id=front[i]["source_solution_id"],front_row_zero_based=i,
                tied_plans=sum(float(r["optimisation_objectives"][objective])==minimum for r in front),
                differs_from_first_minimum=(i!=first),source_front=job["source"]["front_path"]))
        for sel,value in zip(NS["SELECTORS"],recovered_counts(front,values)):
            units2=int(round(2*value))
            rows.append(dict(configuration=cfg,combination=tag,instance=name,seed=seed,
                selection=sel,ontime_percent=units2*50/den,ontime_units2=units2,
                denominator=den,realisations=1000,scenario_digest=contexts[name]["digest"],
                source_front=job["source"]["front_path"]))
    require(len(rows)==1458 and checked==972,"Final panel incomplete")
    require(seen==set(audit),"Per-plan inventory differs from completed evaluation")
    filled,paragraph = NS["report"](rows)
    NS["csvout"]("SELECTION_AUDIT.csv",selection_audit)
    for p,h in NS["SOURCES"].items():
        require(sha(Path(p))==h,"Source changed during reporting: "+p)
    NS["save"]("SOURCE_FILES.json",NS["SOURCES"])
    note = (
        "Selection rule recovered from pooled_coverage.py:37-38 and attribute.py:37-39.\n"
        "Minimum bound first, then decision_id, source_solution_id, front_row.\n"
        "Applied consistently to S0, S7 and S10. Previous S10 worker selections "
        "used the first minimum; this table derives selections afresh from frozen fronts.\n"
        "Historical 5000-realisation medians: 36/36 match published rounding.\n"
        "Saved 1000-realisation whole-front/first-minimum-cost counts: 972/972 match.\n"
        "No new search, training or objective evaluation.\n"
    )
    (OUT/"METHOD_NOTE.txt").write_text(note)
    summary = (
        "PASS: complete S0/S7/S10 on-time table; original 1000 realisations.\n"+
        note+"\n"+json.dumps(filled,ensure_ascii=False)+"\n\n"+paragraph+"\n\n"+
        f"Table: {OUT/'CONF_ONTIME.tex'}\n"+
        f"Paragraph: {OUT/'FILLED_PARAGRAPH.tex'}\n"+
        f"Paired changes and decrease counts: {OUT/'ONTIME_SUMMARY.csv'}\n"+
        f"Elapsed: {time.monotonic()-START:.1f} seconds.\n"
    )
    (OUT/"SUMMARY.txt").write_text(summary)
    write("STATUS.json",dict(stage="complete",completed=True,final_table_ready=True,
        runs=486,new_searches=0,training_updates=0,new_evaluations=0,
        elapsed_seconds=time.monotonic()-START))
    NS["progress"]("final on-time table complete; "+str(OUT/"CONF_ONTIME.tex"))
    print(summary,flush=True)

if __name__=="__main__":
    try:
        main()
    except Exception as e:
        message=f"STOP: {type(e).__name__}: {e}"
        write("STATUS.json",dict(stage="stopped",completed=False,error=message,
            new_searches=0,new_evaluations=0,training_updates=0))
        (OUT/"SUMMARY.txt").write_text(message+"\n")
        print(message,flush=True)
        raise
