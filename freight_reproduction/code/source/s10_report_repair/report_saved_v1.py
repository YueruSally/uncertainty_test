"""Repair S10 reporting in memory; read completed records, never run experiments."""
import sys
import os
import csv
import json
import time
import hashlib
import fcntl
from pathlib import Path

ROOT = Path.home() / "uncertainty-learning-components/expanda"
DATA = ROOT / "results/s10_confidence_ev_20261208T134640Z_15729"
HERE = DATA / "code/expanda/s10_frozen_extension_v1"
OUT = Path(sys.argv[1]).resolve()
REPORT_OUT = OUT / "report"
EXPECTED = "215c97c5ebb5fd21e011ae87bc3d9e85d1f2ebc634e6043093c98f053fd93611"
START = time.monotonic()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(name, value):
    p = OUT / name
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(p)


def status(stage, **extra):
    save("STATUS.json", dict(stage=stage, pid=os.getpid(),
         elapsed_seconds=time.monotonic()-START,
         new_searches=0, training_updates=0, new_objective_evaluations=0, **extra))


def main():
    require(OUT.parent == ROOT/"joint_cm_runs/s10_report_repair", "Wrong output directory")
    require(not REPORT_OUT.exists(), "Output already used")
    lock = Path(__file__).open("r")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status("checking_saved_results", completed=False)
    cpus = len(os.sched_getaffinity(0))
    memory = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                  if s.startswith("MemAvailable:"))/1024**2
    require(memory >= 4 and os.getloadavg()[0] < cpus-1, "Insufficient spare resources")
    original = HERE/"report.py"
    require(sha(original) == EXPECTED, "Original report.py checksum differs")
    protected = [original, HERE/"s10_common.py", HERE/"entry.py",
                 DATA/"PLAN.json", DATA/"TASKS.json", DATA/"SMOKE.json",
                 DATA/"STATUS.json", DATA/"FAILED_TASKS.json"]
    before = {str(p):sha(p) for p in protected}
    sys.path.insert(0, str(HERE))
    import s10_common as common
    require(tuple(common.OBJS) == ("cost", "emission", "makespan"), "Objective order differs")
    plan = read(DATA/"PLAN.json")
    tasks = read(DATA/"TASKS.json")["tasks"]
    failed = read(DATA/"FAILED_TASKS.json")
    require(len(tasks) == 168 and not failed["failed"]
            and failed["completed_tasks"] == 168, "Task completion differs")
    counts = {1000:0, 5000:0}
    fronts = []
    identities = set()
    for number,task in enumerate(tasks,1):
        identity = (task["tag"], task["entry"]["instance_id"], int(task["seed"]))
        require(identity not in identities, "Duplicate task")
        identities.add(identity)
        td = DATA/"tasks"/identity[0]/identity[1]/str(identity[2])
        mark = common.done(td, common.canonical(dict(plan=plan["sha256"],task=task)))
        require(mark is not None, "Task verification failed: "+str(identity))
        attempt = Path(mark["attempt"])
        p = attempt/"search/final_feasible_nondominated.json"
        front = read(p)
        require(isinstance(front,list) and len(front)>0, "Empty final front")
        for row in front:
            obj = row["optimisation_objectives"]
            require(isinstance(obj,dict) and all(o in obj for o in common.OBJS),
                    "Unexpected objective fields")
        needed = {1000} if identity[0]=="EV" else {5000}
        if identity[0] in ("a80_80_80","a100_100_100"):
            needed.add(1000)
        found = set()
        for p in attempt.glob("evaluation_*/EVALUATION.json"):
            evaluation = read(p)
            n = int(evaluation["scenario_count"])
            require(n in needed and n not in found, "Unexpected or duplicate evaluation record")
            require(evaluation["summaries"] and evaluation["memberships"], "Empty saved evaluation")
            found.add(n)
            counts[n] += 1
        require(found == needed, "Missing saved evaluation: "+str(identity))
        fronts.append(dict(combination=identity[0],instance=identity[1],seed=identity[2],
                           plans=len(front),attempt=str(attempt)))
        if number%24==0:
            status("checking_saved_results", completed=False, verified_tasks=number, total_tasks=168)
    require(counts == {1000:18,5000:162}, "Saved evaluation counts differ")
    save("VERIFIED_TASKS.json", dict(tasks=fronts,evaluation_counts=counts))
    save("SOURCE_FILES.json", before)
    source = original.read_text()
    old = "[x['optimisation_objectives'] for x in front]"
    new = "[[x['optimisation_objectives'][o] for o in OBJS] for x in front]"
    require(source.count(old)==2, "Expected exactly two objective conversions")
    source = source.replace(old,new)
    old_out = "out=root/('reports_'+str(time.time_ns()));out.mkdir()"
    require(source.count(old_out)==1, "Unexpected report output statement")
    source = source.replace(old_out,"out=REPORT_OUT;out.mkdir()",1)
    namespace = {"__name__":"s10_report_repair_runtime","__file__":str(original)}
    exec(compile(source,str(original)+"[dictionary-objectives]","exec"),namespace)
    namespace["REPORT_OUT"] = REPORT_OUT
    status("building_report_from_saved_records", completed=False, verified_tasks=168)
    folder = namespace["summary"](DATA)
    require(Path(folder)==REPORT_OUT, "Report output differs")
    for p,digest in before.items():
        require(sha(Path(p))==digest, "Protected file changed: "+p)
    note = (
        "\n\n## Reporting repair\n\n"
        "All 168 saved task records passed the original completion verification. "
        "Saved evaluation records: 162 at 5,000 realisations and 18 at 1,000 realisations. "
        "Two dictionary-to-vector conversions were corrected in memory using "
        "cost, emission, makespan order. All statistical calculations are otherwise unchanged. "
        "No new search, training or objective evaluation was performed. "
        "The original driver STATUS.json remains stopped because its reporting call failed; "
        "the repaired report is recorded separately here. The original COMPLETE.json may be absent; "
        "do not interpret this report-only repair time as experiment wall-clock time.\n"
    )
    with (REPORT_OUT/"report.md").open("a") as f:
        f.write(note)
    lines = ["PASS: 168/168 saved tasks verified.",
             "Saved evaluations: 162 x 5,000; 18 x 1,000 realisations.",
             "Original files unchanged; new searches/training/objective evaluations: 0.",
             "Report directory: "+str(REPORT_OUT),
             "",
             "S10 treatments: P80 HV on the common 1,000 realisations",
             "| Formulation | Mean HV | Paired change vs EV (%) [95% CI] | Strict wins / 6 |",
             "|---|---:|---:|---:|"]
    with (REPORT_OUT/"TREATMENTS_S10.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["statistic"]=="P80":
                lines.append(
                    f"| {r['formulation']} | {float(r['mean_HV']):.6f} | "
                    f"{float(r['paired_delta_percent_mean']):+.4f} "
                    f"[{float(r['ci95_low']):+.4f}, {float(r['ci95_high']):+.4f}] | "
                    f"{r['strictly_above_EV']} |")
    lines += ["",f"Reporting repair elapsed: {time.monotonic()-START:.1f} seconds.",
              "Full confidence results: "+str(REPORT_OUT/"CONFIDENCE_SUMMARY_S10.csv"),
              "Appendix: "+str(REPORT_OUT/"APPENDIX_OWN_BOUNDS.csv"),
              "Section 6.7: "+str(REPORT_OUT/"POOLED_54_BOUND_CHANGES.csv")]
    text = "\n".join(lines)+"\n"
    (OUT/"SUMMARY.txt").write_text(text)
    status("complete",completed=True,report=str(REPORT_OUT/"report.md"))
    print(text,flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        message = f"STOP: {type(error).__name__}: {error}"
        status("stopped",completed=False,error=message)
        (OUT/"SUMMARY.txt").write_text(message+"\n")
        raise
