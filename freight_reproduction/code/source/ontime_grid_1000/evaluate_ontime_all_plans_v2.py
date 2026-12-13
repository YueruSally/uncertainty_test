"""Evaluate all saved plans; leave unresolved minimum-makespan selection unpublished."""
import ast
import hashlib
from pathlib import Path

ORIGINAL = Path(__file__).with_name("restore_ontime_v1.py")
EXPECTED = "762dc26c7a3a6aea5885f56e5dcb39a96195ba6f5268b9be15da7613260b1d94"
raw = ORIGINAL.read_bytes()
if hashlib.sha256(raw).hexdigest() != EXPECTED:
    raise SystemExit("STOP: original script hash mismatch")
source = raw.decode("utf-8")
tree = ast.parse(source)
node = next(n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "check_historical")
assignment = next(n for n in node.body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "expected" for t in n.targets))
published = ast.literal_eval(assignment.value)
lines = source.splitlines(keepends=True)
old_function = "".join(lines[node.lineno-1:node.end_lineno])
new_function = '''def check_historical(rows):
    stats = summarise(paired(rows))
    lookup = {(r["configuration"],r["changed_alpha"],r["level"],r["selection"]):r
              for r in stats}
    checks = []
    passed = 0
    for cfg, entries in PUBLISHED.items():
        for (axis, level), values in zip(itertools.product(("C","E","T"),(.5,1.)), entries):
            for sel, value in zip(SELECTORS, values):
                actual = lookup[cfg,axis,level,sel]["median"]
                verified = sel != "minimum_makespan"
                checks.append(dict(configuration=cfg, axis=axis, level=level,
                    selection=sel, actual_first_candidate=actual, published=value,
                    scope="verified" if verified else "unresolved_do_not_publish"))
                if verified:
                    require(abs(actual-value) <= .00500001,
                        "Whole-front/minimum-cost historical check failed: " +
                        str((cfg,axis,level,sel,actual,value)))
                    passed += 1
    require(passed == 24, "Expected 24 verified historical entries")
    save("HISTORICAL_SELECTION_CHECK.json", checks)
    return passed
'''

def change(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit("STOP: unexpected source marker: " + old[:100])
    source = source.replace(old, new, 1)

change(old_function, new_function)
change("SOURCES = {}", "SOURCES = {str(ORIGINAL): EXPECTED}")
change(
    '            for sel, value in zip(SELECTORS, selected_counts(job["front"], vals)):\n'
    '                units2 = int(round(2*value))',
    '            for sel, value in zip(SELECTORS, selected_counts(job["front"], vals)):\n'
    '                if sel == "minimum_makespan":\n'
    '                    continue\n'
    '                units2 = int(round(2*value))')
if source.count("len(rows)//3") != 2:
    raise SystemExit("STOP: unexpected progress counters")
source = source.replace("len(rows)//3", "len(rows)//2")
change('require(len(rows)==486*3,"Incomplete final panel")',
       'require(len(rows)==486*2,"Incomplete verified panel")')
change('    filled,text = report(rows)',
       '    csvout("VERIFIED_FRONT_AND_COST_PER_RUN.csv", rows)\n'
       '    filled = dict(minimum_makespan_selection="unresolved", final_table_ready=False)\n'
       '    text = "All-plan evaluation complete. Minimum-makespan column and [n]-[u] remain unpublished pending the original selection rule."')
change(
    'PREFLIGHT PASS; frozen runs=486; historical selection checks=36/36.',
    'PREFLIGHT PASS; frozen runs=486; whole-front/minimum-cost checks=24/24; minimum-makespan reporting pending.')
change(
    'f"Historical selection-rule checks={checks}/36.\\n"',
    'f"Verified whole-front/minimum-cost checks={checks}/24.\\n"')
change(
    'f"LaTeX table: {OUT/\'CONF_ONTIME.tex\'}\\n"',
    'f"Per-plan audit: {OUT/\'PLAN_AUDIT.csv\'}\\n"')
change(
    'f"Full paired records: {OUT/\'ONTIME_PAIRED_CHANGES.csv\'}\\n"',
    'f"Verified per-run records: {OUT/\'VERIFIED_FRONT_AND_COST_PER_RUN.csv\'}\\n"')
change(
    'save("STATUS.json",dict(stage="complete",completed=True,completed_runs=486,',
    'save("STATUS.json",dict(stage="evaluation_complete_selection_pending",completed=True,final_table_ready=False,completed_runs=486,')
change(
    'progress("complete; "+str(OUT/"SUMMARY.txt"))',
    'progress("all-plan evaluation complete; final table pending selection audit; "+str(OUT/"SUMMARY.txt"))')
namespace = {
    "__name__": "__main__", "__file__": str(Path(__file__).resolve()),
    "ORIGINAL": ORIGINAL, "EXPECTED": EXPECTED, "PUBLISHED": published
}
exec(compile(source, str(ORIGINAL)+"[evaluation-only]", "exec"), namespace)
