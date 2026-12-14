"""Recompute saved P80-front HVs and summarise the S10 diagnostic runs."""
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from statistics import mean

work, pkg, run, release = map(lambda s: Path(s).resolve(), sys.argv[1:])
sys.path.insert(0, str(pkg / 'code'))
import confidence as c

def require(ok, message):
    if not ok:
        raise ValueError(str(message))

def same(a, b, label):
    require(math.isfinite(float(a)) and math.isfinite(float(b)) and
            abs(float(a) - float(b)) <= 1e-9, (label, a, b))

def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def copy_new(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as src, dest.open('xb') as out:
        import shutil
        shutil.copyfileobj(src, out)

def csv_bytes(blob):
    return list(csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))

def pct(value, baseline):
    require(baseline > 0, 'Zero baseline HV')
    return 100 * (value / baseline - 1)

bounds_rel = 'data/s10/HV_BOUNDS.json'
runs_rel = 'data/s10/OOS_PER_RUN_HV.csv'
summary_rel = 'data/coverage/TREATMENTS_SUMMARY.csv'
with zipfile.ZipFile(release) as z:
    def member(rel):
        matches = [n for n in z.namelist() if n == rel or n.endswith('/' + rel)]
        require(len(matches) == 1, (rel, matches))
        return z.read(matches[0])
    bounds_blob = member(bounds_rel)
    refs = csv_bytes(member(runs_rel))
    table15 = csv_bytes(member(summary_rel))

bounds_file = pkg / bounds_rel
require(bounds_file.read_bytes() == bounds_blob,
        'Staged bounds differ from the verified ZIP')
rules = json.loads(bounds_blob)['instances']
bounds_hash = hashlib.sha256(bounds_blob).hexdigest()
copy_new(bounds_file, work / 'reference/HV_BOUNDS.json')

arms = ('Enhanced_EV', 'Enhanced_CCP', 'Shared_C_off')
controls = ('EV', 'a80_80_80')
pairs = [(f'joint-confirm-S10-{i:03d}', seed)
         for i in (1, 2) for seed in (993001, 993002, 993003)]
refrows = [r for r in refs if r['instance'] in {p[0] for p in pairs}
           and r['realisations'] == '1000' and r['statistic'].upper() == 'P80'
           and r['combination'] in controls]
ref = {(r['instance'], int(r['seed']), r['combination']): float(r['hv']) for r in refrows}
require(len(refrows) == len(ref) == 12, 'Expected twelve distinct Table 15 controls')
write_csv(work / 'reference/Table15_S10_controls.csv', refrows)

rr = c.rows(work / 'PER_RUN.csv')
idx = {(r['instance'], int(r['seed']), r['arm']): r for r in rr}
require(len(rr) == 18 and set(idx) == {(n,s,a) for n,s in pairs for a in arms},
        'Expected eighteen distinct diagnostic runs')

audit = []
for name, seed in pairs:
    values = {}
    rule = rules[name]
    require(list(rule['reference']) == [1.1]*3 and abs(rule['divisor']-1.331) < 1e-12,
            ('Unexpected reference or divisor', name))
    for tag in (*controls, *arms):
        control = tag in controls
        src = run / f'{name}_{seed}' / ('archive' if control else tag)
        dest = work / 'runs' / name / str(seed) / tag
        receipt = c.read(src / 'score.json')[tag]
        copy_new(src / 'score.json', dest / 'score.json')
        if not control:
            copy_new(src / 'search.json', dest / 'search.json')
            copy_new(src / 'result.json', dest / 'result.json')
            search = c.read(src / 'search.json')
            same(search['optimisation_seconds'], idx[name,seed,tag]['search_seconds'],
                 (name,seed,tag,'runtime'))
            if tag == 'Shared_C_off':
                counts = search['selection']['C']
                require(counts['calls'] > 0 and counts['switches'] == 0, (src, counts))
                same(100*counts['switches']/counts['calls'],
                     idx[name,seed,tag]['C_replacement_pct'], (src,'C replacement rate'))

        for panel in ('100', '1000'):
            item = receipt[panel]
            require(Path(item['bounds']).resolve() == bounds_file.resolve()
                    and item['bounds_key'] == name, (src, panel, 'bounds source'))
            points = dest / f'P80_{panel}.csv'
            copy_new(item['points'], points)
            ps = [[float(r[k]) for k in ('cost', 'emissions', 'makespan')]
                  for r in c.rows(points)]
            value = float(c.hv(ps, rule))
            same(value, item['hv'], (src,panel,'score receipt'))
            if control and panel == '1000':
                same(value, ref[name,seed,tag], (src,'release Table 15'))
            if not control:
                same(value, idx[name,seed,tag]['HV_'+panel], (src,panel,'PER_RUN'))
            values[tag,panel] = value
            audit.append(dict(instance=name,seed=seed,method=tag,panel=panel,
                              plans=len(ps),recomputed_hv=value,receipt_hv=item['hv'],
                              absolute_error=abs(value-float(item['hv'])),
                              bounds_file='reference/HV_BOUNDS.json',bounds_key=name,
                              bounds_sha256=bounds_hash,points=str(points.relative_to(work)),
                              archive_score_source=str((src/'score.json').resolve()),
                              original_front=item['front'],scenario_digest=item['digest']))
    for panel in ('100','1000'):
        for arm in arms:
            r = idx[name,seed,arm]
            same(values['EV',panel], r['Table15_EV_'+panel], (name,seed,panel,'EV denominator'))
            same(pct(values[arm,panel],values['EV',panel]), r['vs_Table15_EV_pct_'+panel],
                 (name,seed,arm,panel,'paired delta'))
        same(pct(values['Enhanced_CCP',panel],values['Enhanced_EV',panel]),
             idx[name,seed,'Enhanced_CCP']['Enhanced_CCP_vs_Enhanced_EV_pct_'+panel],
             (name,seed,panel,'E1 paired delta'))

for tag, method in [('EV','EV'), ('a80_80_80','CCP')]:
    entry, = [r for r in table15 if r['configuration']=='S10' and r['method'].upper()==method]
    same(mean(ref[n,s,tag] for n,s in pairs), entry['mean_hv'], (method,'Table 15 mean HV'))
    same(mean(pct(ref[n,s,tag],ref[n,s,'EV']) for n,s in pairs),
         entry['paired_percent'], (method,'Table 15 mean paired change'))

write_csv(work/'HV_AUDIT.csv', audit)
summary = []
for panel in ('1000','100'):
    for arm in arms:
        group = [idx[n,s,arm] for n,s in pairs]
        deltas = [float(r['vs_Table15_EV_pct_'+panel]) for r in group]
        e1 = [float(r['Enhanced_CCP_vs_Enhanced_EV_pct_'+panel])
              for r in group] if arm=='Enhanced_CCP' else []
        summary.append(dict(
            configuration='S10',panel=panel,arm=arm,runs=len(group),
            mean_hv=mean(float(r['HV_'+panel]) for r in group),
            mean_paired_delta_vs_Table15_EV_pct=mean(deltas),
            wins_vs_Table15_EV=sum(x>0 for x in deltas),
            mean_paired_delta_vs_Enhanced_EV_pct=mean(e1) if e1 else '',
            wins_vs_Enhanced_EV=sum(x>0 for x in e1) if e1 else '',
            mean_search_seconds=mean(float(r['search_seconds']) for r in group),
            C_switches_total=sum(int(r['C_switches']) for r in group) if arm=='Shared_C_off' else '',
            C_calls_total=sum(int(r['C_calls']) for r in group) if arm=='Shared_C_off' else ''))
write_csv(work/'SUMMARY.csv', summary)

with (work/'README.md').open('x') as f:
    f.write('# S10 selector diagnostics\n\n'
            'PER_RUN.csv contains the 18 diagnostic runs. SUMMARY.csv reports six-run means '
            'and the arithmetic mean of paired percentage changes for each panel. '
            'Panel 1000 is independent. Panel 100 uses the original optimisation scenarios.\n\n'
            'HV_AUDIT.csv links each recomputed HV to a package-relative points file and '
            'the archived instance bounds. Table15_S10_controls.csv contains the twelve '
            'independent-panel reference rows in reference/. Original absolute paths in '
            'the run receipts identify their sources on server 41.\n\n'
            'scripts/original_run.py and scripts/resumed_run.py are the exact server drivers. '
            'Re-executing the search drivers requires the original server archive. '
            'scripts/verify_and_summarise.py records the packaging checks.\n\n'
            f'Original run directory: {run}\n\nReference ZIP: {release}\n\n'
            f'Archived bounds SHA-256: {bounds_hash}\n')
print('PASS: 12 Table 15 controls and 18 diagnostics on the independent panel.')
print('PASS: the same instance bounds also reproduced all 30 optimisation-panel HVs.')
print('PASS: Table 15 S10 means, paired changes, search times and C-off rates.')
print('Bounds SHA-256:', bounds_hash)
print('Maximum HV difference against score receipts:', max(r['absolute_error'] for r in audit))
