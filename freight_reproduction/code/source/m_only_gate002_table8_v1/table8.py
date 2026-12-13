import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import numpy as np

OUT = Path(__file__).resolve().parent
JOINT = OUT.parent
EXP = JOINT.parent
S0 = JOINT / 'm_only_gate002_s0_pilot_v1'
SOURCE = S0 / 'pilot_v2.py'
SOURCE_SHA = '2d3603f7bf831b81aab3836226ade8f66de908a6f51a1711e6c20787c792ec4a'
SEEDS = (993001, 993002, 993003)
CONFIGS = tuple(f'S{i}' for i in range(9))
METHODS = dict(NSGA2_STANDARD='Standard NSGA-II', BASE='Enhanced NSGA-II', I_RULE='Rule (I)',
               I_LEARN='Transformer (I)', C_RULE='Rule (C)', C_LEARN='Transformer (C)', M_RULE='Rule (M)',
               M_LEARN='Transformer (M)', ICM_HEURISTIC='Rule (I+C+M)', ICM_INDEPENDENT='Separate (I+C+M)',
               ICM_SHARED_SUPERVISED='Shared (I+C+M)', ICM_TERMINAL_PPO='Shared+PPO (I+C+M)',
               ICM_RANDOM_RATE_CONTROLLED='Random (I+C+M)')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)

def csv_save(path, rows):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def status(stage, **fields):
    fields.update(stage=stage, total=54, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat())
    atomic(OUT/'STATUS.json', json.dumps(fields, ensure_ascii=False, indent=2) + '\n')

def journal(note):
    with (JOINT/'progress.md').open('a', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(f'\n- {datetime.now(timezone.utc).isoformat()} | Table 8 M-only 0.02 | {note} | {OUT.name}', file=f)

def capacity():
    allowed = os.sched_getaffinity(0)
    def sample():
        cpus = {}
        for line in Path('/proc/stat').read_text().splitlines():
            name, *counts = line.split()
            if name.startswith('cpu') and name[3:].isdigit() and int(name[3:]) in allowed:
                v = list(map(int, counts[:8]))
                cpus[name] = sum(v), v[3]
        return cpus
    before = sample()
    time.sleep(2)
    idle = 0
    for core, (total, unused) in sample().items():
        dt = total - before[core][0]
        idle += dt > 0 and (unused - before[core][1])/dt >= 0.5
    free = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                if x.startswith('MemAvailable:')) / 1024**2
    print(f'CPU allowed={len(allowed)} idle={idle} free_RAM={free:.1f} GiB free_disk={shutil.disk_usage(OUT).free/1024**3:.1f} GiB', flush=True)
    return idle >= 2 and free >= 3

def names(cfg):
    return [f'joint-confirm-{cfg}-001', f'joint-confirm-{cfg}-002']

def load_inputs():
    require(sha(SOURCE) == SOURCE_SHA, 'S0 pilot_v2.py differs from the completed pilot')
    protocol = read(S0/'PROTOCOL.json')
    require(protocol['method'] == 'M_LEARN' and protocol['panel'] == names('S0')
            and protocol['seeds'] == list(SEEDS) and protocol['search_budget'] == 5000
            and protocol['m_start_generation'] == 10 and protocol['training_updates'] == 0
            and protocol['override'] == {'M.disabled': False, 'M.threshold_scaled': .02}
            and protocol['rule'] == {'P80_order_statistic': 800, 'realisations': 1000}, 'S0 protocol differs')
    bundle = read(S0/'model/BUNDLE.json')
    require(bundle['selected']['epoch'] == 30 and bundle['settings']['architecture'] == 'independent'
            and not bundle['selected']['gates']['M']['disabled']
            and bundle['selected']['gates']['M']['threshold_scaled'] == .02, 'S0 model differs')
    hvfile, bounds = Path(protocol['archived_hv']), Path(protocol['bounds'])
    require(sha(hvfile) == protocol['archived_hv_sha256'] and sha(bounds) == protocol['bounds_sha256'],
            'S0 archived controls or bounds differ')
    standard = {}
    for r in csv_rows(hvfile):
        if (r['table'], r['method'], r['scenario_group']) == ('Table5','NSGA2_STANDARD','fresh_1000'):
            key = (r['configuration'], r['instance'], int(r['seed']))
            v = float(r['hv'])
            require(key not in standard and int(r['evaluation_scenarios']) == 1000 and math.isfinite(v) and v > 0,
                    f'Invalid or duplicate Standard control {key}')
            standard[key] = v
    expected = {(cfg, n, s) for cfg in CONFIGS for n in names(cfg) for s in SEEDS}
    require(set(standard) == expected, 'Expected 54 archived Standard controls')
    return protocol, standard, read(bounds)

def verified_rows(cfg, group, original, standard, bounds):
    from transformer_ppo.archive import exact_hv_3d
    state, protocol = read(group/'STATUS.json'), read(group/'PROTOCOL.json')
    require(state['stage'] == 'complete' and state['completed'] == state['total'] == 6,
            f'{cfg}: six completed pairs required')
    require(protocol['panel'] == names(cfg) and {**protocol, 'panel': original['panel']} == original
            and sha(group/'model/BUNDLE.json') == original['pilot_bundle_sha256'], f'{cfg}: different protocol or model')
    old_oos = EXP/'transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5'
    digests = {n: read(old_oos/n/'evaluations/fresh_1000/COMPLETE.json')['scenario_digest'] for n in names(cfg)}
    raw = csv_rows(group/'PER_RUN.csv')
    require(len(raw) == 6 and {(r['instance'], int(r['seed'])) for r in raw} ==
            {(n,s) for n in names(cfg) for s in SEEDS}, f'{cfg}: missing or duplicate instance/seed')
    checked = []
    for r in raw:
        n, s = r['instance'], int(r['seed'])
        run = Path(read(group/f'{n}_{s}.json')['folder']).resolve()
        seal = read(run/'PILOT.json')
        recfile, frontfile = run/'RUN_COMPLETE.json', run/'final_feasible_nondominated.json'
        rec = read(recfile)
        require(group in run.parents and (seal['name'], seal['seed']) == (n,s)
                and seal['model_sha256'] == original['pilot_bundle_sha256'] == rec['model_bundle_sha256']
                and sha(recfile) == seal['record_sha256'] and sha(frontfile) == seal['front_sha256'],
                f'{cfg}/{n}/{s}: search provenance differs')
        points = np.load(run/'fresh_1000_P80.npy', allow_pickle=False)
        rule = bounds['Table5/' + n]
        lo, hi = np.array(rule['minimum']), np.array(rule['maximum'])
        require(points.shape == (len(read(frontfile)),3) and np.isfinite(points).all()
                and r['fresh_digest'] == digests[n], f'{cfg}/{n}/{s}: saved P80 or scenario digest differs')
        z = (points-lo) / np.where(hi > lo, hi-lo, 1.)
        hv = float(exact_hv_3d(z.tolist(), rule['reference'])/rule['divisor'])
        ref = standard[cfg,n,s]
        gain = 100*(hv-ref)/ref
        sec = float(rec['optimisation_seconds'])
        count = rec['selection']['M']
        require(rec['completed'] and (rec['configuration'],rec['instance'],int(rec['seed'])) == (cfg,n,s)
                and rec['arm']=='M_LEARN' and rec['enabled_components']==['M']
                and (count['calls'],count['switches']) == (int(r['M_calls']),int(r['M_replacements']))
                and math.isfinite(sec) and sec > 0 and abs(sec-float(r['search_seconds'])) < 1e-9
                and abs(hv-float(r['on_HV'])) < 1e-9 and abs(ref-float(r['standard_HV'])) < 1e-9
                and abs(gain-float(r['on_gain_vs_standard_pct'])) < 1e-8, f'{cfg}/{n}/{s}: paired inputs differ')
        checked.append(dict(configuration=cfg, instance=n, seed=s, on_hv=hv, standard_hv=ref,
                            gain_pct=gain, search_seconds=sec, M_calls=count['calls'], M_replacements=count['switches'],
                            fresh_digest=digests[n], origin='S0_pilot' if cfg=='S0' else 'S1_S8_extension',
                            search_folder=str(run)))
    return sorted(checked, key=lambda r: (r['instance'],r['seed']))

def group_entry(cfg, group):
    # The pilot runs exactly two instances and three seeds per configuration.
    # Its per-attempt worker.log stays outside the engine's empty search directory.
    body = SOURCE.read_text(encoding='utf-8')
    line = 'JOINT = OUT.parent\n'
    require(hashlib.sha256(body.encode()).hexdigest() == SOURCE_SHA and body.count(line) == 1, 'S0 source differs')
    body = body.replace(line, 'JOINT = OUT.parent.parent\n').replace('S0', cfg)
    path = group/'pilot.py'
    if path.exists():
        require(path.read_text(encoding='utf-8') == body, f'Existing code differs: {path}')
    else:
        atomic(path, body)
    return path

def run_group(cfg, group, base):
    group.mkdir(exist_ok=True)
    entry = group_entry(cfg, group)
    if (group/'STATUS.json').exists() and read(group/'STATUS.json')['stage'] == 'complete':
        return
    status('waiting_for_resources', completed=base, configuration=cfg)
    while not capacity():
        time.sleep(30)
    status('search_and_evaluation', completed=base, configuration=cfg)
    with subprocess.Popen([sys.executable,'-B','-u',str(entry)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', pass_fds=(9,)) as child:
        for line in child.stdout:
            print(line.rstrip(), flush=True)
            if line.startswith('{"stage":'):
                sub = json.loads(line)
                if sub.get('stage') == 'search_and_evaluation':
                    status('search_and_evaluation', completed=base+int(sub['completed']), configuration=cfg,
                           instance=sub['instance'], seed=sub['seed'])
        code = child.wait()
    require(code == 0, f'{cfg}: child exited {code}; see driver.log and {group}/STATUS.json')

def table8(new_rows, standard, hvfile):
    from reevaluate import bootstrap, canonical, equal_mean
    groups = {k: [] for k in METHODS}
    groups['M_LEARN'] = new_rows
    for r in csv_rows(hvfile):
        method = r['method']
        if (r['table'],r['scenario_group']) != ('Table5','fresh_1000') or method not in METHODS or method=='M_LEARN':
            continue
        cfg, n, s = r['configuration'], r['instance'], int(r['seed'])
        ref = standard[cfg,n,s]
        groups[method].append(dict(configuration=cfg, instance=n, seed=s, search_seconds=float(r['search_seconds']),
                                   gain_pct=100*(float(r['hv'])-ref)/ref))
    table = []
    for method, rows in groups.items():
        require(len(rows)==54 and {(r['configuration'],r['instance'],r['seed']) for r in rows} == set(standard),
                f'{method}: incomplete or duplicate 54-run panel')
        require(all(math.isfinite(r['gain_pct']) and math.isfinite(r['search_seconds'])
                    and r['search_seconds']>0 for r in rows), f'{method}: invalid performance or time')
        identity = dict(table='Table5', configuration='ALL', network='expanded', method=method,
                        reference_method='NSGA2_STANDARD', reference_network='expanded',
                        evaluation_scenarios=1000, comparison='within_network')
        # Same per-method bootstrap seed convention as the Table 8 reproduction program.
        seed = int(canonical(identity)[:8],16)
        baseline = method=='NSGA2_STANDARD'
        low, high = (None,None) if baseline else bootstrap(np,rows,'gain_pct',seed)
        times = [r['search_seconds'] for r in rows]
        table.append(dict(method_id=method, method=METHODS[method], reference='Standard NSGA-II',
                          realisations=1000, quantile='P80', pairs=len(rows), mean_gain_pct=equal_mean(rows,'gain_pct'),
                          ci95_low_pct=low, ci95_high_pct=high, search_mean_s=mean(times), search_sd_s=stdev(times),
                          source='S0 6 + S1-S8 48, M open 0.02' if method=='M_LEARN' else 'archived',
                          bootstrap_resamples=0 if baseline else 50000, bootstrap_seed=seed))
    return table

def main():
    sys.path.insert(0,str(EXP/'formal_icm_s0_v1/src/support'))
    sys.path.insert(0,str(EXP/'standard_nsga2_alpha08_v1'))
    from reevaluate import bootstrap, canonical, equal_mean
    checking = sys.argv[1] == 'check'
    if checking:
        available = capacity()
        print('资源允许，单 worker 执行。' if available else '资源紧张，后台任务会等待空闲。', flush=True)
    pin, standard, bounds = load_inputs()
    rows = verified_rows('S0', S0, pin, standard, bounds)
    if checking:
        print('S0 6/6 已由保存的 P80 和搜索记录核对，54 个 Standard 对照齐全。', flush=True)
        return
    metadata = dict(pilot=str(S0), pilot_source_sha256=SOURCE_SHA, pilot_per_run_sha256=sha(S0/'PER_RUN.csv'),
                    driver_sha256=sha(Path(__file__)), pilot_protocol=pin, new_configurations=CONFIGS[1:],
                    workers=1, reference='NSGA2_STANDARD', runtime='optimisation_seconds', runtime_sd_ddof=1,
                    hierarchical_bootstrap='50000; fixed configurations, resampled instances and paired seeds')
    atomic(OUT/'PROTOCOL.json', json.dumps(metadata, indent=2, ensure_ascii=False)+'\n')
    status('S0_verified', completed=6)
    journal('复用 S0 的 6 对，开始 S1–S8 的 48 对')
    for cfg in CONFIGS[1:]:
        group = OUT/cfg
        run_group(cfg, group, len(rows))
        rows.extend(verified_rows(cfg, group, pin, standard, bounds))
        status('configuration_verified', completed=len(rows), configuration=cfg)
    swaps = sum(r['M_replacements'] for r in rows)
    require(swaps>0, 'No learned M replacements in all 54 searches')
    table = table8(rows, standard, Path(pin['archived_hv']))
    result = next(r for r in table if r['method_id']=='M_LEARN')
    csv_save(OUT/'PER_RUN.csv', rows)
    csv_save(OUT/'TABLE8_1000.csv', table)
    msg = ('Transformer (M), threshold 0.02 | S0–S8 | 54 pairs (6 reused + 48) | 1,000 realisations, P80\n'
           'Gain vs Standard NSGA-II: {mean_gain_pct:+.2f}% [95% CI {ci95_low_pct:+.2f}%, {ci95_high_pct:+.2f}%]\n'
           'Search time: {search_mean_s:.2f} ± {search_sd_s:.2f} s (mean ± sample SD)\n'
           'M calls: {calls}; replacements: {swaps}\n').format(**result, calls=sum(r['M_calls'] for r in rows), swaps=swaps)
    journal(msg.splitlines()[1]+' | '+msg.splitlines()[2])
    status('complete', completed=54, result_file=str(OUT/'TABLE8_1000.csv'))
    atomic(OUT/'SUMMARY.txt', msg)
    print(msg, flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', error=str(exc))
        if sys.argv[1] != 'check':
            journal(f'停止，原因 {exc}')
        raise
