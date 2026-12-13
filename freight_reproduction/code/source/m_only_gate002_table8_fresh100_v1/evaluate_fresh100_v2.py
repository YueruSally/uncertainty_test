"""Complete Table 8 using frozen M-open fronts on the original independent fresh_100."""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / 'm_only_gate002_table8_v1'
sys.path.insert(0, str(PARENT))
import table8 as previous
from table8 import atomic, csv_rows, csv_save, read, require, sha

TAG = 'fresh_100'
STANDARD = 'NSGA2_STANDARD'
METHOD = 'M_LEARN'
DATA = previous.EXP / 'transformer_ppo_runs/diagnostics/ccp_alpha08_single_full_v1/oos/instances/Table5'
sys.path.insert(0, str(previous.EXP / 'formal_icm_s0_v1/src/support'))
sys.path.insert(0, str(previous.EXP / 'final_front_oos_hv_v1'))

def status(stage, done, **fields):
    data = dict(stage=stage, completed=done, total=54, pid=os.getpid(),
                utc=datetime.now(timezone.utc).isoformat(), **fields)
    atomic(OUT/'STATUS.json', json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(data, ensure_ascii=False), flush=True)

def key(row):
    return row['configuration'], row['instance'], int(row['seed'])

def read_archive(protocol, keys):
    records = {method: {} for method in previous.METHODS}
    rows = csv_rows(Path(protocol['archived_hv']))
    require(bool(rows), 'Empty archived HV file')
    required = {'table','scenario_group','configuration','instance','seed','method','evaluation_scenarios','alpha','hv'}
    missing = required.difference(rows[0])
    require(not missing, f'Missing archived HV columns: {sorted(missing)}')
    has_network = 'network' in rows[0]
    if not has_network:
        instances = {name for _, name, _ in keys}
        manifest = read(DATA.parents[1]/'PLAN.json')
        networks = {(g['instance'], g['network']) for g in manifest['groups']
                    if g['table'] == 'Table5' and g['instance'] in instances}
        require(networks == {(name,'expanded') for name in instances}, 'Table5 network manifest differs')
    for row in rows:
        method = row['method']
        if (row['table'],row['scenario_group']) != ('Table5',TAG) or method not in records:
            continue
        if has_network and row['network'] != 'expanded':
            continue
        k, hv = key(row), float(row['hv'])
        require(int(row['evaluation_scenarios']) == 100 and float(row['alpha']) == .8
                and k not in records[method] and math.isfinite(hv), f'Invalid fresh_100 record: {method} {k}')
        records[method][k] = hv
    for method, values in records.items():
        require(set(values) == keys, f'Incomplete fresh_100 panel: {method}')
    require(all(v > 0 for v in records[STANDARD].values()), 'Non-positive Standard HV')
    return records

def evaluate_instance(full, np, ev, volume, name, group, rule, archive, scope):
    from full_io import evaluator, load_scenarios
    from inventory import exact_id
    from run import order_quantiles

    folder = DATA/name
    meta_path = folder/'evaluations'/TAG/'COMPLETE.json'
    identity = dict(scope=scope, fresh100_pack=sha(meta_path), fronts={
        str(r['seed']):read(Path(r['search_folder'])/'PILOT.json')['front_sha256'] for r in group})
    saved = OUT/(name+'.json')
    if saved.exists():
        data = read(saved)
        require(data['identity'] == identity and {key(r) for r in data['rows']} == {key(r) for r in group}
                and len(data['rows']) == 3, f'Partial result differs: {name}')
        return data['rows']

    packet, meta = read(folder/'INPUTS.json'), read(meta_path)
    pack = full.load_pack(folder, packet, TAG)
    cache = dict(zip(pack['decision_ids'].tolist(), pack['quantiles']))
    stem = folder/'scenarios'/TAG
    scenario = load_scenarios(np, ev, stem.with_suffix('.json'), stem.with_suffix('.npz'))
    digest = ev.scenario_digest(scenario)
    require(scenario.stochastic and scenario.size == meta['size'] == 100 and float(meta['alpha']) == .8
            and int(scenario.seed) == int(packet['seeds']['100']) and digest == meta['scenario_digest'],
            f'Independent fresh_100 scenario set differs: {name}')
    lo, hi = np.asarray(rule['minimum']), np.asarray(rule['maximum'])
    span = np.where(hi > lo, hi-lo, 1.)

    def hv(ids):
        require(bool(ids), f'Empty final front: {name}')
        points = np.asarray([cache[d] for d in ids])
        require(points.shape == (len(ids),3) and np.isfinite(points).all(), f'Invalid P80 points: {name}')
        return float(volume(((points-lo)/span).tolist(), rule['reference']) / rule['divisor'])

    by_seed, missing = {}, {}
    for row in group:
        k, seed = key(row), int(row['seed'])
        old_ids = [m['exact_decision_id'] for m in packet['memberships']
                   if m['method'] == METHOD and int(m['seed']) == seed]
        require(abs(hv(old_ids) - archive[METHOD][k]) <= 1e-9, f'Archived closed-M 100-HV mismatch: {k}')
        by_seed[seed] = []
        for decision in read(Path(row['search_folder'])/'final_feasible_nondominated.json'):
            d = exact_id(decision)
            by_seed[seed].append(d)
            if d not in cache:
                missing.setdefault(d, decision)

    if missing:
        engine = evaluator(ev, folder/'instance.json', packet['source_config'], packet['workbook'], .8)
        full.activate(ev, scenario)
        def p80(decision):
            samples = engine.evaluate(decision)[0]
            require(samples.shape == (3,100), f'Expected 3 objectives and 100 realisations: {name}')
            return order_quantiles(np, samples, .8)
        probe = packet['decisions'][0]
        require(np.allclose(p80(probe), cache[probe['exact_decision_id']], rtol=1e-10, atol=1e-8),
                f'Historical fresh_100 P80 calibration differs: {name}')
        for d, decision in missing.items():
            cache[d] = p80(decision)
    rows = []
    for row in group:
        k = key(row)
        value, ref = hv(by_seed[k[2]]), archive[STANDARD][k]
        rows.append(dict(configuration=k[0], instance=k[1], seed=k[2], hv_fresh100=value,
                         standard_hv_fresh100=ref, gain_fresh100_pct=100*(value-ref)/ref,
                         scenario_digest=digest, front_sha256=identity['fronts'][str(k[2])]))
    atomic(saved, json.dumps(dict(identity=identity, rows=rows, evaluated_new_plans=len(missing),
                                  calibrations=int(bool(missing))), allow_nan=False)+'\n')
    return rows

def finish(parent_table, archive, verified, fresh):
    keys = {key(r) for r in verified}
    require(len(fresh) == len(keys) == 54 and {key(r) for r in fresh} == keys, 'Incomplete 54-pair result')
    require(len(parent_table) == len(previous.METHODS) and {r['method_id'] for r in parent_table} == set(previous.METHODS),
            'Unexpected fresh_1000 summary')
    fresh_gains = {key(r): r['gain_fresh100_pct'] for r in fresh}
    combined, latex = [], []
    for row in parent_table:
        method = row['method_id']
        require(int(row['pairs']) == 54 and int(row['realisations']) == 1000
                and row['quantile'] == 'P80' and row['reference'] == 'Standard NSGA-II', 'Different 1,000 protocol')
        if method == METHOD:
            gain = mean(fresh_gains.values())
            require(abs(mean(r['gain_pct'] for r in verified) - float(row['mean_gain_pct'])) <= 1e-9,
                    'The two columns do not use the same M-open runs')
        else:
            gain = mean(100*(archive[method][k]-archive[STANDARD][k])/archive[STANDARD][k] for k in sorted(keys))
        combined.append(dict(method=method, gain_100_pct=gain, gain_1000_pct=row['mean_gain_pct'],
                             ci95_low_1000_pct=row['ci95_low_pct'], ci95_high_1000_pct=row['ci95_high_pct'],
                             search_mean_s=row['search_mean_s'], search_sd_s=row['search_sd_s']))
        ci = '--' if method == STANDARD else '[{:.2f}, {:.2f}]'.format(float(row['ci95_low_pct']),float(row['ci95_high_pct']))
        label = 'Transformer (M, threshold 0.02)' if method == METHOD else row['method']
        line = (f"{label} & {gain:.2f} & {float(row['mean_gain_pct']):.2f} & {ci} & "
                f"{float(row['search_mean_s']):.2f} $\\pm$ {float(row['search_sd_s']):.2f}" + r" \\")
        latex.append(line)
        if method == METHOD:
            target = line
    csv_save(OUT/'PER_RUN_100.csv', fresh)
    csv_save(OUT/'TABLE8_100_1000.csv', combined)
    atomic(OUT/'TABLE8_ROWS.tex', '\n'.join(latex)+'\n')
    return target

def main():
    status('checking_resources', 0)
    while not previous.capacity():
        status('waiting_for_resources', 0)
        time.sleep(30)
    require(read(PARENT/'STATUS.json')['stage'] == 'complete' and
            sha(PARENT/'table8.py') == read(PARENT/'PROTOCOL.json')['driver_sha256'], 'Parent run differs')
    previous.journal(f'开始 fresh_100 补评，输出 {OUT.name}')
    pin, standard1000, bounds = previous.load_inputs()
    archive = read_archive(pin, set(standard1000))
    parent_table = csv_rows(PARENT/'TABLE8_1000.csv')
    scope = dict(protocol=sha(PARENT/'PROTOCOL.json'), bounds=pin['bounds_sha256'],
                 controls=pin['archived_hv_sha256'], program=sha(Path(__file__)))
    import full
    np, ev, volume = full.load_runtime()
    fresh, verified = [], []
    for cfg in previous.CONFIGS:
        parent_group = previous.S0 if cfg == 'S0' else PARENT/cfg
        runs = previous.verified_rows(cfg, parent_group, pin, standard1000, bounds)
        verified.extend(runs)
        for name in previous.names(cfg):
            status('fresh_100_evaluation', len(fresh), instance=name)
            group = [r for r in runs if r['instance'] == name]
            fresh.extend(evaluate_instance(full, np, ev, volume, name, group, bounds['Table5/'+name], archive, scope))
    line = finish(parent_table, archive, verified, fresh)
    summary = ('PASS 54/54, independent fresh_100, P80; 54 historical closed-M HV checks. '
               'New searches/training: 0/0.\n'
               'Columns: method | gain 100 (%) | gain 1,000 (%) | 95% CI at 1,000 (%) | search time (s).\n'
               +line+'\n')
    previous.journal(f'完成 fresh_100 补评，54/54。{OUT.name}/TABLE8_ROWS.tex')
    status('complete', 54)
    atomic(OUT/'SUMMARY.txt', summary)
    print(summary, flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        last = read(OUT/'STATUS.json') if (OUT/'STATUS.json').exists() else {}
        status('failed', last.get('completed',0), instance=last.get('instance'), error=str(exc))
        raise
