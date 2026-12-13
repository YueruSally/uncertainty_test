import os, sys, time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

EXP, OUT = map(Path, sys.argv[1:])
SRC = EXP / 'transformer_ppo_runs/diagnostics/ccp_cv_s0_p80_stage2_v1'
sys.path[:0] = [str(EXP/'sensitivity_phase2_v1'), str(EXP)]
from phase2_common import CV_SETTINGS, SEEDS, SL, canonical, csv_write, digest, read, require, stamp, write
from evaluation import quantiles, runtime, sample_values
from reporting import bootstrap

N = 1000
NAMES = ('joint-confirm-S0-001', 'joint-confirm-S0-002')
METHODS = ('BASE', SL)
KEYS = ('P80_cost', 'P80_emission', 'P80_makespan')
START = time.monotonic()
state = dict(plans_done=0, plans_total=7440, panels_done=0, panels_total=18)

def status(stage, **extra):
    elapsed = time.monotonic()-START
    write(OUT/'STATUS.json', dict(state, stage=stage, pid=os.getpid(), updated_utc=stamp(),
                                 elapsed_seconds=round(elapsed,1), **extra))

def subset(sc):
    return replace(sc, size=N, travel_multiplier={k:a[:N] for k,a in sc.travel_multiplier.items()},
                   border_delay_h={k:a[:N] for k,a in sc.border_delay_h.items()})

def run_hv(np, hv, values, groups, tag, name):
    all_points = np.array(list(values.values()))
    lo, hi = all_points.min(0), all_points.max(0)
    span = np.where(hi > lo, hi-lo, 1.)
    rows = []
    for (method,seed), ids in sorted(groups.items()):
        points = np.array([values[k] for k in ids])
        h = float(hv(((points-lo)/span).tolist(), (1.1,)*3))/1.331
        rows.append(dict(setting=tag, instance=name, method=method, seed=seed, plans=len(ids),
                         hv=h, **dict(zip(KEYS, points.mean(0)))))
    return rows, dict(setting=tag, instance=name, minimum=lo.tolist(), maximum=hi.tolist())

def table_row(np, rows, tag, index):
    hv = {(r['instance'],r['seed'],r['method']):r['hv'] for r in rows}
    require(len(rows)==len(hv)==12 and all(hv[n,s,'BASE']>0 for n in NAMES for s in SEEDS), tag)
    paired = [[100*(hv[n,s,SL]-hv[n,s,'BASE'])/hv[n,s,'BASE'] for s in SEEDS] for n in NAMES]
    gain, low, high = bootstrap(np, paired, 389600000+index)
    means = [mean(r[k] for r in rows if r['method']==SL) for k in KEYS]
    return dict(setting=tag, realisations=N, pairs=6, gain_pct=gain, ci95_low=low, ci95_high=high,
                cost_thousand_USD=means[0]/1000, emissions_tCO2=means[1]/1e6, makespan_h=means[2])

def main():
    status('checking_inputs')
    np, ev, hv, full, inv, io = runtime()
    plan = read(SRC/'PLAN.json')
    tags = [r[0] for r in CV_SETTINGS]
    require(plan['study']=='cv' and plan['evaluation_scenarios']==5000 and
            [v['tag'] for v in plan['variants']]==tags, 'CV plan differs')
    require(canonical({k:v for k,v in plan.items() if k!='sha256'})==plan['sha256'], 'CV plan digest differs')
    result, runs, bounds, manifest, normals = [], [], [], [], {}
    for index, tag in enumerate(tags):
        tasks = read(SRC/'variants'/tag/'EVALUATION_TASKS.json')['tasks']
        require(sorted(t['instance'] for t in tasks)==list(NAMES), 'Incomplete S0 panel: '+tag)
        panel = []
        for t in tasks:
            name = t['instance']
            state.update(setting=tag, instance=name)
            status('evaluating')
            hist_path = Path(t['folder'])/'EVALUATION.json'
            hist = read(hist_path)
            stem = Path(t['scenario_stem'])
            require(hist['completed'] and hist['instance']==name and hist['scenario_count']==5000 and
                    list(t['confidence_vector'])==[.8]*3 and str(stem)==plan['scenario_sources'][name][tag],
                    'Wrong archived evaluation: '+str(hist_path))
            normal = read(stem.with_name(tag+'_CRN.json'))['standard_normal_sha256']
            require(normals.setdefault(name,normal)==normal, 'CV common random draws differ: '+name)
            sc = io.load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'))
            require(sc.size==5000 and sc.stochastic and sc.seed!=t['entry']['ccp100_seed'] and
                    ev.scenario_digest(sc)==hist['scenario_digest'], 'Wrong scenario pack: '+str(stem))
            small = subset(sc)
            config = read(t['sources'][0]['config_path'])
            er = io.evaluator(ev,Path(t['root'])/'instances'/(name+'.json'),config,Path(t['workbook']),.8)
            full.activate(ev,small)
            groups, decisions, source_hashes = {}, {}, {}
            for s in t['sources']:
                key = (s['method'],int(s['seed']))
                require(key not in groups and read(s['config_path'])['uncertainty']==config['uncertainty'], str(key))
                front = {inv.exact_id(r):r for r in read(s['front_path'])}
                require(bool(front), 'Empty front: '+s['front_path'])
                groups[key] = list(front)
                decisions.update(front)
                source_hashes[s['front_path']] = digest(s['front_path'])
            require(set(groups)=={(m,s) for m in METHODS for s in SEEDS}, 'Method/seed panel differs')
            saved = Counter((m['method'],int(m['seed']),m['decision']) for m in hist['memberships'])
            require(saved==Counter((m,s,k) for (m,s),ids in groups.items() for k in ids), 'Frozen front membership differs')
            values = {}
            for key,row in decisions.items():
                x,_,_ = sample_values(np,ev,er,row,False)
                require(x.shape==(3,N), 'Expected 3 x 1000 objective values')
                values[key] = quantiles(np,x,[.8]*3)
                state['plans_done'] += 1
                if state['plans_done'] % 100 == 0: status('evaluating')
            csv_write(OUT/(tag+'_'+name+'.csv'),
                      (dict(method=m,seed=s,decision=k,**dict(zip(KEYS,values[k])))
                       for (m,s),ids in groups.items() for k in ids))
            rr, bound = run_hv(np,hv,values,groups,tag,name)
            panel.extend(rr)
            bounds.append(bound)
            manifest.append(dict(setting=tag,instance=name,source=str(stem),source_digest=hist['scenario_digest'],
                                 subset_digest=ev.scenario_digest(small),common_normals_sha256=normal,
                                 first_index=0,stop_exclusive=N,fronts_sha256=source_hashes))
            state['panels_done'] += 1
            status('evaluating')
            print(f"{tag} {name}: {state['plans_done']}/7440 plans", flush=True)
        runs.extend(panel)
        result.append(table_row(np,panel,tag,index))
    require(len(runs)==108 and len(result)==9 and state['plans_done']==7440, 'Incomplete CV results')
    csv_write(OUT/'TABLE_CV_1000.csv',result)
    csv_write(OUT/'PER_RUN.csv',runs)
    write(OUT/'HV_BOUNDS.json',bounds)
    write(OUT/'PROVENANCE.json',dict(source_plan_sha256=plan['sha256'],program_sha256=digest(__file__),
                                    realisations=N, search_seeds=SEEDS, bootstrap_draws=50000,
                                    bootstrap_seed_by_setting={t:389600000+i for i,t in enumerate(tags)},
                                    panels=manifest))
    cols = ('cost_thousand_USD','emissions_tCO2','makespan_h')
    by_tag = {r['setting']:r for r in result}
    water = [100*(by_tag['water_high'][k]/by_tag['water_low'][k]-1) for k in cols]
    alt = [r['gain_pct'] for r in result if r['setting']!='baseline']
    lines = ['S0 | 1,000 realisations | P80 | 108 runs | 54 method pairs',
             'Setting       Gain (%) [95% CI]           Cost (kUSD)   Emissions (tCO2)   Makespan (h)']
    for r in result:
        lines.append(f"{r['setting']:12s} {r['gain_pct']:+7.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]"
                     f"  {r[cols[0]]:12,.0f} {r[cols[1]]:17,.1f} {r[cols[2]]:14.1f}")
    lines += [f'Positive alternative settings: {sum(x>0 for x in alt)}/8; gain range: {min(alt):+.2f}% to {max(alt):+.2f}%',
              'Water CV 0.10 to 0.30 (cost, emissions, makespan): '+', '.join(f'{v:+.2f}%' for v in water)]
    temp = OUT/'SUMMARY.tmp'
    temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    temp.replace(OUT/'SUMMARY.txt')
    status('complete', completed=True)
    print('\n'.join(lines),flush=True)

try:
    main()
except Exception as exc:
    status('failed', error=f'{type(exc).__name__}: {exc}')
    raise
