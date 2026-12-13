"""S0 pilot. The intervention enables only the frozen M selector, at 0.02."""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

OUT = Path(__file__).resolve().parent
JOINT = OUT.parent
EXP = JOINT.parent
DIAG = EXP / 'transformer_ppo_runs/diagnostics'
OLD = DIAG / 'ccp_alpha08_single_full_v1'
ARCHIVE = DIAG / 'ccp_standard_nsga2_alpha08_v1/results_20261128T112622961404Z'
BOUNDS = ARCHIVE / 'INSTANCE_BOUNDS.json'
HVS = ARCHIVE / 'PER_RUN_HV.csv'
MODEL = OLD / 'independent_model'
WORKER = EXP / 'alpha08_main_v1/worker08.py'
INSTANCES = ('joint-confirm-S0-001', 'joint-confirm-S0-002')
SEEDS = (993001, 993002, 993003)
TAG = 'fresh_1000'
TOL = 1e-12 / 1.331

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(value, message):
    if not value:
        raise ValueError(message)

def write(path, value):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def progress(stage, **details):
    msg = dict(stage=stage, time_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), **details)
    write(OUT/'STATUS.json', msg)
    print(json.dumps(msg, ensure_ascii=False), flush=True)

def journal(message):
    with (JOINT/'progress.md').open('a', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(f"\n- {datetime.now(timezone.utc).isoformat()} | M-only S0, gate 0.02 | {message} | {OUT.name}", file=f)

def original_tasks():
    rows = read(OLD/'EVALUATION_TASKS.json')['tasks']
    selected = [t for t in rows if t.get('table')=='Table5' and t['instance'] in INSTANCES and t['arm']=='M_LEARN']
    tasks = {(t['instance'],t['seed']): t for t in selected}
    require(len(selected)==len(tasks)==6 and set(tasks)=={(n,s) for n in INSTANCES for s in SEEDS},
            'Historical panel does not contain the six distinct M_LEARN runs')
    return tasks

def prepare(tasks):
    expected = {WORKER:'4ffed4cbf3ddfdf9b1f89f8e9799c67105e74567695acdf25ef7bd3a09fff1d7',
                MODEL/'BUNDLE.json':'e48b6f072ad516352706f448e0a8bde937cfc81c5e317bce1f0a6273b92122d1',
                BOUNDS:'579a9f5dfeeb64f062f85e87633c6035d86ef21823dfa5b7baf653dc33814778',
                HVS:'5ea41c7444f2b40c5318d145d7e3fea926c87c78798dfca58ac948632bdbb89b'}
    for path, expected_sha in expected.items():
        require(sha(path)==expected_sha, f'Historical source differs: {path}')
    plan = read(OLD/'PLAN.json')
    require(plan['settings']['m_start_generation']==10 and plan['settings']['budget']==5000
            and plan['settings']['population']==250 and plan['alpha']==.8, 'Search settings differ')
    bundle = read(MODEL/'BUNDLE.json')
    original_sha = expected[MODEL/'BUNDLE.json']
    require(all(t['bundle_sha256']==original_sha for t in tasks.values()), 'Panel model differs')
    gate = bundle['selected']['gates']['M']
    require(bundle['selected']['epoch']==30 and bundle['settings']['architecture']=='independent'
            and gate['disabled'] is True and gate['lambda']==0, 'Unexpected deployed model')
    model = OUT/'model'
    model.mkdir(exist_ok=True)
    for name in bundle['checkpoints']:
        digest = bundle['checkpoint_sha256'][name]
        require(sha(MODEL/name)==digest, 'Original checkpoint differs')
        if not (model/name).exists():
            tmp = model/(name+'.tmp')
            shutil.copyfile(MODEL/name,tmp)
            tmp.replace(model/name)
        require(sha(model/name)==digest, 'Pilot checkpoint differs')
    gate.update(disabled=False, threshold_scaled=.02)
    write(model/'BUNDLE.json',bundle)
    (OUT/'instances').mkdir(exist_ok=True)
    for n in INSTANCES:
        entry = read(OLD/'instances'/(n+'.json'))
        require(all(tasks[n,s]['entry']==entry for s in SEEDS), 'Historical instance differs')
        write(OUT/'instances'/(n+'.json'),entry)
    write(OUT/'PROTOCOL.json',dict(panel=INSTANCES, seeds=SEEDS, method='M_LEARN', baseline='archived M_LEARN (disabled)',
          weight_sha256=bundle['checkpoint_sha256'], original_bundle_sha256=original_sha,
          pilot_bundle_sha256=sha(model/'BUNDLE.json'), override={'M.disabled':False,'M.threshold_scaled':.02},
          bounds=str(BOUNDS), bounds_sha256=sha(BOUNDS), archived_hv=str(HVS),
          archived_hv_sha256=sha(HVS), rule={'P80_order_statistic':800,'realisations':1000},
          search_budget=5000, m_start_generation=10, training_updates=0))

def search(name,seed,folder):
    sys.path.insert(0,str(WORKER.parent))
    import worker08
    task = original_tasks()[name,seed]
    model = OUT/'model'
    first = []
    class Observed(worker08.TrackedPolicy):
        def select(self,row):
            require(row['component']=='M' and row['generation']>=10, 'Unexpected learned decision')
            if not first:
                first.append(row['generation'])
            return super().select(row)
    worker08.TrackedPolicy = Observed
    job = dict(task, folder=str(folder), model=str(model), bundle_sha256=sha(model/'BUNDLE.json'))
    worker08.search(OUT,read(OLD/'PLAN.json'),job)
    record = read(folder/'RUN_COMPLETE.json')
    state = record['selection']
    require(record['completed'] and record['enabled_components']==['M'] and state['I']['calls']==state['C']['calls']==0
            and record['model_bundle_sha256']==job['bundle_sha256'] and record['arm']=='M_LEARN'
            and (state['M']['calls'],state['M']['switches']) ==
                (record['eligibility']['M']['calls'],record['eligibility']['M']['switches']),
            'Effective component policy or counts differ')
    write(folder/'PILOT.json',dict(first_M_generation=first[0] if first else None, name=name, seed=seed,
          record_sha256=sha(folder/'RUN_COMPLETE.json'), front_sha256=sha(folder/'final_feasible_nondominated.json'),
          model_sha256=job['bundle_sha256']))

def search_folder(name,seed):
    marker = OUT/f'{name}_{seed}.json'
    if marker.exists():
        folder = Path(read(marker)['folder'])
    else:
        folder = Path(mkdtemp(prefix=f'{name}_{seed}_',dir=OUT))
        with (folder/'worker.log').open('x') as log:
            subprocess.run([sys.executable,'-B','-u',__file__,name,str(seed),str(folder)],
                           stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(9,))
        write(marker,dict(folder=str(folder)))
    seal = read(folder/'PILOT.json')
    require((seal['name'],seal['seed'],seal['model_sha256'])==(name,seed,sha(OUT/'model/BUNDLE.json'))
            and seal['record_sha256']==sha(folder/'RUN_COMPLETE.json')
            and seal['front_sha256']==sha(folder/'final_feasible_nondominated.json'), 'Completed pilot search differs')
    return folder

def run():
    tasks = original_tasks()
    prepare(tasks)
    sys.path.insert(0,str(EXP/'final_front_oos_hv_v1'))
    import full
    from run import order_quantiles
    from full_io import load_scenarios, evaluator
    _, ev, volume = full.load_runtime()
    with HVS.open(encoding='utf-8-sig',newline='') as f:
        archived = {(r['instance'],int(r['seed']),r['method']):float(r['hv']) for r in csv.DictReader(f)
                    if r['table']=='Table5' and r['instance'] in INSTANCES and r['scenario_group']==TAG}
    bounds = read(BOUNDS)
    rows = []
    for name in INSTANCES:
        unit = 'Table5/'+name
        folder = OLD/'oos/instances'/unit
        packet = read(folder/'INPUTS.json')
        saved = full.load_pack(folder,packet,TAG)
        cache = dict(zip(saved['decision_ids'].tolist(),saved['quantiles']))
        rule = bounds[unit]
        lo, hi = np.array(rule['minimum']), np.array(rule['maximum'])
        span = np.where(hi>lo, hi-lo, 1.)
        require(rule['reference']==[1.1]*3 and rule['divisor']==1.331, 'Historical HV reference differs')
        def hv(q):
            if not len(q):
                return 0.
            return float(volume(((np.asarray(q)-lo)/span).tolist(),rule['reference'])/rule['divisor'])
        er = evaluator(ev,folder/'instance.json',packet['source_config'],packet['workbook'],.8)
        stem = folder/'scenarios'/TAG
        sc = load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'))
        require(sc.size==1000 and sc.seed==packet['seeds']['1000'] and
                ev.scenario_digest(sc)==read(folder/'evaluations'/TAG/'COMPLETE.json')['scenario_digest'],
                'Different evaluation realisations')
        full.activate(ev,sc)
        def p80(decision):
            samples = er.evaluate(decision)[0]
            require(samples.shape==(3,1000), 'Wrong outcome dimensions')
            return order_quantiles(np,samples,.8)
        probe = packet['decisions'][0]
        require(np.allclose(p80(probe),cache[probe['exact_decision_id']],rtol=1e-10,atol=1e-8),
                'Evaluator calibration differs from the archived P80')
        off_by_seed = {}
        for s in SEEDS:
            off = archived[name,s,'M_LEARN']
            for arm in ('M_RULE','M_LEARN'):
                pts = [cache[r['exact_decision_id']] for r in packet['memberships']
                       if r['seed']==s and r['method']==arm]
                require(abs(hv(pts)-archived[name,s,arm])<1e-9 and abs(archived[name,s,arm]-off)<1e-9,
                        'Historical single-M control HV differs on the fixed bounds')
            orig = read(Path(tasks[name,s]['folder'])/'RUN_COMPLETE.json')
            require(orig['selection']['M']['switches']==0 and orig['model_bundle_sha256']==tasks[name,s]['bundle_sha256'],
                    'Historical control was not the closed-gate model')
            off_by_seed[s] = off
        for s in SEEDS:
            progress('search_and_evaluation', completed=len(rows), total=6, instance=name, seed=s)
            result = search_folder(name,s)
            record = read(result/'RUN_COMPLETE.json')
            require(record['scenario_digest']==packet['source_config']['scenario_digest'], 'Unpaired search scenarios')
            front = read(result/'final_feasible_nondominated.json')
            points = np.array([p80(d) for d in front]).reshape(-1,3)
            np.save(result/'fresh_1000_P80.npy',points,allow_pickle=False)
            opened, closed = hv(points), off_by_seed[s]
            standard = archived[name,s,'NSGA2_STANDARD']
            require(min(closed,standard)>0 and np.isfinite(opened), 'Invalid paired denominator or HV')
            row = dict(instance=name,seed=s,off_HV=closed,on_HV=opened,difference=opened-closed,
                       relative_change_pct=100*(opened-closed)/closed,standard_HV=standard,
                       off_gain_vs_standard_pct=100*(closed-standard)/standard,
                       on_gain_vs_standard_pct=100*(opened-standard)/standard,
                       M_calls=record['selection']['M']['calls'],M_eligible=record['eligibility']['M']['eligible'],
                       M_replacements=record['selection']['M']['switches'],
                       first_M_generation=read(result/'PILOT.json')['first_M_generation'],
                       search_seconds=record['optimisation_seconds'],fresh_digest=ev.scenario_digest(sc),
                       plans_outside_fixed_bounds=int(np.any(((points-lo)/span < -1e-10) |
                                                             ((points-lo)/span > 1+1e-10),axis=1).sum()))
            rows.append(row)
            tmp = OUT/'PER_RUN.csv.tmp'
            with tmp.open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(OUT/'PER_RUN.csv')
            print(f"  {name} {s} | {row['relative_change_pct']:+.3f}% | M {row['M_replacements']}/{row['M_calls']}",flush=True)
    diffs = np.array([r['difference'] for r in rows])
    pct = np.array([r['relative_change_pct'] for r in rows]).reshape(2,3)
    rng = np.random.default_rng(20261209)
    ii = rng.integers(2,size=(50_000,2))
    ss = rng.integers(3,size=(50_000,2,3))
    ci = np.quantile(pct[ii[:,:,None],ss].mean((1,2)),[.025,.975])
    calls = sum(r['M_calls'] for r in rows)
    swaps = sum(r['M_replacements'] for r in rows)
    rate = f'{100*swaps/calls:.2f}%' if calls else 'N/A'
    summary = [
        'S0 单组件 Transformer (M)，epoch 30，M 打开、阈值 0.02 对原 M 关闭，6/6 对。',
        '每对均使用原独立的 1,000 realisations，取 P80，并沿用原报告的固定归一化边界。',
        f"平均 HV：关闭 {np.mean([r['off_HV'] for r in rows]):.6f}，打开 {np.mean([r['on_HV'] for r in rows]):.6f}。",
        f'平均配对 HV 差 {diffs.mean():+.6f}；平均配对相对变化 {pct.mean():+.3f}%（探索性层次 bootstrap 95% CI {ci[0]:+.3f}% 至 {ci[1]:+.3f}%）。',
        f'胜/平/负 {sum(diffs>TOL)}/{sum(abs(diffs)<=TOL)}/{sum(diffs<-TOL)}。M 共调用 {calls} 次，学习替换 {swaps} 次，替换率 {rate}。',
        f"相对 Standard NSGA-II 的平均配对增益：关闭 {np.mean([r['off_gain_vs_standard_pct'] for r in rows]):+.3f}%，打开 {np.mean([r['on_gain_vs_standard_pct'] for r in rows]):+.3f}%。",
        '该结果覆盖 S0 的两个实例和三个种子。逐对明细见 PER_RUN.csv。']
    text = '\n'.join(summary)+'\n'
    tmp = OUT/'SUMMARY.tmp'
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(OUT/'SUMMARY.txt')
    progress('complete',completed=6,total=6,M_calls=calls,M_replacements=swaps)
    journal(f'6/6，平均配对相对变化 {pct.mean():+.3f}%，M 替换 {swaps}/{calls}')
    print(text,flush=True)

if __name__=='__main__':
    if len(sys.argv)==4:
        search(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
    else:
        try:
            journal('启动或继续，1 个 CPU worker')
            progress('checking_inputs',completed=0,total=6)
            run()
        except Exception as exc:
            progress('failed',error=str(exc))
            journal(f'停止，原因 {exc}')
            raise
