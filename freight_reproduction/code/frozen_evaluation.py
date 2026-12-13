"""Evaluate archived decisions in their recorded front order on the original scenarios."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT/'engine/code'))
from evaluation_adapter import evaluator
from runtime import evaluator_runtime
from validation_adapter import exact_id

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def save(p,items):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def check(ok,message):
    if not ok:raise ValueError(message)

def scenario(ev,name,n,expected):
    p=DATA/'evaluation/scenarios'/f'{name}_{n}'; m=read(p.with_suffix('.json'))
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as f: travel,border=f['travel'],f['border']
    sc=ev.base.ScenarioSet(size=m['size'],seed=m['seed'],stochastic=m['stochastic'],travel_multiplier={tuple(k):travel[i] for i,k in enumerate(m['travel_keys'])},border_delay_h={tuple(k):border[i] for i,k in enumerate(m['border_keys'])},arc_border_event={tuple(k):tuple(v) for k,v in m['arc_border_event']},border_event_mean_h={tuple(k):v for k,v in m['border_event_mean_h']})
    check(sc.stochastic and sc.size==n and ev.scenario_digest(sc)==expected,f'{name}: fresh_{n} scenario identity');ev.base.ACTIVE_SCENARIO_SET=sc;ev.base._PATH_SCENARIO_CACHE={}

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False); manifest=read(DATA/'evaluation/PANELS.json'); idx=rows(DATA/'frozen_fronts/INDEX.csv'); ev=evaluator_runtime(); symmetric={'a50_50_50','a80_80_80','a100_100_100'}; coverage=[]; total=0; arrays=0
    for name,entry in manifest.items():
        folder=DATA/'evaluation/instances'/name; engine=evaluator(ev,folder/'instance.json',read(folder/'config.json'),ROOT/entry['workbook'],.8)
        for size,digest in entry['panels'].items():
            n=int(size);scenario(ev,name,n,digest);points={};saved=[]
            selected=[r for r in idx if r['instance']==name and ((n==100 and r['study']=='mutation') or (n==1000 and (r['study']=='formulations' or (r['study']=='confidence' and r['setting'] in symmetric))))]
            check(selected,f'{name}/{n}: no front')
            for r in selected:
                source=ROOT/r['front_file'];check(hashlib.sha256(source.read_bytes()).hexdigest()==r['front_sha256'],str(source));front=read(source);vec=[]
                for pos,plan in enumerate(front):
                    key=exact_id(plan)
                    if key not in points:
                        vals=np.asarray(engine.evaluate(plan)[0]);check(vals.shape==(3,n) and np.isfinite(vals).all(),f'{name}/{key}: objective samples');rank=math.ceil(.8*n)-1;p80=np.partition(vals,rank,axis=1)[:,rank];points[key]=(vals,p80);saved.append(dict(instance=name,decision=key,realisations=n,scenario_digest=digest,p80_cost=p80[0],p80_emission=p80[1],p80_makespan=p80[2]))
                    vals,p80=points[key];vec.append(p80)
                    if r['study']=='confidence':
                        bounds=np.array([plan['optimisation_objectives'][k] for k in ('cost','emission','makespan')]);counts=(vals<=bounds[:,None]).sum(axis=1);coverage.append(dict(configuration=r['configuration'],instance=name,seed=r['seed'],combination=r['setting'],front_row=pos,decision=key,realisations=n,scenario_digest=digest,cost_count=int(counts[0]),emission_count=int(counts[1]),makespan_count=int(counts[2])))
                if r['study']=='mutation':
                    dst=out/'mutation'/name/r['seed'];dst.mkdir(parents=True,exist_ok=True);np.save(dst/'100.npy',np.asarray(vec),allow_pickle=False);arrays+=1
            save(out/f'{name}_{n}.csv',saved);total+=len(saved);print(f'EVALUATED {name} fresh_{n} plans={len(saved)}',flush=True)
    check(arrays==54 and len({(r['instance'],r['seed'],r['combination']) for r in coverage})==54,'Incomplete front coverage');save(out/'coverage_counts.csv',coverage);(out/'COMPLETE.json').write_text(json.dumps(dict(panels=sum(len(x['panels']) for x in manifest.values()),unique_plan_panels=total,coverage_memberships=len(coverage),mutation_100_arrays=arrays)));print('EVALUATION_COMPLETE',total,len(coverage),arrays,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path);run(parser.parse_args().out)
