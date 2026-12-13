from pathlib import Path
from statistics import mean
import csv,json,sys,math
from collections import defaultdict
import numpy as np
from hypervolume import exact_hv_3d
N=1000
SEEDS=(993001,993002,993003)
NAMES=('joint-confirm-S0-001','joint-confirm-S0-002')
SL='ICM_SHARED_SUPERVISED'
KEYS=('P80_cost','P80_emission','P80_makespan')
TAGS=('baseline','road_low','road_high','rail_low','rail_high','water_low','water_high','border_low','border_high')
def require(v,msg):
    if not v: raise ValueError(msg)
def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def dump(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def bootstrap(np,a,seed):
    a=np.asarray(a);require(a.shape==(2,3),'Expected 2 instances x 3 paired seeds')
    rng=np.random.default_rng(seed);ii=rng.integers(2,size=(50000,2));ss=rng.integers(3,size=(50000,2,3))
    draws=a[ii[:,:,None],ss].mean((1,2));return float(a.mean()),*map(float,np.quantile(draws,[.025,.975]))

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

def recover(d):
    meta=json.loads((d/'PROVENANCE.json').read_text()); require(meta['realisations']==N and len(meta['panels'])==18 and all(p['first_index']==0 and p['stop_exclusive']==N for p in meta['panels']),'scenario subset')
    b={(x['setting'],x['instance']):x for x in json.loads((d/'HV_BOUNDS.json').read_text())}
    archived=csvrows(d/'PER_RUN.csv'); ref={(r['setting'],r['instance'],r['method'],int(r['seed'])):r for r in archived}; require(len(ref)==len(archived)==108,'run count')
    rows=[]; count=0
    for tag in TAGS:
        for name in NAMES:
            entries=csvrows(d/(tag+'_'+name+'.csv')); vals={}; groups=defaultdict(list)
            for p in entries:
                key=p['decision']; triple=tuple(float(p[k]) for k in KEYS); require(np.isfinite(triple).all(),'non-finite P80'); require(key not in vals or vals[key]==triple,'decision mismatch'); vals[key]=triple; groups[p['method'],int(p['seed'])].append(key)
            require(set(groups)=={(s,i) for s in ('BASE',SL) for i in SEEDS} and all(len(x)==len(set(x)) for x in groups.values()),'run membership'); count+=len(entries)
            rr,bb=run_hv(np,exact_hv_3d,vals,groups,tag,name)
            for k in ('minimum','maximum'): require(np.array_equal(bb[k],b[tag,name][k]),'normalisation bounds')
            for r in rr:
                old=ref[tag,name,r['method'],r['seed']]; require(r['plans']==int(old['plans']),'plan count')
                for k in ('hv',)+KEYS: require(math.isclose(r[k],float(old[k]),rel_tol=2e-13,abs_tol=1e-10),'run '+str((tag,name,k)))
            rows.extend(rr)
    require(count==7440 and len(rows)==108,'coverage'); return rows

def summary(rows):
    out=[]
    for i,t in enumerate(TAGS):
        r=table_row(np,[x for x in rows if x['setting']==t],t,i)
        out.append(dict(setting=t,realisations=r['realisations'],runs=r['pairs'],gain_over_Enhanced_percent=r['gain_pct'],ci95_low=r['ci95_low'],ci95_high=r['ci95_high'],P80_cost_thousand_USD=r['cost_thousand_USD'],P80_emission_tCO2=r['emissions_tCO2'],P80_makespan_h=r['makespan_h']))
    return out

def water(rows):
    by={r['setting']:r for r in rows}; out=[]
    for metric in ('P80_cost_thousand_USD','P80_emission_tCO2','P80_makespan_h'):
        lo=by['water_low'][metric]; hi=by['water_high'][metric]; out.append(dict(metric=metric,water_CV_010=lo,water_CV_030=hi,change_percent=100*(hi/lo-1)))
    return out

def check(rows,d):
    src=csvrows(d/'TABLE_CV_1000.csv'); keyed={r['setting']:r for r in src}; require(len(keyed)==len(src)==9,'reference rows')
    for r in rows:
        old=keyed[r['setting']]; require(int(old['realisations'])==r['realisations']==1000 and int(old['pairs'])==r['runs']==6,'size and pairing')
        for a,b in [('gain_over_Enhanced_percent','gain_pct'),('ci95_low','ci95_low'),('ci95_high','ci95_high'),('P80_cost_thousand_USD','cost_thousand_USD'),('P80_emission_tCO2','emissions_tCO2'),('P80_makespan_h','makespan_h')]: require(math.isclose(r[a],float(old[b]),rel_tol=2e-13,abs_tol=1e-10),r['setting']+' '+a)

if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]/'data/cv_1000'; out=Path(sys.argv[1]); rows=summary(recover(d)); check(rows,d); out.mkdir(parents=True,exist_ok=False); dump(out/'cv_sensitivity.csv',rows); dump(out/'cv_water_change.csv',water(rows)); print('PASS: 7440 plan records, 108 run HVs, 18 bounds and all nine rows including both 95% CI endpoints.'); print('Water changes (%):',[round(x['change_percent'],4) for x in water(rows)])
