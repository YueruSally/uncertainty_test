"""Tables from paired per-run records, never from screenshot values.

Only NumPy is needed. Does not load a policy, search, generate scenarios or
evaluate a solution. Output must be a new directory.
"""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, stdev
import argparse, csv, hashlib, json, math
import numpy as np

STANDARD='NSGA2_STANDARD'
SHARED='ICM_SHARED_SUPERVISED'
ORDER=[STANDARD,'BASE','I_RULE','I_LEARN','C_RULE','C_LEARN','M_RULE','M_LEARN',
       'ICM_HEURISTIC','ICM_INDEPENDENT',SHARED,'ICM_TERMINAL_PPO',
       'ICM_RANDOM_RATE_CONTROLLED','ICM_SHARED_ZERO_THRESHOLD']
LABELS=dict(zip(ORDER,['基础 NSGA-II','改进版 NSGA-II','I 启发式','I Transformer',
    'C 启发式','C Transformer','M 启发式','M Transformer','规则 ICM','独立监督 ICM',
    '共享监督 ICM','共享监督 + PPO','随机替换 ICM','全零阈值 ICM']))
ABLATION=['BASE',SHARED,'ICM_RANDOM_RATE_CONTROLLED','ICM_SHARED_ZERO_THRESHOLD']
CV=[('baseline','Baseline (road=0.15; rail=0.10; water=0.20; border=0.50)'),
    ('road_low','Road CV=0.05'),('road_high','Road CV=0.25'),
    ('rail_low','Rail CV=0.05'),('rail_high','Rail CV=0.20'),
    ('water_low','Water CV=0.10'),('water_high','Water CV=0.30'),
    ('border_low','Border CV=0.30'),('border_high','Border CV=0.70')]

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(p,a,fields=None):
    a=list(a); fields=fields or list(a[0])
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(a)
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def avg(a,key):
    g=defaultdict(lambda:defaultdict(list))
    for r in a:g[r['configuration']][r['pair_instance']].append(float(r[key]))
    return mean(mean(mean(v) for v in i.values()) for i in g.values())
def boot(a,key,seed):
    rng=np.random.default_rng(seed);cfgs=sorted({r['configuration'] for r in a});v=np.zeros(50000)
    for c in cfgs:
        part=[r for r in a if r['configuration']==c];names=sorted({r['pair_instance'] for r in part})
        x=np.asarray([[r[key] for r in sorted(part,key=lambda r:r['seed']) if r['pair_instance']==n] for n in names],dtype=float)
        check(x.ndim==2 and x.shape[1]==3,'Bootstrap requires three paired seeds per instance')
        n,k=x.shape;ii=rng.integers(0,n,(50000,n));ss=rng.integers(0,k,(50000,n,k))
        v+=x[ii[:,:,None],ss].mean((1,2))/len(cfgs)
    return np.quantile(v,[.025,.975]).tolist()
def ci_text(lo,hi):return '—' if lo is None else f'[{lo:+.2f}, {hi:+.2f}]'
def fmt(x,n=2):return f'{x:.{n}f}'
def load_hv(path,alpha):
    raw=rows(path);out=[]
    for r in raw:
        if not r['scenario_group'].startswith('fresh_'):continue
        q=dict(r)
        for k in ['seed','evaluation_scenarios','final_solutions','actual_search_evaluations']:q[k]=int(r[k])
        for k in ['hv','search_seconds','alpha']:q[k]=float(r[k])
        check(q['alpha']==alpha and math.isfinite(q['hv']) and 0<=q['hv']<=1+1e-9,'Invalid alpha/HV')
        check(q['actual_search_evaluations'] in (4999,5000),'Unexpected search termination')
        check(q['evaluation_scenarios'] in (100,1000,5000),'Not a fresh evaluation size')
        out.append(q)
    keys=[(r['table'],r['instance'],r['method'],r['seed'],r['evaluation_scenarios']) for r in out]
    check(len(set(keys))==len(keys),'Duplicate per-run identity')
    return out
def identity(table,network,method,ref,n,cfg='ALL',refnet=None,comparison='within_network'):
    return dict(table=table,network=network,method=method,reference_method=ref,
                reference_network=refnet or network,evaluation_scenarios=n,comparison=comparison,configuration=cfg)
def seed_for(meta,key):
    h=canonical(key)
    return int(meta.get('bootstrap_seeds',{}).get(h,int(h[:8],16)))
def summarize(data,meta,table,network,method,reference,n,cfg='ALL',refnet=None):
    refnet=refnet or network
    part=[r for r in data if r['table']==table and r['network']==network and r['method']==method and r['evaluation_scenarios']==n and (cfg=='ALL' or r['configuration']==cfg)]
    check(part,'No rows for '+str((table,network,method,n,cfg)))
    index={(r['pair_instance'],r['seed']):r for r in data if r['table']==table and r['network']==refnet and r['method']==reference and r['evaluation_scenarios']==n}
    paired=[]
    for r in part:
        b=index[r['pair_instance'],r['seed']];check(b['hv']>0,'Zero reference HV: relative change undefined')
        paired.append(dict(r,relative_percent=100*(r['hv']-b['hv'])/b['hv']))
    key=identity(table,network,method,reference,n,cfg,refnet,'within_network' if network==refnet else 'large_vs_small')
    seed=seed_for(meta,key)
    lo,hi=(None,None) if method==reference and network==refnet else boot(paired,'relative_percent',seed)
    tt=[r['search_seconds'] for r in paired]
    return dict(**key,runs=len(part),mean_hv=avg(paired,'hv'),mean_relative_percent=avg(paired,'relative_percent'),
                ci95_low=lo,ci95_high=hi,runtime_mean_s=mean(tt),runtime_sd_s=stdev(tt),bootstrap_seed=seed)
def compact_row(method,a):
    r=a[5000]
    return {'方法':LABELS[method],**{f'{n:,}场景提升(%)':fmt(a[n]['mean_relative_percent']) for n in (100,1000,5000)},
            '5,000场景平均HV':fmt(r['mean_hv'],6),'5,000提升95%区间':ci_text(r['ci95_low'],r['ci95_high']),
            '搜索时间(秒，均值±标准差)':f"{r['runtime_mean_s']:.2f} ± {r['runtime_sd_s']:.2f}"}
def main_tables(exp,out):
    meta=read(exp/'code/protocol.json');alpha=meta['alpha'];data=load_hv(exp/'results/raw/PER_RUN_HV.csv',alpha)
    tables=['Table5','Table6'] if alpha==.8 else ['Table5'];allstats=[]
    for table in tables:
        order=ORDER if table=='Table5' else [STANDARD,'BASE',SHARED,'ICM_TERMINAL_PPO']
        part=[r for r in data if r['table']==table];expected=54 if table=='Table5' else 27
        for m in order:
            for n in (100,1000,5000):
                a=[r for r in part if r['method']==m and r['evaluation_scenarios']==n]
                check(len(a)==expected,f'{table}/{m}/{n}: expected {expected} runs, got {len(a)}')
                expected_seeds={993001,993002,993003} if table=='Table5' else {264000001,264000002,264000003}
                check(set(r['seed'] for r in a)==expected_seeds,'Wrong seed panel for '+table)
        for ref,name in [(STANDARD,'standard'),('BASE','adapted')]:
            display=[]
            for m in order:
                a={n:summarize(part,meta,table,'expanded',m,ref,n) for n in (100,1000,5000)}
                allstats.extend(a.values());display.append(compact_row(m,a))
            write(out/f'{"S0_S8" if table=="Table5" else "S9_S11"}_vs_{name}.csv',display)
    write(out/'NUMERIC_SUMMARY.csv',allstats)
    compare_reference(exp,out,allstats)
    return allstats
def compare_reference(exp,out,new):
    p=exp/'code/reference_summary.json'
    if not p.exists():return
    old=read(p);lookup={canonical({k:r[k] for k in identity('','','','',100)}):r for r in new}
    diff=[];checks=0
    for r in old:
        key={k:r[k] for k in identity('','','','',100)}
        q=lookup.get(canonical(key))
        if q is None:continue
        for k in ['mean_hv','mean_relative_percent','ci95_low','ci95_high','runtime_mean_s','runtime_sd_s']:
            a,b=r.get(k),q.get(k);checks+=1
            if a is None and b is None:continue
            if a is None or b is None or abs(float(a)-float(b))>1e-10:
                diff.append(dict(**key,field=k,source=a,regenerated=b))
    write(out/'SOURCE_SUMMARY_DIFFERENCES.csv',diff,list(identity('','','','',100))+['field','source','regenerated'])
    dump(out/'SOURCE_CHECK.json',dict(compared_values=checks,differences=len(diff)))
    check(not diff,'Regenerated summary differs from authoritative source; see SOURCE_SUMMARY_DIFFERENCES.csv')
def network_tables(exp,out):
    meta=read(exp/'code/protocol.json');data=load_hv(exp/'results/raw/PER_RUN_HV.csv',.8)
    check(len(data)==324,'Expected 108 searches x 3 fresh groups')
    bounds=read(exp/'results/raw/BOUNDS.json')
    check(set(bounds)=={'S0','S7','S10'},'Network bounds must be shared by configuration')
    for r in data:check(r['bounds_unit']==r['configuration'],'Network-specific rather than common bounds')
    arcs=rows(exp/'results/raw/COMPROMISE_ADDED_ARCS.csv');summary=[];times=[];stats=[]
    for cfg,batches in [('S0',20),('S7',30),('S10',50)]:
        for net in ['small','large']:
            for m in [STANDARD,'BASE',SHARED]:
                rr=[r for r in data if r['configuration']==cfg and r['network']==net and r['method']==m and r['evaluation_scenarios']==5000]
                check(len(rr)==6,'Missing network runs');tt=[r['search_seconds'] for r in rr]
                times.append(dict(Configuration=cfg,Batches=batches,Network=net,Method=LABELS[m],Runs=6,
                    Mean_seconds=mean(tt),SD_seconds=stdev(tt),**{'Search time (s)':f'{mean(tt):.2f} ± {stdev(tt):.2f}'}))
                for ref in [STANDARD,'BASE']:
                    for n in (100,1000,5000):stats.append(summarize(data,meta,'Table7',net,m,ref,n,cfg))
        transfer=summarize(data,meta,'Table7','small',SHARED,'BASE',5000,cfg)
        expansion=summarize(data,meta,'Table7','large',SHARED,SHARED,5000,cfg,'small')
        for n in (100,1000,5000):stats.append(summarize(data,meta,'Table7','large',SHARED,SHARED,n,cfg,'small'))
        aa=[r for r in arcs if r['configuration']==cfg];check(len(aa)==6,'Missing compromise routes')
        arc=mean(float(r['added_arc_TEU'])/float(r['total_TEU'])*100 for r in aa)
        tsmall=next(r['Mean_seconds'] for r in times if r['Configuration']==cfg and r['Network']=='small' and r['Method']==LABELS[SHARED])
        tlarge=next(r['Mean_seconds'] for r in times if r['Configuration']==cfg and r['Network']=='large' and r['Method']==LABELS[SHARED])
        summary.append({'Configuration':cfg,'Batches':batches,
            'Transfer ΔHV (%) [95% CI]':f"{transfer['mean_relative_percent']:+.2f} {ci_text(transfer['ci95_low'],transfer['ci95_high'])}",
            'Expansion ΔHV (%) [95% CI]':f"{expansion['mean_relative_percent']:+.2f} {ci_text(expansion['ci95_low'],expansion['ci95_high'])}",
            'Added-arc TEU (%)':fmt(arc),'Runtime change (%)':fmt(100*(tlarge/tsmall-1))})
    write(out/'NETWORK_SUMMARY_5000.csv',summary);write(out/'SEARCH_TIMES.csv',times);write(out/'NUMERIC_SUMMARY.csv',stats)
    compare_reference(exp,out,stats)
    return stats
def cv_tables(exp,out):
    p=exp/'results/raw/PER_RUN.csv';check(p.exists(),'CV raw results missing; run complete_on_41.py first')
    source=rows(p);check(len(source)==108,'CV: expected 9 settings x 2 instances x 3 seeds x 2 methods')
    display=[];stats=[]
    for vi,(tag,label) in enumerate(CV):
        part=[dict(r,seed=int(r['seed']),hv=float(r['hv']),pair_instance=r['instance'],configuration='S0') for r in source if r['setting']==tag]
        check(len(part)==12,'Incomplete CV setting '+tag)
        idx={(r['instance'],r['seed'],r['method']):r for r in part};paired=[]
        for r in part:
            if r['method']!=SHARED:continue
            b=idx[r['instance'],r['seed'],'BASE'];check(b['hv']>0,'Zero CV reference HV')
            paired.append(dict(r,relative_percent=100*(r['hv']-b['hv'])/b['hv']))
        lo,hi=boot(paired,'relative_percent',389600000+vi);gain=avg(paired,'relative_percent')
        makespan=avg(paired,'P80_makespan');ontime=avg(paired,'ontime_percent')
        display.append({'Setting':label,'ΔHV (%) [95% CI]':f'{gain:+.2f} {ci_text(lo,hi)}',
            'P80 makespan (h)':fmt(makespan),'On-time rate (%)':fmt(ontime)})
        stats.append(dict(setting=tag,shared_vs_BASE_percent=gain,ci95_low=lo,ci95_high=hi,SL_P80_makespan=makespan,SL_ontime_percent=ontime))
    write(out/'CV_SUMMARY.csv',display);write(out/'NUMERIC_SUMMARY.csv',stats)
    prior=exp/'code/reference_cv.json';diff=[]
    if prior.exists():
        index={r['setting']:r for r in read(prior)}
        for r in stats:
            for k in r:
                if k!='setting' and abs(float(index[r['setting']][k])-r[k])>1e-10:diff.append(dict(setting=r['setting'],field=k,source=index[r['setting']][k],regenerated=r[k]))
    write(out/'SOURCE_SUMMARY_DIFFERENCES.csv',diff,['setting','field','source','regenerated'])
    check(not diff,'CV source summary mismatch')
    return stats
def ablation_tables(exp,out):
    parent=exp.parent;done=[];missing=[]
    for alpha,dirname in [(.8,'01_main_alpha08'),(.9,'02_reeval_alpha09')]:
        src=parent/dirname/'results/generated/S0_S8_vs_adapted.csv'
        if not src.exists():missing.append(alpha);continue
        rr=rows(src);selected=[r for m in ABLATION for r in rr if r['方法']==LABELS[m]]
        check(len(selected)==4,'Incomplete ablation source')
        write(out/f'ABLATION_alpha{str(alpha).replace(".","")}.csv',selected);done.append(alpha)
    dump(out/'CROSS_TABLE_CHECK.json',dict(exact_rows_copied_from_regenerated_main=True,completed_alpha=done,missing_alpha=missing))
    return []
def run(exp,out=None):
    exp=Path(exp).resolve();out=Path(out).resolve() if out else exp/'results/generated'
    check(not out.exists(),'Output exists; use --out to choose a fresh directory')
    if exp.name.startswith(('01_','02_')): f=main_tables
    elif exp.name.startswith('03_'):f=ablation_tables
    elif exp.name.startswith('04_'):f=network_tables
    elif exp.name.startswith('05_'):f=cv_tables
    else:raise ValueError('Unknown experiment')
    result=f(exp,out);print('[TABLES]',exp.name,'->',out,flush=True);return result
