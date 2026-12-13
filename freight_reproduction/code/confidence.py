"""Summarise stored decisions, independent objective evaluations and on-time counts."""
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT/'engine/code'))
sys.path.insert(0,str(ROOT/'experiments/cv_s0_1000/code'))
from validation_adapter import exact_id
from hypervolume import exact_hv_3d
from formulation_statistics import bootstrap
OBJECTIVES=('cost','emission','makespan')
AXES=('C','E','T')
SELECTORS=('front_median','minimum_makespan','minimum_cost')
METRICS=('coverage_cost','coverage_emission','coverage_makespan','ontime_percent')
CONFIGS=('S0','S7','S10')
SEEDS=(993001,993002,993003)


def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def check(v,msg):
    if not v:raise ValueError(msg)

def save(p,records):
    check(bool(records),'Empty output '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def close(x,y):return math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-9)

def keyval(v):
    try:return float(v)
    except (ValueError,TypeError):return v

def verify(got,expected,keys,fields,title):
    def key(r):return tuple(keyval(r[c]) for c in keys)
    a,b=({key(r):r for r in table} for table in (got,expected));check(len(a)==len(got) and len(b)==len(expected) and a.keys()==b.keys(),f'{title}: missing or repeated row, {len(a)} / {len(b)}')
    for k,v in a.items():
        for field in fields:
            x,y=v[field],b[k][field]
            if str(x)==str(y) or (x in ('',None) and y in ('',None)):continue
            try:passes=close(x,y)
            except (TypeError,ValueError):passes=False
            check(passes,f'{title} {k} {field}: computed {x}, archive {y}')
    print(f'CHECKED {title}: {len(got)} rows, {len(fields)} fields',flush=True)

def tag(combo):return 'a'+'_'.join(map(str,combo))

def interval(vals):
    q,m,h=np.quantile(vals,[.25,.5,.75]);return dict(median=m,q25=q,q75=h)

def loadfront(row):
    source=ROOT/row['front_file'];blob=source.read_bytes();check(hashlib.sha256(blob).hexdigest()==row['front_sha256'],f'Front digest {source}');return json.loads(blob)

def hv(points,rule):
    lo=np.array(rule['minimum']);hi=np.array(rule['maximum']);p=np.asarray(points,float);check(p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all(),'Invalid P80 matrix');return float(exact_hv_3d(((p-lo)/np.where(hi>lo,hi-lo,1.)).tolist(),rule['reference'])/rule['divisor'])

def confidence(out,derived):
    index=rows(DATA/'frozen_fronts/INDEX.csv');planrows=rows(DATA/'ontime/PLAN_AUDIT.csv');audit={(r['instance'],r['decision']):r for r in planrows};check(len(audit)==len(planrows),'Repeated on-time decision');cr=rows(derived/'coverage_counts.csv');counts={(r['instance'],int(r['seed']),r['combination'],int(r['front_row'])):r for r in cr};check(len(counts)==len(cr),'Repeated coverage decision');consumed=set();minima={};rates={};cov=[];rr=[];selected=[];runmin=[]
    for r in index:
        if r['study']!='confidence':continue
        cfg,name,combo,seed=r['configuration'],r['instance'],r['setting'],int(r['seed']);front=loadfront(r);ids=[exact_id(v) for v in front];pts=np.array([[float(plan['optimisation_objectives'][k]) for k in OBJECTIVES] for plan in front]);k=(cfg,combo,name,seed);check(k not in minima and np.isfinite(pts).all(),'Invalid confidence front');minima[k]=pts.min(axis=0);runmin.append(dict(configuration=cfg,combination=combo,instance=name,seed=seed,final_plans=len(front),minimum_cost_usd=minima[k][0],minimum_emission_g=minima[k][1],minimum_makespan_h=minima[k][2]));ar=[audit[name,i] for i in ids];denoms={(int(v['denominator']),v['scenario_digest']) for v in ar};check(len(denoms)==1,'Mixed on-time input');den,digest=denoms.pop();vals=[int(v['ontime_count']) for v in ar];check(den%1000==0 and all(0<=v<=den for v in vals),'Invalid on-time count');med=float(np.median(vals));raw_counts=[med]
        for selector,j in [('minimum_makespan',2),('minimum_cost',0)]:
            pos=min(range(len(front)),key=lambda i:(pts[i,j],ids[i],front[i]['source_solution_id'],i));raw_counts.append(vals[pos]);selected.append(dict(configuration=cfg,combination=combo,instance=name,seed=seed,selection=selector,selected_decision=ids[pos],source_solution_id=front[pos]['source_solution_id'],front_row_zero_based=pos,tied_plans=int((pts[:,j]==pts[pos,j]).sum())))
        for sel,v in zip(SELECTORS,raw_counts):
            units=int(round(2*v));rate=50*units/den;rates[k+(sel,)]=(units,den);rr.append(dict(configuration=cfg,combination=combo,instance=name,seed=seed,selection=sel,ontime_units2=units,denominator=den,ontime_percent=rate,realisations=1000,scenario_digest=digest))
        if combo in ('a50_50_50','a80_80_80','a100_100_100'):
            values=[]
            for i,v in enumerate(ids):
                ck=(name,seed,combo,i);w=counts[ck];consumed.add(ck);check(w['decision']==v and w['scenario_digest']==digest and int(w['realisations'])==1000,'Coverage plan or panel mismatch');values.append([int(w[x+'_count'])*.1 for x in OBJECTIVES]+[100*vals[i]/den])
            cov.append(dict(configuration=cfg,instance=name,seed=seed,alpha=int(combo[1:].split('_')[0])/100,realisations=1000,scenario_digest=digest,**dict(zip(METRICS,np.median(values,axis=0)))))
    check(consumed==set(counts) and len(minima)==486,'Incomplete confidence or coverage input');panel=('configuration','combination','instance','seed');verify(rr,rows(DATA/'ontime/ONTIME_PER_RUN.csv'),panel+('selection',),('ontime_units2','denominator','ontime_percent','realisations','scenario_digest'),'on-time run values');verify(selected,rows(DATA/'ontime/SELECTION_AUDIT.csv'),panel+('selection',),('selected_decision','source_solution_id','front_row_zero_based','tied_plans'),'on-time selections');oldmins=rows(DATA/'bounds/RUN_MINIMA_S0_S7.csv');oldmins += [dict(configuration=r['configuration'],combination=r['combination'],instance=r['instance'],seed=r['seed'],final_plans=r['final_plans'],minimum_cost_usd=r['cost_min'],minimum_emission_g=r['emission_min'],minimum_makespan_h=r['makespan_min']) for r in rows(DATA/'s10/RUNS_LONG.csv') if re.fullmatch(r'a(?:50|80|100)_(?:50|80|100)_(?:50|80|100)',r['combination'])];verify(runmin,oldmins,panel,('final_plans','minimum_cost_usd','minimum_emission_g','minimum_makespan_h'),'confidence run minima');verify(cov,rows(DATA/'coverage/COVERAGE_PER_RUN.csv'),('configuration','instance','seed','alpha'),METRICS+('scenario_digest','realisations'),'coverage runs')
    bounds=[];changes=[];pairs=[];ogroups=[];csummary=[];combos=list(itertools.product((50,80,100),repeat=3))
    for cfg in CONFIGS:
        runs=[(f'joint-confirm-{cfg}-{n:03d}',s) for n in (1,2) for s in SEEDS]
        for combo in combos:
            tg=tag(combo);v=np.median([minima[cfg,tg,n,s] for n,s in runs],axis=0)/np.array([1000,1e6,1]);bounds.append(dict(configuration=cfg,combination=tg,runs=6,cost_thousand_usd=v[0],emission_tco2=v[1],makespan_h=v[2]))
        for alpha in (.5,.8,1.):
            g=[r for r in cov if r['configuration']==cfg and r['alpha']==alpha];check(len(g)==6,'Coverage group');rec=dict(configuration=cfg,alpha=alpha,runs=6,realisations=1000)
            for fld in METRICS:rec.update({fld+'_'+k:x for k,x in interval([q[fld] for q in g]).items()})
            csummary.append(rec)
        for axis in range(3):
            for l in (50,100):
                ds=[];ot=defaultdict(list)
                for combo in [k for k in combos if k[axis]==l]:
                    tg=tag(combo);other=list(combo);other[axis]=80;base=tag(other)
                    for name,seed in runs:
                        kt=(cfg,tg,name,seed);kb=(cfg,base,name,seed);ds.append(100*(minima[kt]-minima[kb])/minima[kb]);
                        for sel in SELECTORS:
                            yt,den=rates[kt+(sel,)];yb,denb=rates[kb+(sel,)];check(den==denb,'Paired denominator');dx=(yt-yb)*50/den;ot[sel].append(dx);pairs.append(dict(configuration=cfg,changed_alpha=AXES[axis],level=l/100,instance=name,seed=seed,selection=sel,target=tg,baseline=base,change_pp=dx))
                for i,obj in enumerate(OBJECTIVES):changes.append(dict(configuration=cfg,changed_alpha=OBJECTIVES[axis],level=l/100,objective=obj,pairs=len(ds),**interval(np.array(ds)[:,i])))
                for sel,v in ot.items():ogroups.append(dict(configuration=cfg,changed_alpha=AXES[axis],level=l/100,selection=sel,pairs=len(v),**interval(v),decreases=sum(x<0 for x in v),ties=sum(x==0 for x in v),increases=sum(x>0 for x in v)))
    verify(bounds,rows(DATA/'bounds/MINIMUM_BOUNDS.csv'),('configuration','combination'),('runs','cost_thousand_usd','emission_tco2','makespan_h'),'minimum bounds');verify(changes,rows(DATA/'bounds/BOUND_CHANGES.csv'),('configuration','changed_alpha','level','objective'),('pairs','median','q25','q75'),'bound changes');verify(pairs,rows(DATA/'ontime/ONTIME_PAIRED_CHANGES.csv'),('configuration','changed_alpha','level','instance','seed','selection','target','baseline'),('change_pp',),'on-time differences');verify(ogroups,rows(DATA/'ontime/ONTIME_SUMMARY.csv'),('configuration','changed_alpha','level','selection'),('pairs','median','q25','q75','decreases','ties','increases'),'on-time intervals and signs');verify(csummary,rows(DATA/'coverage/COVERAGE_SUMMARY.csv'),('configuration','alpha'),[k for k in csummary[0] if k not in ('configuration','alpha')],'coverage table')
    for file,rs in [('confidence_minima_runs',runmin),('minimum_bounds',bounds),('confidence_changes',changes),('coverage_runs',cov),('coverage_1000',csummary),('on_time_runs',rr),('on_time_selections',selected),('on_time_pairs',pairs),('on_time_decreases_1000',ogroups)]:save(out/(file+'.csv'),rs)
    fmt=[dict(r,**{k:f'{r[k]:.2f}' for k in ('median','q25','q75')}) for r in ogroups];save(out/'on_time_changes_1000.csv',fmt)

def formulations(out,derived):
    fl=[r for r in rows(DATA/'frozen_fronts/INDEX.csv') if r['study']=='formulations'];oldrules=read(DATA/'treatments/BOUNDS.json');rules=dict(oldrules,**read(DATA/'s10/HV_BOUNDS.json')['instances']);raw={};computed=[];pp=[];summary=[];ci=[];tags={'a80_80_80':'CCP','a100_100_100':'WORST','EV':'EV'}
    for r in fl:
        name=r['instance'];s=int(r['seed']);method=r['setting'];cfg=r['configuration'];
        if name not in raw:raw[name]={x['decision']:[float(x['p80_'+k]) for k in OBJECTIVES] for x in rows(derived/(name+'_1000.csv'))}
        front=loadfront(r);value=hv([raw[name][exact_id(x)] for x in front],rules[name]);computed.append(dict(configuration=cfg,instance=name,seed=s,method=method,hv=value))
    archive=[r for r in rows(DATA/'treatments/PER_RUN_HV.csv') if r['configuration'] in ('S0','S7') and r['evaluation_scenarios']=='1000'];archive.extend(dict(configuration=r['configuration'],instance=r['instance'],seed=r['seed'],method=tags[r['combination']],hv=r['hv']) for r in rows(DATA/'s10/OOS_PER_RUN_HV.csv') if r['realisations']=='1000' and r['statistic'].lower()=='p80');verify(computed,archive,('configuration','instance','seed','method'),('hv',),'formulation run HV');ix={(r['instance'],r['seed'],r['method']):r['hv'] for r in computed};
    for cfg in CONFIGS:
        names=[f'joint-confirm-{cfg}-{n:03d}' for n in (1,2)];methods=('EV','CCP','WORST')
        for name,seed in itertools.product(names,SEEDS):
            base=ix[name,seed,'EV'];pp.append(dict(configuration=cfg,instance=name,seed=seed,**{k:ix[name,seed,k] for k in methods},ccp_percent=100*(ix[name,seed,'CCP']/base-1),worst_percent=100*(ix[name,seed,'WORST']/base-1)))
        for i,method in enumerate(methods):
            ds=np.array([[100*(ix[n,s,method]/ix[n,s,'EV']-1) for s in SEEDS] for n in names]);avg=float(ds.mean());mv=float(np.mean([ix[n,s,method] for n,s in itertools.product(names,SEEDS)]));summary.append(dict(configuration=cfg,method=method,mean_hv=mv,paired_percent=avg));
            if cfg=='S10':
                avg,lo,hi=bootstrap(np,ds,389800003+i);q=interval(ds.ravel());ci.append(dict(configuration=cfg,formulation={'WORST':'Worst case'}.get(method,method),statistic='P80',runs=6,mean_HV=mv,paired_delta_percent_mean=avg,ci95_low=lo,ci95_high=hi,paired_delta_median=q['median'],paired_delta_q25=q['q25'],paired_delta_q75=q['q75'],strictly_above_EV=int((ds>0).sum())))
    old=rows(DATA/'coverage/TREATMENTS_SUMMARY.csv');old=[dict(r,method={'WORSTCASE':'WORST','WORST CASE':'WORST','WORST_CASE':'WORST'}.get(r['method'].upper(),r['method'].upper())) for r in old];verify(summary,old,('configuration','method'),('mean_hv','paired_percent'),'formulations summary');ref=[r for r in rows(DATA/'s10/TREATMENTS_S10.csv') if r['statistic'].lower()=='p80'];verify(ci,ref,('configuration','formulation'),[k for k in ci[0] if k not in ('configuration','formulation','statistic')],'S10 formulation intervals');save(out/'formulations_runs.csv',computed);save(out/'paired_hv.csv',pp);save(out/'formulations_1000.csv',summary);save(out/'formulations_S10_intervals.csv',ci)
