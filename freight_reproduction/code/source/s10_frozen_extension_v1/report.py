"""Summaries from completed new S10 records only. No evaluators are called."""
from s10_common import *
import itertools,math

def summary(root):
    import numpy as np
    sys.path.insert(0,str(EXP/'sensitivity_phase2_v1'))
    from reporting import bootstrap
    sys.path.insert(0,str(EXP/'formal_icm_s0_v1/src/support'))
    from transformer_ppo.archive import exact_hv_3d
    plan=read(root/'PLAN.json');tasks=read(root/'TASKS.json')['tasks'];out=root/('reports_'+str(time.time_ns()));out.mkdir()
    runs=[];evaluations={};allpoints={e['instance_id']:[] for e in plan['entries']}
    for task in tasks:
        td=root/'tasks'/task['tag']/task['entry']['instance_id']/str(task['seed']);mark=done(td,canonical(dict(plan=plan['sha256'],task=task)))
        require(mark is not None,'No complete summary with missing tasks')
        attempt=Path(mark['attempt']);front=read(attempt/'search/final_feasible_nondominated.json');r=read(attempt/'search/RUN_COMPLETE.json');name=r['instance'];key=(task['tag'],name,task['seed'])
        points=np.array([x['optimisation_objectives'] for x in front],float);require(points.ndim==2 and points.shape[1]==3,'Objective shape differs');allpoints[name].extend(points.tolist())
        runs.append(dict(combination=task['tag'],configuration='S10',instance=name,seed=task['seed'],cost_min=float(points[:,0].min()),emission_min=float(points[:,1].min()),makespan_min=float(points[:,2].min()),final_plans=len(front),search_seconds=r['optimisation_seconds'],bundle_sha256=r['model_bundle_sha256'],epoch=r['selected_epoch'],front_path=str(attempt/'search/final_feasible_nondominated.json'),run_path=str(attempt/'search/RUN_COMPLETE.json')))
        for file in attempt.glob('evaluation_*/EVALUATION.json'):
            x=read(file);evaluations[key,x['scenario_count']]=x
            for row in x['summaries']:
                for stat in ('mean','P80','P95'):allpoints[name].append([row[stat+'_'+o] for o in OBJS])
    bounds={n:dict(minimum=np.min(z,0).tolist(),maximum=np.max(z,0).tolist(),reference=[1.1]*3,divisor=1.331) for n,z in allpoints.items()}
    freeze(out/'HV_BOUNDS.json',dict(scope='One union per S10 instance: all 28 formulations/seeds; optimisation bounds and independent mean/P80/P95 points on saved 1000/5000 samples; never change model feature normalisation',instances=bounds))
    def hv(points,name):
        b=bounds[name];lo=np.array(b['minimum']);hi=np.array(b['maximum']);z=(np.array(points)-lo)/np.where(hi>lo,hi-lo,1.)
        return float(exact_hv_3d(z.tolist(),[1.1]*3)/1.331)
    def mediq(x):
        q=np.quantile(np.asarray(x,float),[.25,.5,.75],method='linear');return dict(median=float(q[1]),q25=float(q[0]),q75=float(q[2]))
    own=[];oos=[];coverage=[]
    for r in runs:
        key=(r['combination'],r['instance'],r['seed']);front=read(r['front_path']);r['own_HV']=hv([x['optimisation_objectives'] for x in front],r['instance']);own.append(r)
        for n in (1000,5000):
            if (key,n) not in evaluations:continue
            x=evaluations[key,n];lookup={p['decision']:p for p in x['summaries']};ids=[m['decision'] for m in x['memberships']];selected=x['runs'][0]['selected']
            for stat in ('mean','P80','P95'):
                oos.append(dict(combination=r['combination'],configuration='S10',instance=r['instance'],seed=r['seed'],realisations=n,statistic=stat,hv=hv([[lookup[k][stat+'_'+o] for o in OBJS] for k in ids],r['instance']),search_seconds=r['search_seconds'],source=str(Path(r['run_path']).parent.parent/f'evaluation_{n}/EVALUATION.json')))
            for selection in ('front_median','minimum_makespan','minimum_cost'):
                for metric in ('ontime_percent','coverage_cost','coverage_emission','coverage_makespan'):
                    val=float(np.median([lookup[k][metric] for k in ids])) if selection=='front_median' else lookup[selected[selection]][metric]
                    coverage.append(dict(combination=r['combination'],configuration='S10',instance=r['instance'],seed=r['seed'],realisations=n,selection=selection,metric=metric,value=val))
    csvout(out/'RUNS_LONG.csv',own);csvout(out/'OOS_PER_RUN_HV.csv',oos);csvout(out/'COVERAGE_PER_RUN.csv',coverage)
    appendix=[];confidence=[]
    for tag in plan['vectors']:
        rr=[r for r in own if r['combination']==tag];require(len(rr)==6,'Missing confidence runs')
        ap=dict(configuration='S10',combination=tag,runs=6)
        for obj,unit in [('cost',1000.),('emission',1e6),('makespan',1.)]:
            ap.update({obj+'_'+k:v for k,v in mediq([r[obj+'_min']/unit for r in rr]).items()})
        appendix.append(ap)
        hh=[r['hv'] for r in oos if r['combination']==tag and r['realisations']==5000 and r['statistic']=='P80']
        confidence.append(dict(combination=tag,configuration='S10',runs=6,P80_HV_5000_mean=float(np.mean(hh)),search_seconds_mean=float(np.mean([r['search_seconds'] for r in rr])),search_seconds_sd=float(np.std([r['search_seconds'] for r in rr],ddof=1))))
    csvout(out/'APPENDIX_OWN_BOUNDS.csv',appendix);csvout(out/'CONFIDENCE_SUMMARY_S10.csv',confidence)
    # The same nine-pair pooled calculation used for S0/S7; 54 paired changes per cell.
    idx={(r['combination'],r['instance'],r['seed']):r for r in own};pooled=[];names=sorted(allpoints)
    tagof=lambda v:'a'+'_'.join(str(int(round(x*100))) for x in v)
    for axis,level,obj in itertools.product(range(3),(.5,1.),OBJS):
        deltas=[];absolute=[];by={n:[] for n in names};pairmed=[]
        others=[j for j in range(3) if j!=axis]
        for ab in itertools.product((.5,.8,1.),repeat=2):
            v=[.8]*3
            for j,a in zip(others,ab):v[j]=a
            b=tagof(v);v[axis]=level;t=tagof(v);dd=[]
            for name,seed in itertools.product(names,SEEDS):
                old=idx[b,name,seed][obj+'_min'];new=idx[t,name,seed][obj+'_min'];require(old>0,'Nonpositive paired denominator')
                d=100*(new-old)/old;deltas.append(d);dd.append(d);by[name].append(d);absolute.append((new-old)/({'cost':1000.,'emission':1e6,'makespan':1.}[obj]))
            pairmed.append((ab,float(np.median(dd))))
        base=next(d for ab,d in pairmed if ab==(.8,.8));rest=[d for ab,d in pairmed if ab!=(.8,.8)]
        pooled.append(dict(configuration='S10',changed_alpha=OBJS[axis],level=level,objective=obj,pairs=len(deltas),**mediq(deltas),absolute_median=float(np.median(absolute)),instance001_median=float(np.median(by[names[0]])),instance002_median=float(np.median(by[names[1]])),baseline_pair_median=base,other_pairs_min=min(rest),other_pairs_max=max(rest),baseline_outside=base<min(rest) or base>max(rest)))
    csvout(out/'POOLED_54_BOUND_CHANGES.csv',pooled)
    comparisons=[];forms=['EV','a80_80_80','a100_100_100'];labels=['EV','CCP','Worst case']
    for stat in ('mean','P80','P95'):
        z={(r['combination'],r['instance'],r['seed']):r['hv'] for r in oos if r['realisations']==1000 and r['statistic']==stat}
        for form,label in zip(forms,labels):
            ds=[];wins=0
            for name in names:
                row=[]
                for seed in SEEDS:
                    ev=z['EV',name,seed];value=z[form,name,seed];require(ev>0,'Zero EV denominator; report cannot compute percent gains')
                    row.append(100*(value/ev-1));wins+=int(value>ev)
                ds.append(row)
            avg,lo,hi=bootstrap(np,ds,389800000+len(comparisons));qq=mediq(np.array(ds).ravel())
            comparisons.append(dict(configuration='S10',formulation=label,statistic=stat,runs=6,mean_HV=float(np.mean([z[form,n,s] for n,s in itertools.product(names,SEEDS)])),paired_delta_percent_mean=avg,ci95_low=lo,ci95_high=hi,paired_delta_median=qq['median'],paired_delta_q25=qq['q25'],paired_delta_q75=qq['q75'],strictly_above_EV=wins))
    csvout(out/'TREATMENTS_S10.csv',comparisons)
    cc=[]
    for selection,metric in itertools.product(('front_median','minimum_makespan','minimum_cost'),('ontime_percent','coverage_cost','coverage_emission','coverage_makespan')):
        z={(r['combination'],r['instance'],r['seed']):r['value'] for r in coverage if r['realisations']==1000 and r['selection']==selection and r['metric']==metric}
        for form,label in zip(forms,labels):
            val=[z[form,n,s] for n,s in itertools.product(names,SEEDS)];d=[z[form,n,s]-z['EV',n,s] for n,s in itertools.product(names,SEEDS)]
            cc.append(dict(configuration='S10',formulation=label,selection=selection,metric=metric,**mediq(val),paired_change_pp_median=float(np.median(d))))
    csvout(out/'TREATMENTS_COVERAGE_S10.csv',cc)
    # Publication-ready rows; no hand-entered values.
    def tex(name,headers,rows):
        text='\\begin{tabular}{'+'l'*len(headers)+'}\n\\hline\n'+' & '.join(headers)+' \\\\\n\\hline\n'
        text+=''.join(' & '.join(map(str,r))+' \\\\\n' for r in rows)+'\\hline\n\\end{tabular}\n';(out/name).write_text(text)
    fmt=lambda r,k:f"{r[k+'_median']:.2f} [{r[k+'_q25']:.2f}, {r[k+'_q75']:.2f}]"
    tex('APPENDIX_OWN_BOUNDS.tex',['Combination','Cost (thousand USD)','Emissions (t)','Makespan (h)'],[[r['combination'].replace('_',r'\_'),fmt(r,'cost'),fmt(r,'emission'),fmt(r,'makespan')] for r in appendix])
    tex('TREATMENTS_S10.tex',['Configuration','Formulation','Mean HV',r'$\Delta$HV (\%) [95\% CI]'],[[r['configuration'],r['formulation'],f"{r['mean_HV']:.4f}",f"{r['paired_delta_percent_mean']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]"] for r in comparisons if r['statistic']=='P80'])
    tex('POOLED_54_BOUND_CHANGES.tex',['Changed alpha','Level','Objective','Median [IQR]'],[[r['changed_alpha'],r['level'],r['objective'],f"{r['median']:+.2f} [{r['q25']:+.2f}, {r['q75']:+.2f}]"] for r in pooled])
    smoke=read(root/'SMOKE.json');duration=sum(read(root/'sessions'/x.name)['elapsed_seconds'] for x in (root/'sessions').glob('*.json')) if (root/'sessions').exists() else 0
    report=f'''# S10 frozen-model extension\n\nCompleted 162 confidence searches and 6 EV searches. Training and checkpoint reselection: 0.\n\nFresh instances: joint-confirm-S10-001/002; 50 batches; window multiplier 1.0; seeds 993001–993003. Generated using the original generator, after reproducing all six original cargo manifests. No final_test instance reused.\n\n5000 evaluations: 162 fronts. Independent 1000 evaluations: 18 fronts (EV, CCP, worst case). Frozen scenario metadata contains file and array SHA-256. EV optimisation uses expected durations, not the stochastic optimisation sample; all formulations share the OOS arrays.\n\nSmoke search: {smoke['search_seconds']:.3f} s; total smoke task including both reevaluations: {smoke['worker_seconds']:.3f} s; peak child RSS: {smoke['peak_memory_mib']:.3f} MiB. Earlier local-machine full-search projection was 139.122583 s; server measured difference: {smoke['search_seconds']-139.122583:+.3f} s ({100*(smoke['search_seconds']/139.122583-1):+.2f}%). Hardware differs.\n\nSee COMPLETE.json for full wall-clock duration including resumed sessions; session records retain active driver durations.\n\nAPPENDIX_OWN_BOUNDS: six-run medians and linear-interpolation quartiles, own optimisation quantiles on 100 draws. POOLED_54_BOUND_CHANGES: nine context-matched pairs times six runs, paired percentage changes. CONFIDENCE_SUMMARY_S10: 27-combination P80 HV on 5000 draws and original search times. TREATMENTS_S10: three formulations on the SAME separate 1000 draws, empirical mean/P80/P95, relative to paired EV; 50,000 instance-then-seed bootstrap resamples. TREATMENTS_COVERAGE_S10: front median or own-bound extremal plans; batches equally weighted, last split arrival per batch, then scenario average.\n\nHV_BOUNDS specifies a single union per instance across all saved own/mean/P80/P95 points in this S10 extension, all models, seeds and both OOS sizes; reference (1.1,1.1,1.1), divide by 1.331, no clipping. These are S10 reporting bounds; frozen model feature normalisation is unchanged. Positive zero-span protection uses span=1. Main-paper row numbering may change; filenames state contents. Original S0/S7 results and manuscript files were not edited.\n\nAll task logs, raw objectives, batch arrivals, final decisions, actual bundle hashes, epochs, gates and failed attempts remain under the new output root. No missing values were imputed.\n'''
    (out/'report.md').write_text(report)
    return out
