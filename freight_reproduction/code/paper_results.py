from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev
import csv, hashlib, json, math, shutil, subprocess, sys
import numpy as np
import confidence as c
from main_statistics import equal_mean, bootstrap
from release_common import canonical

D=c.DATA
ROOT=c.ROOT
STD='NSGA2_STANDARD'
SH='ICM_SHARED_SUPERVISED'
M='M_LEARN'
key=lambda r:(r['configuration'],r['instance'],int(r['seed']))


def validation(out):
    import torch
    from validation_math import SharedTransformer, IndependentBank, choose_gates, validation_score
    torch.set_num_threads(1)
    base=D/'validation/inputs'; records=[]
    for kind,info in c.read(base/'metadata.json').items():
        history=c.read(next((D/'validation/source').rglob(kind+'/VALIDATION.json')))
        expected={int(v['epoch']):v for v in history['candidates']}; scores=[]
        c.check(set(expected)=={10,20,30},'Training checkpoints')
        for epoch in sorted(expected):
            path=base/kind/f'seed_991001_epoch_{epoch}.pt'
            c.check(hashlib.sha256(path.read_bytes()).hexdigest()==info['weights'][str(epoch)],'Checkpoint hash')
            ck=torch.load(path,map_location='cpu'); c.check(ck['epoch']==epoch and ck['plan_sha256']==info['plan_sha256'],'Training identity')
            cls=IndependentBank if kind=='independent_model' else SharedTransformer
            model=cls(info['dimensions'],info['settings']['width']);model.load_state_dict(ck['model']);model.eval(); gs=[]
            for comp in 'ICM':
                folder=base/kind/comp; rows=c.read(folder/'rows.json'); targets=np.load(folder/'targets.npy',allow_pickle=False); seen=[];pred=np.full((1,len(rows),8),np.nan)
                with torch.inference_mode():
                    for f in sorted(folder.glob('batch_*.npz')):
                        with np.load(f,allow_pickle=False) as b:
                            ids=b['indices'];seen.extend(ids.tolist());pred[0,ids]=model(comp,*(torch.from_numpy(b[f'x{j}']) for j in range(4))).numpy()
                c.check(sorted(seen)==list(range(len(rows))) and np.isfinite(pred).all(),f'Incomplete validation batch {comp}')
                scale=info['target_scales'][comp]; g=choose_gates(rows,pred,targets,scale,info['settings']);old=expected[epoch]['gates'][comp];gs.append(g)
                for k in ('disabled','lambda','threshold_scaled','mean_gain','mean_raw_gain','switch_fraction'):c.check(c.close(g[k],old[k]),f'{kind} epoch {epoch} {comp} {k}')
                for k in ('per_configuration','per_configuration_raw_gain'):
                    c.check(g[k].keys()==old[k].keys() and all(c.close(v,old[k][cfg]) for cfg,v in g[k].items()),f'{kind} {epoch} {comp} {k}')
                if kind=='independent_model':
                    raw=validation_score(rows,pred,None,0.,.05,targets=targets/scale);fixed=choose_gates(rows,pred,targets,scale,dict(info['settings'],gate_threshold_scaled=[.05]));records.append(dict(epoch=epoch,component=comp,validation_states=len(rows),threshold_tested=.05,gain_if_enabled=raw['mean_gain'],switches_if_enabled=round(raw['switch_fraction']*len(rows)),enabled_after_validation=not fixed['disabled'],validation_switches=round(fixed['switch_fraction']*len(rows))))
            score=mean(g['mean_gain'] for g in gs); switches=mean(g['switch_fraction'] for g in gs);c.check(c.close(score,expected[epoch]['score']) and c.close(switches,expected[epoch]['switch_fraction']),'Epoch score');scores.append((-score,switches,epoch))
        c.check(min(scores)[2]==history['selected']['epoch'],kind+' selected epoch')
    ref=c.rows(D/'validation/replayed/GATES_BY_EPOCH.csv');c.verify(records,ref,('epoch','component'),list(ref[0])[2:],'component gates from checkpoints');c.save(out/'component_validation.csv',records)


def performance(out,main,derived):
    raw=c.rows(main/'PER_RUN_HV.csv'); lookup={(r['table'],r['method'],int(r['evaluation_scenarios']),key(r)):r for r in raw};c.check(len(lookup)==len(raw),'Repeated engine run')
    ref1={key(r):r for r in c.rows(D/'mutation/PER_RUN_100.csv')};ref2={key(r):r for r in c.rows(D/'mutation/PER_RUN.csv')};rules=c.read(D/'mutation/HV_BOUNDS.json');over=c.read(D/'mutation/PILOT_PROTOCOL.json')['override'];c.check(over['M.disabled'] is False and over['M.threshold_scaled']==.02,'M gate setting');new={}; times={}; forecast={}; mrows=[]
    for r in c.rows(D/'frozen_fronts/INDEX.csv'):
        if r['study']!='mutation':continue
        k=key(r);cfg,name,seed=k;front=c.loadfront(r); folder=D/'mutation/p80'/name/str(seed);c.check(r['front_sha256']==ref1[k]['front_sha256'],'M front identity');j=D/'mutation/runs'/name/str(seed);times[k]=float(c.read(j/'RUN_COMPLETE.json')['optimisation_seconds']);c.check(c.close(times[k],ref2[k]['search_seconds']),'M search time')
        if name not in forecast:forecast[name]={x['decision']:[float(x['p80_'+o]) for o in c.OBJECTIVES] for x in c.rows(derived/(name+'_100.csv'))}
        for n,rhv,rstd in [(100,ref1[k]['hv_fresh100'],ref1[k]['standard_hv_fresh100']),(1000,ref2[k]['on_hv'],ref2[k]['standard_hv'])]:
            pts=np.load(folder/f'{n}.npy',allow_pickle=False);c.check(pts.shape==(len(front),3),f'M front length {k} {n}')
            if n==100:c.check(np.allclose(pts,[forecast[name][c.exact_id(x)] for x in front],rtol=1e-12,atol=1e-9),f'M P80 order {k}')
            v=c.hv(pts,rules['Table5/'+name]);sv=float(lookup['Table5',STD,n,k]['hv']);c.check(c.close(v,rhv) and c.close(sv,rstd),f'M / Standard HV {k} {n}');new[n,k]=v
            mrows.append(dict(configuration=cfg,instance=name,seed=seed,realisations=n,method=M,hv=v,standard_hv=sv,search_seconds=times[k],front_sha256=r['front_sha256']))
    c.check(len(new)==108 and len(times)==len(ref1)==len(ref2)==54,'M panel');c.save(out.parent/'details/mutation_hv.csv',mrows)
    old=c.rows(D/'mutation/TABLE8_100_1000.csv'); panels={}; result={}
    for table,methods,size in [('Table5',[r['method'] for r in old],54),('Table6',[STD,'BASE',SH,'ICM_TERMINAL_PPO'],27)]:
        seq=[]
        for method in methods:
            gains={}
            for n in (100,1000):
                g=[]
                for (t,m,sz,k),r in lookup.items():
                    if (t,m,sz)!=(table,method,n):continue
                    override=table=='Table5' and method==M;v=new[n,k] if override else float(r['hv']);sv=float(lookup[t,STD,n,k]['hv']); sec=times[k] if override else float(r['search_seconds']);g.append(dict(configuration=k[0],instance=k[1],seed=k[2],gain=100*(v-sv)/sv,time=sec,hv=v))
                c.check(len(g)==size,'Missing '+str((table,method,n)));g.sort(key=key);gains[n]=equal_mean(g,'gain');panels[table,method,n]=g
            seed=int(canonical(dict(table=table,configuration='ALL',network='expanded',method=method,reference_method=STD,reference_network='expanded',evaluation_scenarios=1000,comparison='within_network'))[:8],16)
            lo,hi=('','') if method==STD else bootstrap(np,g,'gain',seed); ts=[x['time'] for x in g];seq.append(dict(method=method,gain_100_pct=gains[100],gain_1000_pct=gains[1000],ci95_low_1000_pct=lo,ci95_high_1000_pct=hi,search_mean_s=mean(ts),search_sd_s=stdev(ts)))
        result[table]=seq
    c.verify(result['Table5'],old,('method',),list(old[0])[1:],'13-method development panel');c.save(out/'development_performance.csv',result['Table5'])
    refs={(r['method'],int(r['evaluation_scenarios'])):r for r in c.rows(D/'reference/VERSUS_STANDARD.csv') if r['table']=='Table6' and r['configuration']=='ALL' and r['reference_method']==STD and r['network']==r['reference_network']=='expanded'}
    for r in result['Table6']:
        if r['method']==STD and (STD,1000) not in refs:continue
        for n in (100,1000):c.check(c.close(r[f'gain_{n}_pct'],refs[r['method'],n]['mean_relative_percent']),'Generalisation gain')
        a=refs[r['method'],1000];c.check(c.close(r['search_mean_s'],a['runtime_mean_s']) and c.close(r['search_sd_s'],a['runtime_sd_s']),'Generalisation time')
        if r['method']!=STD:c.check(c.close(r['ci95_low_1000_pct'],a['ci95_low']) and c.close(r['ci95_high_1000_pct'],a['ci95_high']),'Generalisation CI')
    c.save(out/'generalisation_performance.csv',[dict(r,change_1000_minus_100_pp=r['gain_1000_pct']-r['gain_100_pct']) for r in result['Table6']]);g=[]
    for x,y in zip(panels['Table6',SH,1000],panels['Table6','BASE',1000]):
        c.check(key(x)==key(y),'Generalisation pair');g.append(dict(x,d=x['gain']-y['gain']))
    avg=equal_mean(g,'d');lo,hi=bootstrap(np,g,'d',4228646815);c.check(all(c.close(x,y) for x,y in zip((avg,lo,hi),(28.29372148689981,13.494645335818817,43.55790130511485))),'Generalisation contrast');c.save(out/'generalisation_contrast.csv',[dict(pairs=len(g),shared_minus_enhanced_pp=avg,ci95_low=lo,ci95_high=hi)]);return panels


def significance(out,panels):
    import rank_protocol as rp
    for n in (1000,5000):
        group=f'fresh_{n}';rs=c.rows(D/'significance'/f'used_runs_{group}.csv'); smap={str(s):s for s in rp.SEEDS};values={(r['method'],r['configuration'],r['instance'],smap[r['seed']]):Fraction(r['hv']) for r in rs};c.check(len(values)==len(rs)==648,'Significance inputs'); ref=c.rows(D/'significance'/f'results_{group}.csv'); old,means=rp.analyse(group,values,rs)
        for rec,mask,k in [(old,'comparison',('scope','other_method')),(means,'group_method_mean',('scope','method'))]:
            c.verify(rec,[x for x in ref if x['row_type']==mask],k,[f for f in rec[0] if f not in k],'archived signed ranks '+group+' '+mask)
        c.save(out/f'paired_significance_{n}_archived.csv',old)
        if n==1000:
            now={}
            for m in rp.METHODS:
                for r in panels['Table5',m,n]:now[m,r['configuration'],r['instance'],smap[str(r['seed'])]]=Fraction(str(r['hv']))
            current,_=rp.analyse(group,now,[]);c.save(out/'paired_significance_1000_m002.csv',current)


def network(out,net):
    from runtime import evaluator_runtime
    ev=evaluator_runtime();base=ROOT/'engine/code/inputs/network';ds=c.read(base/'DATASET.json');sheets={};packets={};edges={};plan_shares=defaultdict(list);alloc=[]
    for g in ds['groups']:
        f=base/g['folder'];packet=c.read(f/'INPUTS.json');inst=packet['instance'];p=f/'network.xlsx';d=hashlib.sha256(p.read_bytes()).hexdigest()
        if d not in sheets:
            arcs=ev.base.load_network_from_extended(str(p))[5];sheets[d]={(a.from_node,a.to_node,a.mode) for a in arcs}
        edges[inst['pair_id'],inst['network']]=sheets[d];packets[inst['instance_id']]=packet
    plans=c.read(D/'network/compromise_decisions.json');c.check(len({(v['instance'],v['seed']) for v in plans})==len(plans)==18,'Network plan count')
    for r in plans:
        name=r['instance'];seed=int(r['seed']);pair=r['pair_instance'];cfg=r['configuration'];solution=r['solution'];packet=packets[name];idx={x['exact_decision_id']:x for x in packet['decisions']};ids=[x['exact_decision_id'] for x in packet['memberships'] if x['method']==SH and int(x['seed'])==seed];chosen=c.exact_id(solution);c.check(chosen in ids,'Network front membership');pts=np.array([[idx[i]['optimisation_objectives'][j] for j in c.OBJECTIVES] for i in ids]);span=np.ptp(pts,axis=0);loss=(((pts-pts.min(0))/np.where(span>0,span,1))**2).sum(1);c.check(c.close(loss[ids.index(chosen)],min(loss)),'Network compromise selection '+name);added=edges[pair,'large']-edges[pair,'small'];qty={int(x['batch_id']):x['quantity'] for x in packet['instance']['batches']};used=vol=0.
        for b in solution['decision']:
            for j,a in enumerate(b['allocations']):
                ns=a['nodes'];ms=a['modes'];legs=list(zip(ns,ns[1:],ms));c.check(len(ms)==len(ns)-1 and all(x in edges[pair,'large'] for x in legs),'Unknown network arc');teu=float(qty[int(b['batch_id'])])*a['share']; hits=[x for x in legs if x in added];vol+=teu;used+=teu*bool(hits);alloc.append(dict(configuration=cfg,pair_instance=pair,instance=name,seed=seed,batch_id=b['batch_id'],allocation=j,origin=b['origin'],destination=b['destination'],share=a['share'],TEU=teu,nodes=json.dumps(ns),modes=json.dumps(ms),added_arcs=json.dumps(hits),uses_added_arc=bool(hits)))
        c.check(c.close(vol,sum(float(q) for q in qty.values())),'Network cargo total');plan_shares[cfg].append(100*used/vol)
    original=c.rows(ROOT/'results/network/COMPROMISE_ALLOCATIONS.csv');ak=('configuration','instance','seed','batch_id','allocation');c.verify(alloc,original,ak,('pair_instance','origin','destination','share','TEU','uses_added_arc'),'network allocations'); ai={tuple(str(r[k]) for k in ak):r for r in original}
    for r in alloc:
        b=ai[tuple(str(r[k]) for k in ak)];c.check(all(json.loads(r[k])==json.loads(b[k]) for k in ('nodes','modes')) and len(json.loads(r['added_arcs']))==len(json.loads(b['added_arcs'])),'Network path identity')
    ar=[dict(configuration=cfg,compromise_plans=len(v),added_arc_TEU_percent=mean(v)) for cfg,v in plan_shares.items()];c.verify(ar,c.rows(ROOT/'results/network/ADDED_ARCS_SUMMARY.csv'),('configuration',),('compromise_plans','added_arc_TEU_percent'),'network added-arc volume');c.save(out/'added_arc_shares.csv',ar)
    keys=('table','configuration','network','method','reference_method','reference_network','evaluation_scenarios','comparison');fields=('runs','mean_hv','reference_mean_hv','mean_relative_percent','ci95_low','ci95_high','runtime_mean_s','runtime_sd_s')
    for file in ('RESULTS_1000','EXPANSION','TRANSFER'):
        rs=c.rows(net/(file+'.csv'));c.verify(rs,c.rows(ROOT/'results/network'/(file+'.csv')),keys,fields,'network '+file)
    vol={r['configuration']:r['added_arc_TEU_percent'] for r in ar};rs=[r for r in c.rows(net/'RESULTS_1000.csv') if r['configuration'] in c.CONFIGS];small=[r for r in rs if r['network']==r['reference_network']=='small' and r['reference_method']==STD];big=[dict(r,added_arc_TEU_percent=vol[r['configuration']]) for r in rs if r['comparison']=='large_vs_small' and r['method']==r['reference_method']==SH];c.check(len(small)==9 and len(big)==3,'Network tables');c.save(out/'network_performance.csv',small);c.save(out/'network_expansion.csv',big)


def views(out,det):
    def get(name):return c.rows(det/(name+'.csv'))
    q=('median','q25','q75');cov=[];metrics=('cost_coverage_percent','emission_coverage_percent','makespan_coverage_percent','ontime_percent')
    for r in get('coverage_1000'):
        for k,m in zip(c.METRICS,metrics):cov.append(dict(configuration=r['configuration'],symmetric_alpha=r['alpha'],metric=m,**{x:f'{float(r[k+"_"+x]):.2f}' for x in q},realisations=r['realisations'],runs=r['runs']))
    c.save(out/'coverage_1000.csv',cov);ot=get('on_time_decreases_1000');c.save(out/'on_time_changes_1000.csv',[dict(configuration=r['configuration'],changed_alpha=r['changed_alpha'],level=r['level'],metric='whole_front' if r['selection']=='front_median' else r['selection'],**{x:f'{float(r[x]):.2f}' for x in q},paired_changes=r['pairs']) for r in ot]);c.save(out/'on_time_decreases_1000.csv',[dict(configuration=r['configuration'],median_ontime_change_pp=r['median'],decreases=r['decreases'],pairs=r['pairs'],realisations=1000,selector='minimum bound; decision_id; source_solution_id; front_row') for r in ot if r['selection']=='minimum_makespan' and r['changed_alpha']=='T' and float(r['level'])==1.]);mins=get('confidence_minima_runs');units=np.array([1000,1e6,1]);delta=defaultdict(list);jobs={}
    for r in mins:jobs[r['configuration'],r['combination'],r['instance'],r['seed']]=np.array([float(r[k]) for k in ('minimum_cost_usd','minimum_emission_g','minimum_makespan_h')])
    for (cfg,tag,name,seed),x in jobs.items():
        v=tag[1:].split('_')
        for j,k in enumerate(c.OBJECTIVES):
            if v[j]=='80':continue
            base=v.copy();base[j]='80';d=(x-jobs[cfg,'a'+'_'.join(base),name,seed])/units
            for i,o in enumerate(c.OBJECTIVES):delta[cfg,k,int(v[j])/100,o].append(d[i])
    for cfg in c.CONFIGS:
        bs=[]
        for r in get('minimum_bounds'):
            if r['configuration']!=cfg:continue
            a=[int(x)/100 for x in r['combination'][1:].split('_')];bs.append(dict(configuration=cfg,alpha_C=a[0],alpha_E=a[1],alpha_T=a[2],minimum_cost_thousand_USD=f'{float(r["cost_thousand_usd"]):.1f}',minimum_emissions_tCO2=f'{float(r["emission_tco2"]):.1f}',minimum_makespan_h=f'{float(r["makespan_h"]):.1f}',runs=6,optimisation_realisations=100))
        cs=[dict(r,absolute_median=np.median(delta[cfg,r['changed_alpha'],float(r['level']),r['objective']])) for r in get('confidence_changes') if r['configuration']==cfg];c.save(out/f'minimum_bounds_{cfg}.csv',bs);c.save(out/f'confidence_changes_{cfg}.csv',cs)
        if cfg=='S10':c.verify(cs,c.rows(D/'s10/POOLED_54_BOUND_CHANGES.csv'),('configuration','changed_alpha','level','objective'),('pairs',*q,'absolute_median'),'S10 absolute and relative changes')
    wide=[];pairs=get('paired_hv')
    for cfg in c.CONFIGS:
        g=[r for r in pairs if r['configuration']==cfg];f=lambda k:mean(float(r[k]) for r in g);wide.append(dict(configuration=cfg,pairs=len(g),realisations=1000,EV_mean_HV=f('EV'),CCP_mean_HV=f('CCP'),Worst_mean_HV=f('WORST'),CCP_paired_change_percent=f('ccp_percent'),Worst_paired_change_percent=f('worst_percent'),CCP_strict_wins=sum(float(r['CCP'])>float(r['EV']) for r in g),Worst_strict_wins=sum(float(r['WORST'])>float(r['EV']) for r in g)))
    c.save(out/'formulations_1000.csv',wide);c.save(out/'formulations_S10_intervals.csv',[dict(formulation=r['formulation'],statistic='P80',realisations=1000,**{k:r[k] for k in ('runs','mean_HV','paired_delta_percent_mean','ci95_low','ci95_high','strictly_above_EV')}) for r in get('formulations_S10_intervals')])


def build(out,engine,derived):
    out=Path(out);tables=out/'tables';details=out/'details';tables.mkdir(parents=True);details.mkdir();c.formulations(details,derived);c.confidence(details,derived);views(tables,details);validation(tables);g=performance(tables,engine/'main_alpha08',derived);significance(tables,g);network(tables,engine/'network');cv=out/'cv';subprocess.run([sys.executable,'-B',str(ROOT/'experiments/cv_s0_1000/code/cv_replay.py'),str(cv)],check=True)
    for name in ('cv_sensitivity.csv','cv_water_change.csv'):shutil.copyfile(cv/name,tables/name)
    return tables
