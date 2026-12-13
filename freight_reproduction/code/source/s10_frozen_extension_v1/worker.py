from s10_common import *
import argparse,copy,inspect,resource,subprocess,math

def scenario(np,base,stem):
    m=read(Path(stem).with_suffix('.json'));path=Path(stem).with_suffix('.npz');require(sha(path)==m['data_sha256'],'Scenario data hash differs')
    with np.load(path,allow_pickle=False) as z:travel=z['travel'];border=z['border']
    return base.ScenarioSet(size=m['size'],seed=m['seed'],stochastic=m['stochastic'],
        travel_multiplier={tuple(k):travel[i] for i,k in enumerate(m['travel_keys'])},border_delay_h={tuple(k):border[i] for i,k in enumerate(m['border_keys'])},
        arc_border_event={tuple(k):tuple(v) for k,v in m['arc_border_event']},border_event_mean_h={tuple(k):v for k,v in m['border_event_mean_h']})

def search(root,task,out):
    plan=read(root/'PLAN.json');model=plan['models'][task['tag']];e=task['entry'];name=e['instance_id'];s=copy.deepcopy(plan['ev_settings'] if task['tag']=='EV' else plan['settings']);p=search_runtime()
    from run_ev_ccp_oos_pilot import scenario_digest
    sys.path.insert(0,str(EXP/'sensitivity_phase2_v1'));from adapter import settings_adapter
    policy=p.SharedPolicy(Path(model['folder']));require(sha(Path(model['folder'])/'BUNDLE.json')==model['bundle_sha256'],'Model changed')
    opt=scenario(p.np,p.base,plan['scenarios'][name]['optimization_100']);expect=scenario(p.np,p.base,plan['scenarios'][name]['expected_inputs'])
    require(scenario_digest(opt)==read(Path(plan['scenarios'][name]['optimization_100']).with_suffix('.json'))['scenario_digest'],'Optimization roundtrip differs')
    original=p.base.build_scenario_set;sig=inspect.signature(original);calls={'optimization':0,'expected':0}
    evmode=task['tag']=='EV'
    if not evmode:s.update(confidence=plan['vectors'][task['tag']][0],confidence_vector=plan['vectors'][task['tag']])
    def frozen(*args,**kwargs):
        v=sig.bind(*args,**kwargs);v.apply_defaults();a=v.arguments
        if a['stochastic']:
            require(not evmode and a['size']==100 and a['seed']==e['ccp100_seed'],'Unexpected stochastic sampler')
            require({(x.from_node,x.to_node,x.mode) for x in a['arcs']}==set(opt.travel_multiplier),'Frozen arc set differs')
            calls['optimization']+=1;return opt
        if evmode:
            require(a['size']==1,'EV expected input count differs');calls['expected']+=1;return expect
        return original(*args,**kwargs)
    def factory(*args,**kwargs):return p.BudgetController(*args,settings=s,arm='ICM_SHARED_SUPERVISED',learned=policy,**kwargs)
    clear=p.base.clear_inherited_evaluation_cache;p.base.clear_inherited_evaluation_cache=lambda *a:None;p.base.build_scenario_set=frozen
    vector=plan['vectors'].get(task['tag'],[.8]*3);start=time.monotonic()
    try:
        with settings_adapter(p.base,vector) as proof:
            result=p.run_episode(Path(plan['workbook']),root/'instances'/(name+'.json'),out,None,p.legacy_learning.normalizer(policy.bundle['normalization']),
              algorithm_seed=task['seed'],evaluation_budget=s['budget'],pop_size=s['population'],generations=plan['generations'],
              evaluation_mode='deterministic' if evmode else 'ccp',component='BASE',scenario_count=1 if evmode else 100,
              ccp_confidence=vector[0],uncertainty_profile='transport_border_saa_v1',inference_controller_factories={'BASE':factory},method_override='ICM_SHARED_SUPERVISED')
    finally:p.base.clear_inherited_evaluation_cache=clear;p.base.build_scenario_set=original
    require(result['real_objective_evaluation_count'] in (4999,5000) and result['hidden_candidate_objective_evaluations']==0,'Formal budget invalid')
    cfg=read(out/'configuration.json');sc=expect if evmode else opt
    require(cfg['scenario_digest']==scenario_digest(sc),'Search did not use frozen inputs')
    require(calls['expected']>0 if evmode else calls['optimization']>0,'Frozen sampler not used')
    if not evmode:require(proof['first_samples']==[100]*3 and proof['ccp_calls']>0,'Wrong objective aggregation')
    metadata=dict(instance=name,configuration='S10',seed=task['seed'],arm='ICM_SHARED_SUPERVISED',combination=task['tag'],
      confidence_vector=None if evmode else vector,alpha=None if evmode or len(set(vector))!=1 else vector[0],objective_model='EV_expected_inputs' if evmode else 'own_confidence_bounds',
      model_bundle_sha256=model['bundle_sha256'],model_folder=model['folder'],selected_epoch=model['selected']['epoch'],
      gates=model['selected']['gates'],checkpoint_sha256=model['checkpoint_sha256'],plan_sha256=plan['sha256'],
      scenario_digest=scenario_digest(sc),source_commit=plan['source_commit'],delivery_commit=plan['delivery_commit'],sampler_calls=calls,training_updates=0,checkpoint_reselection=False,
      search_worker_seconds=time.monotonic()-start,peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if sys.platform!='darwin' else 1024**2))
    cfg.update(metadata);result.update(metadata);write(out/'configuration.json',cfg);write(out/'RUN_COMPLETE.json',result)
    require(bool(read(out/'final_feasible_nondominated.json')),'Empty final feasible front')

def evaluate(root,task,folder,n):
    np,ev,hv,full,inv,io=eval_runtime()
    from evaluation import sample_values,routes,quantiles
    plan=read(root/'PLAN.json');e=task['entry'];name=e['instance_id'];src=folder/'search';cfg=read(src/'configuration.json');run=read(src/'RUN_COMPLETE.json')
    front=read(src/'final_feasible_nondominated.json');require(front and all(x['training_feasible'] for x in front),'Invalid final front')
    old=read(Path(plan['confidence_source'])/'PLAN.json')['sources']
    ref=next(x for x in old if x['configuration']=='S7');sample=read(ref['front_path'])[0]
    require(set(sample)<=set(front[0]),'Front schema differs from original S7')
    er=io.evaluator(ev,root/'instances'/(name+'.json'),cfg,Path(plan['workbook']),.8)
    evmode=task['tag']=='EV';v=plan['vectors'].get(task['tag'],[.8]*3)
    stem=Path(plan['scenarios'][name]['expected_inputs' if evmode else 'optimization_100'])
    sc=io.load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'));full.activate(ev,sc)
    ev.base.RISK_METRIC='deterministic' if evmode else 'ccp'
    out=folder/f'evaluation_{n}';out.mkdir();repro=[];points=np.array([inv.vector(x) for x in front]);selected={'minimum_cost':int(np.argmin(points[:,0])),'minimum_makespan':int(np.argmin(points[:,2]))}
    span=np.where(points.max(0)>points.min(0),points.max(0)-points.min(0),1.);selected['compromise']=int(np.argmin(np.linalg.norm((points-points.min(0))/span,axis=1)))
    for row in front:
        inv.validate_decision(row,e);values,_,_=sample_values(np,ev,er,row,False);q=values[:,0] if evmode else quantiles(np,values,v)
        require(np.allclose(q,inv.vector(row),rtol=full.RTOL,atol=full.ATOL),'Optimization objectives do not reproduce')
        repro.append(dict(decision=inv.exact_id(row),maximum_absolute_difference=float(np.max(np.abs(q-inv.vector(row))))))
    csvout(out/'OPTIMIZATION_REPRODUCTION.csv',repro)
    stem=Path(plan['scenarios'][name][f'fresh_{n}']);sc=io.load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'));full.activate(ev,sc)
    ev.base.RISK_METRIC='ccp';ev.base.CONFIDENCE_COST=ev.base.CONFIDENCE_EMISSION=ev.base.CONFIDENCE_TIME=.8
    start=time.monotonic();raw=out/'raw';raw.mkdir();summaries=[];members=[];rawstart=time.monotonic()
    for i,row in enumerate(front):
        import shutil
        require(shutil.disk_usage(out).free>2*1024**3,'Less than 2 GiB free; preserving partial task')
        key=inv.exact_id(row);values,ontime,arr=sample_values(np,ev,er,row,True);ordered=np.sort(values,axis=1);metrics={'ontime_percent':100*ontime}
        for j,obj in enumerate(OBJS):
            metrics['mean_'+obj]=float(values[j].mean());metrics['max_'+obj]=float(values[j].max());metrics['coverage_'+obj]=100*float((values[j]<=points[i,j]).mean())
            for q in (50,80,90,95):metrics[f'P{q}_'+obj]=float(ordered[j,math.ceil(q*n/100)-1])
        path=raw/(key+'.npz')
        if not path.exists():
            with path.open('xb') as f:np.savez_compressed(f,objectives=values,batch_arrivals=arr,batch_ids=np.array([b.batch_id for b in er.batches]),batch_deadlines=np.array([b.LT for b in er.batches]),planned_objectives=points[i])
        meta=dict(identity=dict(instance=name,scenario=ev.scenario_digest(sc),decision=key,save_raw=True),metrics=metrics,routes=routes(np,er,row),npz_path=str(path),npz_sha256=sha(path),batch_order=[b.batch_id for b in er.batches])
        mp=raw/(key+'.json');freeze(mp,meta)
        summaries.append(dict(decision=key,metadata=str(mp),metadata_sha256=sha(mp),**metrics));members.append(dict(method='ICM_SHARED_SUPERVISED',seed=task['seed'],decision=key))
        write(out/'PROGRESS.json',dict(done=i+1,total=len(front),updated_utc=now(),elapsed_seconds=time.monotonic()-start))
    rr=dict(method='ICM_SHARED_SUPERVISED',seed=task['seed'],final_plans=len(front),unique_final_plans=len(set(x['decision'] for x in members)),actual_evaluations=run['real_objective_evaluation_count'],search_seconds=run['optimisation_seconds'],
      selected={k:inv.exact_id(front[i]) for k,i in selected.items()},source=dict(front_path=str(src/'final_feasible_nondominated.json'),run_path=str(src/'RUN_COMPLETE.json'),config_path=str(src/'configuration.json')))
    result=dict(completed=True,configuration='S10',instance=name,confidence_vector=None if evmode else v,scenario_seed=sc.seed,scenario_digest=ev.scenario_digest(sc),scenario_source=str(stem),scenario_count=n,
      runs=[rr],memberships=members,summaries=summaries,raw_saved=True,new_searches=0,evaluation_seconds=time.monotonic()-rawstart,
      peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if sys.platform!='darwin' else 1024**2))
    if n==5000:
        refp=read(Path(plan['confidence_source'])/'variants/a80_80_80/VARIANT_COMPLETE.json')
        refp=next(read(x) for x in refp['evaluations'] if read(x)['configuration']=='S7')
        require(set(refp)<=set(result),'Evaluation schema differs from original S7')
    freeze(out/'EVALUATION.json',result);csvout(out/'PER_PLAN_SUMMARY.csv',summaries)

def main(a):
    root=Path(a.root);task=read(Path(a.task));plan=read(root/'PLAN.json')
    if a.mode=='search':search(root,task,Path(a.attempt)/'search');return
    if a.mode=='evaluate':evaluate(root,task,Path(a.attempt),a.count);return
    verify(plan['files']);td=Path(a.task).parent;identity=canonical(dict(plan=plan['sha256'],task=task))
    if done(td,identity):print('SKIP verified task',a.task);return
    attempt=td/f'attempt_{time.time_ns()}';attempt.mkdir();start=time.monotonic()
    for mode,count in [('search',0)]+[('evaluate',n) for n in ([1000] if task['tag']=='EV' else [5000,1000] if task['tag'] in ('a80_80_80','a100_100_100') else [5000])]:
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--root',str(root),'--task',a.task,'--attempt',str(attempt),'--mode',mode,'--count',str(count)]
        subprocess.run(cmd,check=True)
    r=read(attempt/'search/RUN_COMPLETE.json');evaluations=[read(x) for x in attempt.glob('evaluation_*/EVALUATION.json')]
    marker=dict(identity=identity,task=task,attempt=str(attempt),completed=True,worker_seconds=time.monotonic()-start,search_seconds=r['optimisation_seconds'],
      evaluation_seconds=sum(x['evaluation_seconds'] for x in evaluations),peak_memory_mib=max([r['peak_memory_mib']]+[x['peak_memory_mib'] for x in evaluations]),
      files={str(x):sha(x) for x in attempt.rglob('*') if x.is_file()},finished_utc=now())
    freeze(td/'DONE.json',marker);print('[TASK COMPLETE]',task['tag'],task['entry']['instance_id'],task['seed'],marker['worker_seconds'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--task',required=True);ap.add_argument('--attempt');ap.add_argument('--mode',default='task',choices=['task','search','evaluate']);ap.add_argument('--count',type=int,default=0);main(ap.parse_args())
