from s10_common import *
import copy,itertools,subprocess,shutil,platform
from dataclasses import asdict

def prepare(root,source):
    if (root/'PLAN.json').exists():
        p=read(root/'PLAN.json');verify(p['files']);print('[PREPARE] verified frozen plan; generation skipped',flush=True);return
    diag=source/'transformer_ppo_runs/diagnostics';conf=diag/'ccp_confidence_grid_shared_sl_phase2_v1'
    cp=read(conf/'PLAN.json');complete=read(conf/'COMPLETE.json');main=Path(cp['parent'])
    require(complete['completed'] and complete['variants']==27,'Confidence study incomplete')
    require(cp['search_seeds']==SEEDS,'Seed protocol changed')
    require((cp['settings']['population'],cp['settings']['budget'],cp['settings']['scenario_count'])==(250,5000,100),'Search settings changed')
    files={};pin=lambda p:files.update({str(Path(p).resolve()):sha(p)})
    pin(conf/'PLAN.json');pin(conf/'COMPLETE.json')
    # Compare copied implementation to the original confidence commit, without checkout.
    core=['component_screen_b20_v1/learning.py','component_screen_b20_v1/controller.py',
          'joint_icm_multiscale_v1/shared.py','joint_icm_multiscale_terminal_v1/search.py',
          'component_joint_b5000_v1/search_b5000.py','sensitivity_phase2_v1/adapter.py',
          'formal_icm_s0_v1/src/baseline_uncertainty.py','formal_icm_s0_v1/src/support/transformer_ppo/episode.py',
          'formal_icm_s0_v1/src/support/transformer_ppo/instance_catalog.py']
    for name in core:
        old=subprocess.check_output(['git','-C',str(source.parent),'show','645bf58:expanda/'+name])
        require(hashlib.sha256(old).hexdigest()==sha(EXP/name),'Copied core differs from 645bf58: '+name)
    for p in EXP.rglob('*.py'):pin(p)
    models={};vectors={}
    for levels in itertools.product((50,80,100),repeat=3):
        tag='a'+'_'.join(map(str,levels));ix=conf/'variants'/tag/'VARIANT_COMPLETE.json';v=read(ix);pin(ix)
        folder=Path(v['model']);b=read(folder/'BUNDLE.json');pin(folder/'BUNDLE.json')
        require(b['feature_version']=='multiscale-shared-v1-evaluation-over-50000','Feature schema differs')
        require(len(b['checkpoints'])==1,'Expected single shared model')
        require({c:{k:b['selected']['gates'][c][k] for k in ('lambda','threshold_scaled','disabled')} for c in 'ICM'}==cp['fixed_gates'],'Frozen gates differ')
        for name,h in b['checkpoint_sha256'].items():require(sha(folder/name)==h,'Checkpoint hash differs');pin(folder/name)
        require(len(v['sources'])==18,'Original panel size differs')
        for s in v['sources']:
            r=read(s['run_path']);require(r['completed'] and r['model_bundle_sha256']==sha(folder/'BUNDLE.json'),'Historical bundle differs');pin(s['run_path'])
        models[tag]=dict(folder=str(folder),bundle_sha256=sha(folder/'BUNDLE.json'),selected=b['selected'],checkpoints=b['checkpoints'],checkpoint_sha256=b['checkpoint_sha256'])
        vectors[tag]=[x/100 for x in levels]
    evroot=source/'results/ev';ep=read(evroot/'PLAN.json');ec=read(evroot/'COMPLETE.json');pin(evroot/'PLAN.json');pin(evroot/'COMPLETE.json')
    require(ec['completed'],'EV not complete')
    eb=read(evroot/'shared_model/BUNDLE.json');pin(evroot/'shared_model/BUNDLE.json')
    require(eb['feature_version']==b['feature_version'] and len(eb['checkpoints'])==1,'EV architecture differs')
    for name,h in eb['checkpoint_sha256'].items():require(sha(evroot/'shared_model'/name)==h,'EV weight differs');pin(evroot/'shared_model'/name)
    for key in ('population','budget','scenario_count','progress_denominator','m_start_generation'):
        require(ep['settings'][key]==cp['settings'][key],'EV solver setting differs: '+key)
    require(ep['seeds']==SEEDS and ep['fixed_gates']==cp['fixed_gates'],'EV seeds/gates differ')
    for e in ep['entries']:
        for seed in SEEDS:
            path=evroot/'searches'/e['instance_id']/f'seed_{seed}'/'RUN_COMPLETE.json';r=read(path);pin(path)
            require(r['completed'] and r['model_bundle_sha256']==sha(evroot/'shared_model/BUNDLE.json'),'EV actual run bundle differs')
    require({c:{k:eb['selected']['gates'][c][k] for k in ('lambda','threshold_scaled','disabled')} for c in 'ICM'}==ep['fixed_gates'],'EV bundle gate settings differ')
    models['EV']=dict(folder=str(evroot/'shared_model'),bundle_sha256=sha(evroot/'shared_model/BUNDLE.json'),selected=eb['selected'],checkpoints=eb['checkpoints'],checkpoint_sha256=eb['checkpoint_sha256'])
    # This imports only the existing generator/evaluator, never a driver main().
    np,ev,hv,full,inv,io=eval_runtime();base=ev.base
    from transformer_ppo.instance_catalog import _batches,_find_path_seed,SCENARIOS
    require(tuple(SCENARIOS['S10'])==(50,1.0),'S10 definition differs')
    catpath=Path(cp['training_protocol']['source_catalog_default']);catalog=read(catpath);pin(catpath)
    require(canonical({k:v for k,v in catalog.items() if k!='catalog_digest'})==catalog['catalog_digest'],'Catalog digest differs')
    workbook=EXP/'formal_icm_s0_v1/assets/data/data_expanded.xlsx';pin(workbook)
    require(sha(workbook)==catalog['source_data_sha256'],'Network workbook differs')
    od=[tuple(x) for x in catalog['train_od_pool']]
    require(not set(od)&{tuple(x) for x in catalog['test_od_pool']},'OD overlap')
    base.BORDER_EVENT_DEFINITIONS=base.load_border_event_definitions(base.DEFAULT_BORDER_EVENT_DATA_FILE)
    nodes,regions,_,_,_,arcs,timetables,raw,*_=base.load_network_from_extended(str(workbook))
    tt,lookup=base.build_timetable_dict(timetables),base.build_arc_lookup(arcs)
    # Reproduce the six ORIGINAL cargo definitions before extending their seed rule.
    known=set();old_seeds=set();bases={}
    for old in cp['entries']:
        rel=old['release_time_definition'];cfg_index=int(old['configuration'][1:]);suffix=int(old['instance_id'][-3:])
        generated=[asdict(x) for x in _batches(raw,od,old['K'],old['deadline_window_alpha'],old['instance_seed'],'train',rel['maximum_h'],rel['step_h'])]
        require(canonical(generated)==canonical(old['batches']),'Original cargo generator no longer reproduces: '+old['instance_id'])
        pair=(old['instance_seed']-100*cfg_index,old['ccp100_seed']-cfg_index)
        require(suffix not in bases or bases[suffix]==pair,'Instance seed extension rule differs')
        bases[suffix]=pair;known.add(canonical(old['batches']));old_seeds.add(old['ccp100_seed'])
    # Read input manifests only; do not inspect test results or select by outcomes.
    for file in (main/'instances').glob('*.json'):
        obj=read(file)
        if 'batches' in obj:known.add(canonical(obj['batches']));old_seeds.add(obj['ccp100_seed'])
    sourcecfg=read(cp['sources'][0]['config_path']);pin(cp['sources'][0]['config_path'])
    entries=[];scenarios={};configs={};generated_files={}
    for suffix in (1,2):
        template=next(x for x in cp['entries'] if x['instance_id']==f'joint-confirm-S0-{suffix:03d}')
        seed=bases[suffix][0]+100*10;ccpseed=bases[suffix][1]+10;rel=template['release_time_definition']
        batches=_batches(raw,od,50,1.0,seed,'train',rel['maximum_h'],rel['step_h']);values=[asdict(x) for x in batches]
        require(canonical(values) not in known,'New instance duplicates existing cargo; no redraw');known.add(canonical(values))
        e={k:copy.deepcopy(template[k]) for k in ('schema_version','alpha_definition','release_time_definition','quantity_definition','od_pool')}
        name=f'joint-confirm-S10-{suffix:03d}'
        e.update(instance_id=name,configuration='S10',K=50,deadline_window_alpha=1.0,split='train',development_role='screen',instance_seed=seed,
          path_seed=_find_path_seed(seed+1000000,nodes,regions,arcs,batches,tt,lookup),algorithm_seed=SEEDS[0],ccp100_seed=ccpseed,oos5000_seed=None,
          source_data_sha256=sha(workbook),source_catalog_digest=catalog['catalog_digest'],batch_signature=canonical(values),batches=values)
        e['instance_digest']=canonical(e);freeze(root/'instances'/(name+'.json'),e);entries.append(e)
        er=io.evaluator(ev,root/'instances'/(name+'.json'),sourcecfg,workbook,.8)
        # Reserve new unit indices 1000,1001 in the original 381000000+10*i+j scheme.
        seeds={'optimization_100':ccpseed,'fresh_1000':381000000+10*(999+suffix)+1,'fresh_5000':381000000+10*(999+suffix)+2}
        require(len(set(seeds.values()))==3 and not set(seeds.values())&old_seeds,'Seed collision')
        scenarios[name]={}
        for tag,n in [('optimization_100',100),('fresh_1000',1000),('fresh_5000',5000)]:
            stem=root/'inputs'/name/tag
            if stem.with_suffix('.json').exists():sc=io.load_scenarios(np,ev,stem.with_suffix('.json'),stem.with_suffix('.npz'))
            else:
                er.scenarios(n,seeds[tag]);sc=base.ACTIVE_SCENARIO_SET;io.save_scenarios(np,ev,stem,sc)
            require(sc.size==n and sc.seed==seeds[tag],'Frozen sampler identity differs')
            scenarios[name][tag]=str(stem)
            for ext in ('.json','.npz'):pin(stem.with_suffix(ext));generated_files[str(stem.with_suffix(ext))]=sha(stem.with_suffix(ext))
        expected=base.build_expected_value_scenario_set(er.arcs,er.border,seed=0,border_event_definitions=base.BORDER_EVENT_DEFINITIONS,border_mean_source=er.uncertainty['border_mean_source'])
        require(ev.scenario_digest(expected)==ep['expected_scenario_digest'],'EV expectation inputs differ from original EV')
        stem=root/'inputs'/name/'expected_inputs';io.save_scenarios(np,ev,stem,expected);scenarios[name]['expected_inputs']=str(stem)
        for ext in ('.json','.npz'):pin(stem.with_suffix(ext))
        configs[name]=sourcecfg;pin(root/'instances'/(name+'.json'))
        print('[PREPARED]',name,'50 batches; frozen 100/1000/5000; no objective evaluations',flush=True)
    pin(Path(base.DEFAULT_BORDER_EVENT_DATA_FILE))
    for asset in (EXP/'formal_icm_s0_v1/assets').rglob('*'):
        if asset.is_file():pin(asset)
    require(shutil.disk_usage(root).free>20*1024**3,'Require at least 20 GiB free before raw-data export')
    plan=dict(protocol='s10-frozen-extension-v1',created_utc=now(),source=str(source),confidence_source=str(conf),main_source=str(main),ev_source=str(evroot),
      ev_settings=ep['settings'],source_commit=cp['commit'],delivery_commit=(EXP.parent/'CODE_COMMIT.txt').read_text().strip() if (EXP.parent/'CODE_COMMIT.txt').is_file() else 'not recorded',settings=cp['settings'],generations=sourcecfg['generations'],seeds=SEEDS,entries=entries,models=models,vectors=vectors,
      workbook=str(workbook),scenarios=scenarios,configs=configs,files=files,planned_searches=168,planned_5000_evaluations=162,planned_1000_evaluations=18,
      training_updates=0,checkpoint_reselection=False,instance_seed_bases=bases,oos_seed_rule='381000000+10*unit_index+j; new reserved units 1000,1001; j=1 for 1000, j=2 for 5000',
      environment=dict(python=platform.python_version(),numpy=np.__version__,cpu_count=os.cpu_count()))
    plan['sha256']=canonical(plan);freeze(root/'PLAN.json',plan)
    freeze(root/'INPUT_SHA256.json',generated_files)
