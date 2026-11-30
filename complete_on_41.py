"""Complete this package from existing 41 records. Copy only; never run experiments.

Can execute from stdin using --git-source REF: extracts only experiments_20261130
from that commit, then imports completed P90/CV per-run records. All outputs new.
"""
from pathlib import Path
import argparse,csv,hashlib,io,json,shutil,subprocess,sys,tarfile
from datetime import datetime,timezone

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def require(x,msg):
    if not x:raise ValueError(msg)
def run(args):
    exp=args.expanda.resolve();diag=exp/'transformer_ppo_runs/diagnostics'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    parent=args.out.resolve() if args.out else exp/('experiments_export_'+stamp)
    require(not parent.exists(),'Output exists; choose a new directory');parent.mkdir(parents=True)
    root=parent/'experiments_20261130'
    if args.git_source:
        repo=Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=exp,text=True).strip())
        data=subprocess.check_output(['git','archive',args.git_source,'experiments_20261130'],cwd=repo)
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            for m in tf.getmembers():require(not m.issym() and not m.islnk() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts,'Unsafe archive')
            selected=[m for m in tf.getmembers() if 'generated' not in Path(m.name).parts and Path(m.name).name not in ['AUDIT_DIFFERENCES.csv','AUDIT_REPORT.md']]
            tf.extractall(parent,members=selected)
    else:
        src=Path(__file__).resolve().parent
        require((src/'common/table_engine.py').exists(),'Must run from the extracted package or use --git-source')
        shutil.copytree(src,root,ignore=shutil.ignore_patterns('generated','__pycache__','inputs','AUDIT_DIFFERENCES.csv','AUDIT_REPORT.md'))
    sys.path.insert(0,str(root/'common'))
    import table_engine as t, audit, finalize
    sources=read(root/'COPY_SOURCES.json');pins={}
    def copy(src,dest):
        src=Path(src);require(src.is_file(),'Missing source '+str(src));require(src.stat().st_size<50_000_000,'Source too large '+str(src))
        dest=root/dest;dest.parent.mkdir(parents=True,exist_ok=True);require(not dest.exists(),'Destination exists '+str(dest))
        shutil.copy2(src,dest);h=sha(src);pins[str(src)]=h;sources[dest.relative_to(root).as_posix()]=dict(source=str(src),sha256=h)
    def save(path,obj):
        # Only replacing a protocol stub in the NEW copy, never any source result.
        (root/path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    a9=diag/'ccp_standard_nsga2_alpha09_v1';require(read(a9/'STATUS.json').get('completed') is True,'P90 union not complete')
    loc=read(a9/'RESULT_LOCATION.json');a9r=Path(loc['directory']);rep=read(a9r/'REPORT.json')
    require(rep.get('completed') is True and rep.get('alpha')==.9 and rep.get('new_runs')==81,'Wrong P90 report (must include standard NSGA-II)')
    for name in ['PER_RUN_HV.csv','INSTANCE_BOUNDS.json','REPORT.json']:
        src=a9r/name
        require(sha(src)==loc['files'][str(src)],'P90 report source changed: '+name)
        copy(src,'02_reeval_alpha09/results/raw/'+name)
    p90=t.load_hv(root/'02_reeval_alpha09/results/raw/PER_RUN_HV.csv',.9)
    require(sum(r['table']=='Table5' for r in p90)==756*3,'P90 main panel incomplete')
    # Reproduce exactly the original report's seeded hierarchical bootstrap.
    summary_path=a9r/'ALL_SCENARIO_SUMMARY.csv'
    require(sha(summary_path)==loc['files'][str(summary_path)],'P90 summary source changed')
    previous=t.rows(summary_path);seeds={};reference=[]
    for i,r in enumerate(previous):
        if not r['scenario_group'].startswith('fresh_'):continue
        key=t.identity(r['table'],r['network'],r['method'],r['reference_method'],int(r['evaluation_scenarios']),r['configuration'],r['reference_network'])
        seeds[t.canonical(key)]=490000000+i
        reference.append(dict(key,**{k:float(r[k]) if r[k] else None for k in ['mean_hv','mean_relative_percent','ci95_low','ci95_high','runtime_mean_s','runtime_sd_s']}))
    pins[str(a9r/'ALL_SCENARIO_SUMMARY.csv')]=sha(a9r/'ALL_SCENARIO_SUMMARY.csv')
    save('02_reeval_alpha09/code/protocol.json',dict(alpha=.9,raw_data_available=True,scenario_sizes=[100,1000,5000],quantile_ranks=[90,900,4500],
        bootstrap_seeds=seeds,bootstrap='50000; fixed configs, instances then paired seeds',source_report=str(a9r),source_report_sha256=sha(a9r/'REPORT.json')))
    save('02_reeval_alpha09/code/reference_summary.json',reference)
    cv=diag/'ccp_cv_s0_p80_stage2_v1';c=read(cv/'COMPLETE.json');require(c.get('completed') is True and c.get('study')=='cv' and c.get('variants')==9,'CV incomplete')
    cvr=Path(c['reports'])
    require(read(cvr/'REPORT.json').get('completed') is True,'Partial CV report')
    for name in ['PER_RUN.csv','HV_BOUNDS.json','REPORT.json']:
        src=cvr/name;require(sha(src)==c['report_files'][str(src)],'CV report source changed: '+name)
        copy(src,'05_cv_sensitivity/results/raw/'+name)
    if (cvr/'PER_PLAN.csv').stat().st_size<40_000_000:copy(cvr/'PER_PLAN.csv','05_cv_sensitivity/results/raw/PER_PLAN.csv')
    cvplan=read(cv/'PLAN.json');require(len(cvplan['variants'])==9,'CV settings differ')
    require(cvplan['sha256']==c['plan_sha256'],'CV report and plan differ')
    require(t.canonical({k:v for k,v in cvplan.items() if k!='sha256'})==cvplan['sha256'],'CV plan signature differs')
    pins[str(cv/'PLAN.json')]=sha(cv/'PLAN.json')
    save('05_cv_sensitivity/code/saved_config.json',{k:cvplan[k] for k in ['study','commit','parent','settings','fixed_gates','variants','scenario_sources']})
    save('05_cv_sensitivity/code/protocol.json',dict(alpha=.8,raw_data_available=True,scenario_sizes=[5000],source_report=str(cvr),
        source_plan=str(cv/'PLAN.json'),source_plan_sha256=sha(cv/'PLAN.json'),bootstrap_seeds=[389600000+i for i in range(9)]))
    save('05_cv_sensitivity/code/reference_cv.json',t.rows(cvr/'SUMMARY.csv'))
    pins[str(cvr/'SUMMARY.csv')]=sha(cvr/'SUMMARY.csv')
    save('COPY_SOURCES.json',sources)
    for name in ['01_main_alpha08','02_reeval_alpha09','04_network_expansion','05_cv_sensitivity','03_ablation']:t.run(root/name)
    audit.run(root)
    for file,h in pins.items():require(sha(file)==h,'Source modified during copy: '+file)
    save('SERVER_IMPORT.json',dict(completed=True,source_files=pins,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=exp,text=True).strip(),
        package_commit=subprocess.check_output(['git','rev-parse',args.git_source],cwd=exp,text=True).strip() if args.git_source else None,
        original_files_modified=False,new_searches=0,new_evaluations=0,new_training=0))
    note='\n\n## 41 补齐完成\n\n本包已从41导入完成的α=0.9和CV原始逐运行记录。五组结果已全部重新生成；完整性状态见PACKAGE_STATUS.json。没有执行搜索、训练或方案复评。\n'
    rp=root/'README.md';text=rp.read_text(encoding='utf-8')
    text=text.replace('本机数据状态','本包数据状态').replace('原始记录仅在41，补齐前不生成结果表','已从41导入逐运行数据并生成结果表').replace('P80已生成；P90等待41记录','P80、P90均已生成并核对与主表一致')
    rp.write_text(text+note,encoding='utf-8')
    finalize.finish(root,complete=True)
    print('\n下载这个文件即可：',root.with_suffix('.zip'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expanda',type=Path,default=Path('/home/lunet/cokt2/uncertainty-learning-components/expanda'))
    p.add_argument('--out',type=Path);p.add_argument('--git-source')
    a=p.parse_args()
    try:run(a)
    except Exception as e:
        print('[STOP] 未生成完整发布包：',type(e).__name__,str(e),file=sys.stderr);raise
