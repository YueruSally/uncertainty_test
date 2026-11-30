"""Manifest, limits and zip; no experiment execution."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile

def hashfile(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def finish(root,complete):
    root=Path(root);missing=[]
    required={'01_main_alpha08':['S0_S8_vs_standard.csv','S0_S8_vs_adapted.csv','S9_S11_vs_standard.csv','S9_S11_vs_adapted.csv'],
              '02_reeval_alpha09':['S0_S8_vs_standard.csv','S0_S8_vs_adapted.csv'],
              '03_ablation':['ABLATION_alpha08.csv','ABLATION_alpha09.csv'],
              '04_network_expansion':['NETWORK_SUMMARY_5000.csv','SEARCH_TIMES.csv'],
              '05_cv_sensitivity':['CV_SUMMARY.csv']}
    for name,files in required.items():
        for f in files:
            if not (root/name/'results/generated'/f).is_file():missing.append(name+'/results/generated/'+f)
    if complete and missing:raise ValueError('Missing requested results: '+str(missing))
    state=dict(complete=not missing,missing=missing,new_searches=0,new_training=0,new_objective_evaluations=0,
               new_hv_calculations=0,tables_regenerated_from_per_run_HV=True,confidence_grid_included=False)
    (root/'PACKAGE_STATUS.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    size=[]
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ['audit_inputs']):
        fs=[p for p in d.rglob('*') if p.is_file()];n=sum(p.stat().st_size for p in fs)
        if d.name[:2].isdigit() and n>100_000_000:raise ValueError('Experiment exceeds 100MB: '+str(d))
        size.append(dict(folder=d.name,files=len(fs),bytes=n,MB=n/1e6))
    with (root/'FOLDER_SIZES.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['folder','files','bytes','MB']);w.writeheader();w.writerows(size)
    fs=[p for p in root.rglob('*') if p.is_file()]
    for p in fs:
        if p.stat().st_size>50_000_000:raise ValueError('File exceeds 50MB: '+str(p))
        if any(s in p.relative_to(root).parts for s in ['tests','__pycache__','.ipynb_checkpoints']):raise ValueError('Excluded path: '+str(p))
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
    names=sorted({p.relative_to(root).as_posix() for p in fs}|{'FILE_LIST.txt','MANIFEST.csv'})
    (root/'FILE_LIST.txt').write_text('\n'.join(names)+'\n')
    sources=json.loads((root/'COPY_SOURCES.json').read_text());manifest=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.name=='MANIFEST.csv':continue
        rel=p.relative_to(root).as_posix();manifest.append(dict(path=rel,bytes=p.stat().st_size,sha256=hashfile(p),source=sources.get(rel,{}).get('source','Generated in this package; see code/protocol.json')))
    with (root/'MANIFEST.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','bytes','sha256','source']);w.writeheader();w.writerows(manifest)
    zip_path=root.with_suffix('.zip')
    if zip_path.exists():raise ValueError('Refuse to overwrite zip '+str(zip_path))
    with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,root.name+'/'+p.relative_to(root).as_posix())
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:raise ValueError('ZIP verification failed')
    h=hashfile(zip_path);zip_path.with_suffix('.zip.sha256').write_text(h+'  '+zip_path.name+'\n')
    print(json.dumps(dict(zip=str(zip_path),bytes=zip_path.stat().st_size,sha256=h,complete=not missing,missing=missing,folders=size),ensure_ascii=False),flush=True)
    return state
