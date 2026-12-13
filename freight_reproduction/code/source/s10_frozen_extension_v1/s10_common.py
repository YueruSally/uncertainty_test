"""New-output-only utilities; no training imports or entry points."""
import os,sys,json,hashlib,csv,time
from pathlib import Path
from datetime import datetime,timezone
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent; EXP=HERE.parent
SEEDS=[993001,993002,993003]
OBJS=['cost','emission','makespan']
def require(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.writing')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def freeze(p,x):
    if Path(p).exists():require(read(p)==x,'Frozen file differs: '+str(p))
    else:write(p,x)
def csvout(p,rows):
    require(bool(rows),'Empty table: '+str(p))
    with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify(files):
    for path,h in files.items():require(sha(path)==h,'Input hash differs: '+path)
def eval_runtime():
    sys.path.insert(0,str(EXP/'sensitivity_phase2_v1'))
    from evaluation import runtime
    return runtime()
def search_runtime():
    sys.path.insert(0,str(EXP/'component_joint_b5000_v1'))
    import search_b5000 as p
    p.torch.set_num_threads(1)
    return p

def done(taskdir,identity):
    p=Path(taskdir)/'DONE.json'
    if not p.exists():return None
    x=read(p);require(x['identity']==identity,'Task identity mismatch')
    verify(x['files']);return x
