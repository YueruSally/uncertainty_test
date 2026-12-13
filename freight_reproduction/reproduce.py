"""Reconstruct and check the archived freight study tables."""
import argparse, math, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from paper_results import build, c

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--reevaluate',action='store_true');args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False);engine=out/'engine';engine.mkdir();arch=c.DATA/'evaluation/archived';derived=arch
    for name in ('main_alpha08','network'):
        subprocess.run([sys.executable,'-B','code/reproduce.py','--dataset',name,'--mode','report','--out',str(engine/name)],cwd=ROOT/'engine',check=True)
    if args.reevaluate:
        derived=out/'evaluation';subprocess.run([sys.executable,'-B',str(ROOT/'code/frozen_evaluation.py'),str(derived)],check=True);c.check(c.read(derived/'COMPLETE.json')==c.read(arch/'COMPLETE.json'),'Reevaluation counts');c.check({p.name for p in arch.glob('*.csv')}=={p.name for p in derived.glob('*.csv')},'Evaluation panel list')
        for ref in sorted(arch.glob('*.csv')):
            a=c.rows(ref);b=c.rows(derived/ref.name);keys=('instance','decision') if ref.name!='coverage_counts.csv' else ('instance','seed','combination','front_row');c.verify(b,a,keys,[x for x in a[0] if x not in keys],ref.stem)
    tables=build(out,engine,derived);ref=ROOT/'results/tables';files=sorted(p.name for p in ref.glob('*.csv'));c.check(files and files==sorted(p.name for p in tables.glob('*.csv')),'Missing result table')
    for name in files:
        a=c.rows(ref/name);b=c.rows(tables/name);c.check(len(a)==len(b) and list(a[0])==list(b[0]),name+' layout')
        for i,(x,y) in enumerate(zip(a,b)):
            for field in x:
                if x[field]==y[field]:continue
                try:ok=c.close(x[field],y[field])
                except (ValueError,TypeError):ok=False
                c.check(ok,f'{name} row {i+1} {field}: {x[field]} versus {y[field]}')
    print('ALL TABLES VERIFIED',len(files),flush=True)
if __name__=='__main__':main()
