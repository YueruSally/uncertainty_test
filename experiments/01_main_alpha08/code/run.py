"""Explicit frozen replay only; default command displays help, never starts experiments."""
from pathlib import Path
import argparse, subprocess, sys, zipfile
exp=Path(__file__).resolve().parents[1];common=exp.parent/'common'
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['search','reevaluate','report']);p.add_argument('--out',type=Path);p.add_argument('--search-results',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
if a.check:subprocess.run([sys.executable,'-B',str(common/'reproduce.py'),'--check'],check=True);raise SystemExit
if not a.mode or not a.out:p.print_help();raise SystemExit
dest=common/'inputs'/'main_alpha08'
if not dest.exists():
    with zipfile.ZipFile(exp/'code/inputs.zip') as z:
        for x in z.infolist():
            if '..' in Path(x.filename).parts or Path(x.filename).is_absolute():raise ValueError('Unsafe archive path')
        z.extractall(common/'inputs')
cmd=[sys.executable,'-B',str(common/'reproduce.py'),'--dataset','main_alpha08','--mode',a.mode,'--out',str(a.out)]
if a.search_results:cmd+=['--search-results',str(a.search_results)]
subprocess.run(cmd,check=True)
