"""Generate tables from saved per-run records. No experiments are run."""
from pathlib import Path
import argparse,sys
exp=Path(__file__).resolve().parent
sys.path.insert(0,str(exp.parent/'common'))
from table_engine import run
p=argparse.ArgumentParser();p.add_argument('--out',type=Path);a=p.parse_args()
run(exp,a.out)
