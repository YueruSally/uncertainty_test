"""Dispatch a recorded P80 ablation search task to the common frozen engine."""
import argparse,subprocess,sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
t=json.loads(a.task.read_text());assert t['method'] in ['ICM_RANDOM_RATE_CONTROLLED','ICM_SHARED_ZERO_THRESHOLD']
assert (root/'common/inputs/main_alpha08/DATASET.json').exists(),'First unpack 01 code/inputs.zip into common/inputs (no experiment required).'
subprocess.run([sys.executable,'-B',str(root/'common/search.py'),'--task',str(a.task),'--out',str(a.out)],check=True)
