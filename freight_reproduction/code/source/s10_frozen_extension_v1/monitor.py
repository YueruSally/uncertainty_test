from s10_common import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--until-started',action='store_true');a=ap.parse_args()
last=None
while True:
    p=a.root/'STATUS.json'
    if p.exists():
        x=read(p);stage=x['stage']
        if stage!=last or not a.until_started:
            print(json.dumps(x,ensure_ascii=False,indent=2),flush=True);last=stage
        if not a.until_started or stage in ('stopped','complete','formal_search_and_reevaluation','reporting'):
            if (a.root/'SMOKE.json').exists():
                m=read(a.root/'SMOKE.json');print('冒烟实测：',json.dumps(dict(search_seconds=m['search_seconds'],evaluation_5000_seconds=m['evaluation_5000']['evaluation_seconds'],total_task_seconds=m['worker_seconds'],peak_memory_mib=m['peak_memory_mib']),ensure_ascii=False),flush=True)
            break
    if not a.until_started:break
    time.sleep(5)
