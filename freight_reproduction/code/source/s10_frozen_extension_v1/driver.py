from s10_common import *
import argparse,subprocess,fcntl,traceback,signal
from datetime import timedelta

def launch_task(root,task):
    td=root/'tasks'/task['tag']/task['entry']['instance_id']/str(task['seed']);td.mkdir(parents=True,exist_ok=True);freeze(td/'TASK.json',task)
    log=root/'logs'/f"{task['tag']}_{task['entry']['instance_id']}_{task['seed']}_{time.time_ns()}.log";handle=log.open('xb')
    cmd=[sys.executable,'-B','-u',str(HERE/'worker.py'),'--root',str(root),'--task',str(td/'TASK.json')]
    p=subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(process=p,handle=handle,task=task,dir=td,log=str(log),start=time.monotonic())

def run(root,source):
    root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True);(root/'sessions').mkdir(exist_ok=True)
    lock=(root/'.driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic();session=str(time.time_ns());running=[]
    def terminate(signum,frame):raise SystemExit('Driver received signal '+str(signum))
    signal.signal(signal.SIGTERM,terminate)
    def state(stage,**kw):
        x=dict(protocol='s10-frozen-extension-v1',stage=stage,completed=False,pid=os.getpid(),updated_utc=now(),training_updates=0,workers=2,**kw);write(root/'STATUS.json',x)
    state('preflight')
    try:
        subprocess.run([sys.executable,'-B','-u',str(HERE/'entry.py'),'prepare','--out',str(root),'--source',str(source)],check=True)
        plan=read(root/'PLAN.json')
        if (root/'COMPLETE.json').exists():
            require(read(root/'COMPLETE.json')['plan_sha256']==plan['sha256'],'Completion plan differs');write(root/'STATUS.json',dict(read(root/'COMPLETE.json'),stage='complete',pid=os.getpid(),updated_utc=now()));return
        tasks=[dict(tag=tag,entry=e,seed=s) for tag in ['a80_80_80']+[x for x in plan['vectors'] if x!='a80_80_80']+['EV'] for e in plan['entries'] for s in SEEDS]
        freeze(root/'TASKS.json',dict(tasks=tasks,searches=168,confidence_searches=162,EV_searches=6))
        def identity(task):return canonical(dict(plan=plan['sha256'],task=task))
        def marker(task):return done(root/'tasks'/task['tag']/task['entry']['instance_id']/str(task['seed']),identity(task))
        smoke=marker(tasks[0])
        if smoke is None:
            job=launch_task(root,tasks[0]);running=[job]
            while job['process'].poll() is None:
                state('smoke',done=0,total=168,failed=0,running=[dict(pid=job['process'].pid,log=job['log'],seconds=time.monotonic()-job['start'])]);time.sleep(5)
            job['handle'].close();running=[]
            if job['process'].returncode!=0:
                failure=dict(task=tasks[0],returncode=job['process'].returncode,log=job['log'],phase='smoke')
                write(root/'FAILED_TASKS.json',dict(failed=[failure],completed_tasks=0,total=168))
                raise RuntimeError('SMOKE FAILED; stopped before formal scheduling; log='+job['log'])
            smoke=marker(tasks[0]);require(smoke is not None,'Smoke missing sealed outputs')
        if not (root/'SMOKE.json').exists():
            x={k:v for k,v in smoke.items() if k!='files'};x['evaluation_5000']=read(Path(smoke['attempt'])/'evaluation_5000/EVALUATION.json');x['evaluation_1000']=read(Path(smoke['attempt'])/'evaluation_1000/EVALUATION.json');freeze(root/'SMOKE.json',x)
        print('[SMOKE PASS] search_seconds=',smoke['search_seconds'],'evaluation_5000_seconds=',read(Path(smoke['attempt'])/'evaluation_5000/EVALUATION.json')['evaluation_seconds'],'peak_MiB=',smoke['peak_memory_mib'],flush=True)
        complete=[];queue=[]
        for task in tasks:
            m=marker(task)
            if m:complete.append(m)
            else:queue.append(task)
        failed=[];eta=len(queue)*smoke['worker_seconds']/2
        state('formal_search_and_reevaluation',done=len(complete),total=168,failed=0,estimated_remaining_hours=eta/3600,estimated_finish_utc=(datetime.now(timezone.utc)+timedelta(seconds=eta)).isoformat(),eta_basis='Smoke complete-task time; two workers; excludes reporting')
        while queue or running:
            while queue and len(running)<2:running.append(launch_task(root,queue.pop(0)))
            alive=[]
            for job in running:
                rc=job['process'].poll()
                if rc is None:alive.append(job);continue
                job['handle'].close()
                if rc==0:
                    m=marker(job['task']);require(m is not None,'Successful process without completion seal');complete.append(m)
                else:
                    failure=dict(task=job['task'],returncode=rc,log=job['log'],failed_utc=now());failed.append(failure);freeze(job['dir']/f'FAILED_{time.time_ns()}.json',failure)
            running=alive
            avg=sum(x['worker_seconds'] for x in complete)/len(complete)
            remaining=(len(queue)+len(running))*avg/2
            state('formal_search_and_reevaluation',done=len(complete),total=168,failed=len(failed),pending=len(queue),
                running=[dict(tag=j['task']['tag'],instance=j['task']['entry']['instance_id'],seed=j['task']['seed'],pid=j['process'].pid,log=j['log'],seconds=time.monotonic()-j['start']) for j in running],
                estimated_remaining_hours=remaining/3600,estimated_finish_utc=(datetime.now(timezone.utc)+timedelta(seconds=remaining)).isoformat(),
                eta_basis='Mean completed search+reevaluation worker_seconds; two workers; report generation excluded',smoke_search_seconds=smoke['search_seconds'])
            write(root/'FAILED_TASKS.json',dict(failed=failed,completed_tasks=len(complete),total=168))
            if queue or running:time.sleep(10)
        require(not failed,'Formal tasks failed; see FAILED_TASKS.json; completed tasks will be skipped on resume')
        state('reporting',done=168,total=168,failed=0)
        subprocess.run([sys.executable,'-B','-u',str(HERE/'entry.py'),'report','--out',str(root),'--source',str(source)],check=True)
        elapsed=time.monotonic()-started;freeze(root/'sessions'/(session+'.json'),dict(elapsed_seconds=elapsed,finished_utc=now()))
        active=sum(read(x)['elapsed_seconds'] for x in (root/'sessions').glob('*.json'))
        result=dict(completed=True,plan_sha256=plan['sha256'],formal_searches=168,confidence_searches=162,EV_searches=6,training_updates=0,failed=0,
          active_driver_seconds=active,elapsed_since_preparation_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(plan['created_utc'])).total_seconds(),finished_utc=now(),reports=read(root/'LATEST_REPORT.json'))
        report_path=Path(result['reports']['directory'])/'report.md'
        with report_path.open('a') as f:f.write(f"\nActual active driver elapsed time across sessions: {active:.3f} s ({active/3600:.3f} h). Calendar elapsed since prepared inputs: {result['elapsed_since_preparation_seconds']:.3f} s. Smoke-based two-worker projection for all tasks (including sequential smoke): {smoke['worker_seconds']*(1+167/2):.3f} s; difference against active driver time: {active-smoke['worker_seconds']*(1+167/2):+.3f} s. This includes preflight/report overhead and any failed-attempt session time.\n")
        freeze(root/'COMPLETE.json',result);write(root/'STATUS.json',dict(result,stage='complete',pid=os.getpid(),updated_utc=now()));print('[S10 COMPLETE]',json.dumps(result),flush=True)
    except BaseException as exc:
        # A driver failure must not leave orphan tasks modifying this new experiment.
        for job in running:
            if job['process'].poll() is None:
                try:os.killpg(job['process'].pid,signal.SIGTERM)
                except ProcessLookupError:pass
            job['handle'].close()
        state('stopped',error=type(exc).__name__+': '+str(exc));freeze(root/'sessions'/(session+'.json'),dict(elapsed_seconds=time.monotonic()-started,error=repr(exc),finished_utc=now()));traceback.print_exc();raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--source',required=True,type=Path);a=ap.parse_args();run(a.out,a.source)
