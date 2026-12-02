"""Run an immutable evaluation audit on eight isolated policy/simulator lanes."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import traceback

from parallel_rounds import ROOT, atomic, read, sha, wait_ready
from analyze_reproducibility import analyze


class Queue:
    def __init__(self, output):
        self.output=Path(output).resolve()
        self.plan=read(self.output/'plan.json')
        self.lock=threading.Lock()
        self.results={}
        result_file=self.output/'results.jsonl'
        if result_file.exists():
            self.results={r['id']:r for r in [json.loads(line) for line in result_file.read_text().splitlines() if line.strip()]}
        self.active={};self.phase='initializing';self.stop_heartbeat=threading.Event()

    def status(self):
        with self.lock:
            atomic(self.output/'status.json',dict(stage=self.phase,updated_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),
                completed=sum(r.get('completed_without_error',False) for r in self.results.values()),
                planned=self.plan['total_planned_episodes'],errors=sum(not r.get('completed_without_error',False) for r in self.results.values()),
                active=dict(self.active),by_stage={stage:sum(r.get('completed_without_error',False) and r['stage']==stage for r in self.results.values()) for stage in self.plan['counts']}))

    def heartbeat(self):
        while not self.stop_heartbeat.wait(30):self.status()

    def save_result(self,result):
        with self.lock:
            self.results[result['id']]=result
            temp=self.output/'results.jsonl.tmp'
            temp.write_text(''.join(json.dumps(r)+'\n' for r in self.results.values()))
            temp.replace(self.output/'results.jsonl')
            print('JOB_COMPLETE',json.dumps(result),flush=True)
        self.status()

    def run_job(self,job):
        if job['id'] in self.results and self.results[job['id']].get('completed_without_error'):
            return self.results[job['id']]
        worker=self.plan['workers'][job['lane']]
        directory=self.output/'episodes'/job['id'];directory.parent.mkdir(exist_ok=True)
        log=self.output/'logs'/(job['id']+'.log');log.parent.mkdir(exist_ok=True)
        with self.lock:self.active[worker['name']]=dict(job=job['id'],environment_seed=job['environment_seed'],method=job['method'],policy_seed=job['policy_seed'],started_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),log=str(log))
        self.status()
        start=time.monotonic();attempts=[]
        for attempt in range(2):
            meta=directory/'metadata.json'
            if meta.exists() and read(meta).get('completed_without_error') and (directory/'audit.jsonl').exists():
                data=read(meta)
                break
            if directory.exists():
                quarantine=self.output/'incomplete_attempts'/f'{job["id"]}_{time.time_ns()}'
                quarantine.parent.mkdir(exist_ok=True);directory.rename(quarantine)
                attempts.append(dict(quarantined=str(quarantine)))
            command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),job.get('mode','rollout'),
                     '--socket',worker['socket'],'--seed',str(job['environment_seed']),
                     '--policy-seed',str(job['policy_seed']),'--max-time','500','--audit','--output',str(directory)]
            if job['method']=='flowdagger':command+=['--latent',self.plan['latent_checkpoint']]
            if job.get('source'):command+=['--source',job['source']]
            env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(worker['simulation_gpu']))
            with log.open('a') as stream:
                stream.write('\nCOMMAND '+json.dumps(command)+'\n');stream.flush()
                process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
            if process.returncode==0 and meta.exists() and read(meta).get('completed_without_error'):
                data=read(meta);break
            attempts.append(dict(attempt=attempt+1,returncode=process.returncode,metadata=read(meta) if meta.exists() else None))
        else:
            result=dict(**job,completed_without_error=False,attempts=attempts,output=str(directory),log=str(log))
            self.save_result(result)
            with self.lock:self.active.pop(worker['name'],None)
            return result
        if data['seed']!=job['environment_seed'] or data['policy_seed']!=job['policy_seed'] or data['instruction']!=self.plan['prompt']:
            raise ValueError(f'Input mismatch: {job["id"]}')
        expected=self.plan['latent_checkpoint'] if job['method']=='flowdagger' else None
        if data.get('latent_checkpoint')!=expected:raise ValueError(f'Checkpoint mismatch: {job["id"]}')
        result=dict(**job,completed_without_error=True,success=data['success'],steps=data['steps'],
                    sim_time_s=data['sim_time_s'],elapsed_s=round(time.monotonic()-start,3),
                    output=str(directory),log=str(log),attempts=attempts,worker=worker,
                    latent_sha256=self.plan['latent_sha256'] if expected else None)
        self.save_result(result)
        with self.lock:self.active.pop(worker['name'],None)
        return result

    def run_lane(self,jobs):
        for job in jobs:
            if sha(self.plan['latent_checkpoint'])!=self.plan['latent_sha256']:raise RuntimeError('Frozen head changed during audit')
            self.run_job(job)

    def stage(self,name,jobs):
        self.phase=name;self.status()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(self.run_lane,[j for j in jobs if j['lane']==lane]) for lane in range(8)]
            for future in concurrent.futures.as_completed(futures):future.result()
        self.status()
        return analyze(self.output)

    def conditional_replays(self,summary):
        comparisons=read(self.output/'comparisons.json');jobs=[];selected=set()
        for row in comparisons:
            if row['stage'] not in ['repeat','cross_gpu'] or row['trajectory_exact']:continue
            key=(row['method'],row['environment_seed'])
            if key in selected:continue
            selected.add(key)
            reference=self.results[row['reference']];lane=reference['lane']
            jobs.append(dict(id=f'replay_{row["method"]}_e{row["environment_seed"]}_g{lane}',stage='action_replay',
                method=row['method'],environment_seed=row['environment_seed'],policy_seed=42,repeat=0,lane=lane,
                mode='replay',source=reference['output'],reference_job=reference['id']))
            if len(jobs)>=self.plan['conditional_action_replays_maximum']:break
        atomic(self.output/'conditional_replay_queue.json',jobs)
        if jobs:
            self.stage('action_replay',jobs)
            from analyze_reproducibility import Audits,compare
            audits=Audits();comparisons=[]
            for job in jobs:
                candidate=self.results.get(job['id'])
                if candidate and candidate.get('completed_without_error'):
                    comparisons.append(compare(self.results[job['reference_job']],candidate,audits))
            atomic(self.output/'action_replay_comparisons.json',comparisons)

    def run(self):
        heartbeat=threading.Thread(target=self.heartbeat,daemon=True);heartbeat.start()
        try:
            for worker in self.plan['workers']:
                wait_ready(worker['socket']);print('SERVICE_READY',json.dumps(worker),flush=True)
            for stage in ['repeat','cross_gpu','sampling','adapted_noise_control']:
                summary=self.stage(stage,[j for j in self.plan['jobs'] if j['stage']==stage])
            self.conditional_replays(summary)
            errors=[r['id'] for r in self.results.values() if not r.get('completed_without_error')]
            if errors:raise RuntimeError(f'Incomplete jobs, not counted as task failures: {errors}')
            expected={j['id'] for j in self.plan['jobs']}
            if not expected <= self.results.keys():raise RuntimeError('Some planned jobs are missing')
            summary=analyze(self.output,complete=True)
            self.phase='complete';self.status()
            print('AUDIT_COMPLETE',json.dumps(summary),flush=True)
        except BaseException:
            self.phase='failed';atomic(self.output/'error.json',dict(error=traceback.format_exc()));self.status();raise
        finally:
            self.stop_heartbeat.set()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    lock=(ROOT/'.parallel_scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=Queue(args.output)
    sources=[ROOT/'robotwin_flowdagger'/name for name in ['collect.py','model_server.py','reproducibility_queue.py','analyze_reproducibility.py']]
    sources+=[ROOT.parent/'RoboTwin/envs/_base_task.py',ROOT.parent/'RoboTwin/envs/blocks_ranking_rgb.py']
    atomic(q.output/'source_manifest.json',dict(files={str(p):sha(p) for p in sources},head_sha256=sha(q.plan['latent_checkpoint'])))
    q.run()


if __name__=='__main__':main()
