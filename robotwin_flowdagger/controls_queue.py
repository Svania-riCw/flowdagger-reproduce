"""Execute predeclared fixed-protocol controls with eight exclusive GPU lanes."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import traceback

import numpy as np
from parallel_rounds import ROOT,MODEL_PYTHON,atomic,read,sha,wait_ready


class Controls:
    def __init__(self,output):
        self.output=Path(output).resolve();self.plan=read(self.output/'plan.json')
        revision=self.output/'queue_revision.json'
        if revision.exists():
            workers=read(revision).get('worker_override')
            if workers:
                if len(workers)!=8 or [w['gpu'] for w in workers]!=list(range(8)):
                    raise ValueError('Runtime worker override must cover GPU0–7 in order')
                self.plan['workers']=workers
        self.results={};file=self.output/'results.jsonl'
        if file.exists():self.results={r['id']:r for r in map(json.loads,file.read_text().splitlines()) if r}
        self.phase='initializing';self.active={};self.lock=threading.Lock();self.stop=threading.Event()

    def status(self):
        with self.lock:
            evaluations=[r for r in self.results.values() if r['kind']=='evaluation' and r.get('completed_without_error')]
            recoveries=[r for r in self.results.values() if r['kind']=='recovery' and r.get('completed_without_error')]
            atomic(self.output/'status.json',dict(stage=self.phase,hostname=socket.gethostname(),updated_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),
                evaluation_completed=len(evaluations),evaluation_planned=self.plan['total_nominal_evaluation_rollouts'],
                recovery_completed=len(recoveries),recovery_planned=128,
                completed_tasks=sum(r.get('completed_without_error',False) for r in self.results.values()),
                infrastructure_errors=[r['id'] for r in self.results.values() if not r.get('completed_without_error')],active=dict(self.active)))

    def heartbeat(self):
        while not self.stop.wait(30):self.status()

    def save(self,result):
        with self.lock:
            self.results[result['id']]=result
            temp=self.output/'results.jsonl.tmp';temp.write_text(''.join(json.dumps(r)+'\n' for r in self.results.values()));temp.replace(self.output/'results.jsonl')
            print('CONTROL_COMPLETE',json.dumps(result),flush=True)
        self.status()

    def command(self,job,command,extra_env=None):
        log=self.output/'logs'/(job['id']+'.log');log.parent.mkdir(exist_ok=True)
        environment=dict(os.environ)
        environment.update(FLOWDAGGER_ENV_GPU=str(job['lane']))
        if extra_env:environment.update(extra_env)
        with log.open('a') as stream:
            stream.write('\nCOMMAND '+json.dumps(command)+'\n');stream.flush()
            subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)

    def train(self,job):
        path=Path(job['head']['path'])
        if not path.exists() or not path.with_suffix('.json').exists():
            command=[MODEL_PYTHON,str(ROOT/'robotwin_flowdagger/train_control_head.py'),'--output',str(path),
                     '--seed',str(job['head']['seed']),'--mode',job['head']['mode'],'--steps','2000']
            for dataset in job['datasets']:command+=['--dataset',dataset]
            self.command(job,command,dict(CUDA_VISIBLE_DEVICES=str(job['lane']),XLA_PYTHON_CLIENT_MEM_FRACTION='.08',
                                        XLA_FLAGS=self.plan['compiler_protocol']))
        return dict(head=job['head']['name'],checkpoint=str(path),sha256=sha(path),training=read(path.with_suffix('.json')))

    def evaluation(self,job):
        output=self.output/'evaluation'/job['id'];meta=output/'metadata.json'
        if not meta.exists():
            command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',self.plan['workers'][job['lane']]['socket'],
                     '--seed',str(job['environment_seed']),'--policy-seed',str(job['policy_seed']),'--max-time','500','--audit','--output',str(output)]
            if job.get('checkpoint'):command+=['--latent',job['checkpoint']]
            self.command(job,command)
        metadata=read(meta)
        if not metadata.get('completed_without_error'):raise RuntimeError(f'Incomplete trial: {output}')
        if metadata['seed']!=job['environment_seed'] or metadata['policy_seed']!=job['policy_seed'] or metadata['instruction']!=self.plan['prompt']:
            raise RuntimeError('Evaluation input mismatch')
        if metadata.get('latent_checkpoint')!=job.get('checkpoint'):raise RuntimeError('Evaluation checkpoint mismatch')
        records=[]
        for line in (output/'audit.jsonl').read_text().splitlines():
            if '"kind": "final"' in line:records.append(json.loads(line))
        if len(records)!=1:raise RuntimeError('Missing final audit state')
        positions=np.asarray(records[0]['block_poses'])[:,:3]
        gaps=np.diff(positions[:,0]);yspread=float(np.max(positions[:,1])-np.min(positions[:,1]));zspread=float(np.max(positions[:,2])-np.min(positions[:,2]))
        geometry=bool(np.all(gaps>=.055) and np.all(gaps<=.12) and yspread<=.02 and zspread<=.02)
        return dict(success=metadata['success'],steps=metadata['steps'],sim_time_s=metadata['sim_time_s'],output=str(output),
                    final_geometric_audit=dict(x_gaps_m=gaps.tolist(),y_spread_m=yspread,z_spread_m=zspread,
                        tighter_geometry=geometry,official_and_tighter_geometry=bool(metadata['success'] and geometry),
                        note='Secondary geometric endpoint only; official outcome unchanged. No human label or sustained-stability test.'))

    def recovery(self,job):
        output=self.output/'recoveries'/job['id'];meta=output/'metadata.json'
        if not meta.exists():
            command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'recover','--source',job['source'],
                     '--intervene-time',str(job['intervene_time']),'--expert-variant',job['expert_variant'],'--output',str(output)]
            self.command(job,command)
        metadata=read(meta)
        error=metadata.get('error','')
        # RoboTwin choose_grasp_pose can return (None,None) when no grasp is
        # feasible. Its Action constructor then asserts. Keep this attempted
        # recovery as an explicit expert planning failure, not an infra outage.
        no_grasp=bool(error and not metadata['success'] and
            'in grasp_actor' in error and 'target_pose=pre_grasp_pose' in error and
            error.rstrip().endswith('AssertionError: target_pose cannot be None for move action.'))
        if error and not no_grasp:raise RuntimeError(error)
        if metadata.get('expert_variant')!=job['expert_variant']:raise RuntimeError('Expert variant mismatch')
        # A scripted planning/task failure is a valid experimental outcome.
        if metadata['state_restore_error']>=1e-5:raise RuntimeError('Restore mismatch')
        if metadata['success'] and metadata['samples']>=50 and not (output/'trajectory.hdf5').exists():
            self.command(job,[MODEL_PYTHON,str(ROOT/'robotwin_flowdagger/export_recovery.py'),str(output)])
        return dict(success=metadata['success'],samples=metadata['samples'],physics_steps=metadata['physics_steps'],
            actual_takeover_s=metadata['selected']['time_s'],restoration_error=metadata['state_restore_error'],
            preserved_prefix=metadata.get('preserved_prefix',0),block_displacement_m=metadata.get('block_displacement_m'),output=str(output),
            expert_failure_reason='no_feasible_grasp_pose' if no_grasp else None,
            recorded_expert_exception=error if no_grasp else None)

    def invert(self,job):
        output=Path(job['dataset'])
        if not output.exists():
            command=[MODEL_PYTHON,str(ROOT/'robotwin_flowdagger/prepare_targets.py'),'--output',str(output),
                     '--socket',self.plan['workers'][job['lane']]['socket'],'--cache-dir',str(self.output/'target_cache')]
            for source in job.get('recoveries',[]):command+=['--recovery',source]
            for source in job.get('autonomous',[]):command+=['--autonomous',source]
            self.command(job,command)
        with np.load(output) as data:counts={str(k):int(np.sum(data['buffers']==k)) for k in np.unique(data['buffers'])}
        return dict(dataset=str(output),buffer_counts=counts,sha256=sha(output))

    def task(self,job):
        previous=self.results.get(job['id'])
        if previous and previous.get('completed_without_error'):return previous
        with self.lock:self.active[str(job['lane'])]=dict(id=job['id'],kind=job['kind'],started_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()))
        self.status();start=time.monotonic()
        try:
            value=getattr(self,job['kind'])(job)
            result=dict({**job,**value},completed_without_error=True,elapsed_s=round(time.monotonic()-start,3))
        except BaseException:
            result=dict(**job,completed_without_error=False,error=traceback.format_exc(),elapsed_s=round(time.monotonic()-start,3))
        self.save(result)
        with self.lock:self.active.pop(str(job['lane']),None)
        return result

    def lane(self,jobs):
        for job in jobs:self.task(job)

    def stage(self,name,jobs):
        self.phase=name;atomic(self.output/(name+'_jobs.json'),jobs);self.status()
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            futures=[pool.submit(self.lane,[j for j in jobs if j['lane']==lane]) for lane in range(8)]
            for future in concurrent.futures.as_completed(futures):future.result()
        errors=[j['id'] for j in jobs if not self.results[j['id']].get('completed_without_error')]
        self.report()
        if errors:raise RuntimeError(f'Infrastructure failures excluded from task outcomes: {errors}')

    def eval_jobs(self,heads,baseline=False):
        jobs=[]
        for i,seed in enumerate(self.plan['evaluation_environment_seeds']):
            if baseline:
                for noise in self.plan['baseline_noise_seeds']:
                    jobs.append(dict(id=f'eval_base_n{noise}_e{seed}',kind='evaluation',lane=i%8,head='baseline',
                        checkpoint=None,environment_seed=seed,policy_seed=noise))
            for head in heads:
                path=Path(head['path'])
                if not path.exists():raise RuntimeError(f'Head not ready: {path}')
                jobs.append(dict(id=f'eval_{head["name"]}_e{seed}',kind='evaluation',lane=i%8,head=head['name'],
                    checkpoint=str(path),checkpoint_sha256=sha(path),environment_seed=seed,policy_seed=42))
        return jobs

    def recovery_jobs(self):
        jobs=[];rng=np.random.default_rng(20261121)
        for i,row in enumerate(self.plan['failure_sources']):
            steps=read(Path(row['source'])/'steps.json');maximum=steps[-1]['time_s']
            random_time=float(rng.uniform(0,maximum));late=min(row['first_failure']+10,maximum)
            for gate,time_value,variants in [('first_failure',row['first_failure'],['all','preserve_prefix']),
                                             ('failure_plus_10s',late,['preserve_prefix']),
                                             ('uniform_time_seed20261121',random_time,['preserve_prefix'])]:
                for variant in variants:
                    jobs.append(dict(id=f'recovery_{gate}_{variant}_e{row["seed"]}',kind='recovery',lane=i%8,
                        source=row['source'],environment_seed=row['seed'],expert_variant=variant,gate=gate,intervene_time=time_value))
        return jobs

    def expert_data(self):
        paired=[];jobs=[];recs=list(self.results.values())
        for i,row in enumerate(self.plan['failure_sources']):
            variants={r['expert_variant']:r for r in recs if r['kind']=='recovery' and r['environment_seed']==row['seed'] and r['gate']=='first_failure'}
            if len(variants)==2 and all(r.get('completed_without_error') and r['success'] and r['samples']>=50 for r in variants.values()):
                paired.append(row['seed'])
                for variant,r in variants.items():
                    jobs.append(dict(id=f'invert_{variant}_e{row["seed"]}',kind='invert',lane=i%8,
                        expert_variant=variant,environment_seed=row['seed'],recoveries=[r['output']],
                        dataset=str(self.output/'datasets'/f'{variant}_e{row["seed"]}.npz')))
        atomic(self.output/'matched_expert_episode_ids.json',paired)
        if not paired:raise RuntimeError('No common successful expert sources; cannot train a fair contrast')
        jobs.append(dict(id='invert_common_autonomous',kind='invert',lane=0,autonomous=self.plan['autonomous_buffer_sources'],
            dataset=str(self.output/'datasets/common_autonomous.npz')))
        self.stage('invert_common_success_expert_data',jobs)
        outputs={}
        for variant in ['all','preserve_prefix']:
            feature=[];target=[];buffer=[]
            paths=[self.output/'datasets'/f'{variant}_e{seed}.npz' for seed in paired]+[self.output/'datasets/common_autonomous.npz']
            for path in paths:
                with np.load(path) as data:
                    feature.append(data['features']);target.append(data['targets']);buffer.append(data['buffers'])
            path=self.output/'datasets'/f'matched_{variant}.npz'
            np.savez_compressed(path,features=np.concatenate(feature),targets=np.concatenate(target),buffers=np.concatenate(buffer))
            atomic(path.with_suffix('.manifest.json'),dict(matched_episode_ids=paired,sources=[str(p) for p in paths],
                   fixed_compiler_protocol=self.plan['compiler_protocol'],note='Both variants use the same successful episode IDs; failures reported separately.'))
            outputs[variant]=str(path)
        return outputs

    def report(self,complete=False):
        from analyze_controls import analyze
        return analyze(self.output,complete)

    def run(self):
        threading.Thread(target=self.heartbeat,daemon=True).start()
        try:
            if sha(self.plan['heads'][0]['path'])!=self.plan['original_head_sha256']:raise RuntimeError('Original checkpoint changed')
            for worker in self.plan['workers']:
                r=wait_ready(worker['socket'])
                if r.get('xla_flags')!=self.plan['compiler_protocol']:raise RuntimeError(f'Compiler mismatch: {r}')
            heads=[h for h in self.plan['heads'] if h['kind']=='fixed_data_training_schedule']
            self.stage('train_fixed_data_heads',[dict(id='train_'+h['name'],kind='train',lane=i,head=h,datasets=self.plan['fixed_datasets']) for i,h in enumerate(heads)])
            self.stage('evaluate_original_and_baseline_400',self.eval_jobs(self.plan['heads'][:1],baseline=True))
            self.stage('evaluate_training_schedule_heads_600',self.eval_jobs(heads))
            revision=self.output/'queue_revision.json'
            if revision.exists():
                revised=read(revision)
                crossover=revised.get('protocol_crossover_before_recovery')
                if crossover:
                    from compare_protocols import Comparison
                    self.phase='protocol_crossover_old50_200';self.status()
                    Comparison(crossover).run(scheduler_lock_held=True)
            self.stage('paired_expert_and_gate_recoveries_128',self.recovery_jobs())
            datasets=self.expert_data()
            heads=[h for h in self.plan['heads'] if h['kind']=='expert_variant_common_success_sources']
            self.stage('train_expert_heads',[dict(id='train_'+h['name'],kind='train',lane=i,head=h,datasets=[datasets[h['expert_variant']]]) for i,h in enumerate(heads)])
            self.stage('evaluate_expert_heads_600',self.eval_jobs(heads))
            if sum(r['kind']=='evaluation' and r.get('completed_without_error') for r in self.results.values())!=1600:raise RuntimeError('Evaluation count mismatch')
            self.report(complete=True);self.phase='complete';self.status()
            print('CONTROLS_COMPLETE',str(self.output/'REPORT.md'),flush=True)
        except BaseException:
            self.phase='failed';atomic(self.output/'error.json',dict(error=traceback.format_exc()));self.status();raise
        finally:self.stop.set()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    lock=(ROOT/'.parallel_scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    controls=Controls(args.output)
    paths=[ROOT/'robotwin_flowdagger'/n for n in ['controls_queue.py','analyze_controls.py','train_control_head.py','recovery_control.py','collect.py']]
    atomic(controls.output/'source_manifest.json',{str(p):sha(p) for p in paths})
    controls.run()


if __name__=='__main__':main()
