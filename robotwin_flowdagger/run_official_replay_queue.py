"""Queue official FlowDAgger fixed-data replay strictly after the EMA experiment."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback

from parallel_rounds import ROOT, MODEL_PYTHON, atomic, read, sha, wait_ready
from official_data_bridge import sources, prepare_episode, BASE
from evaluate_official_heads import server, stop

EMA=ROOT/'artifacts/mixed_sft_ema099_20261126'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    source=sources()
    source_file=out/'source_episodes.json'
    if source_file.exists():assert read(source_file)==source
    else:atomic(source_file,source)
    official=ROOT/'official/flowdagger_pi05'
    modules=['steering_policy.py','nets.py','buffer.py','train_utils.py','dagger_loop.py','flow_matching_inverter.py']
    bridge=['official_runtime.py','official_model_server.py','official_data_bridge.py',
        'train_official_replay.py','evaluate_official_heads.py','analyze_official_replay.py','run_official_replay_queue.py']
    plan=dict(protocol='official_fixed_replay_robotwin_v1',official_commit='3426f246510fd67a9e39c3c08bd5b02d586ad688',
        hostname=socket.gethostname(),predecessor=str(EMA/'queue_status.json'),
        base_checkpoint=str(BASE),prompt='Place the red, green, and blue blocks in a row from left to right.',
        source_episodes_sha256=sha(source_file),episodes=48,autonomous_success_episodes=16,
        rescued_success_episodes=29,failed_episodes=3,seeds=[42,43,44],updates_per_seed=4000,
        algorithm=dict(official_actor=True,official_buffer_routing=True,official_training_loop=True,
            continuous_adam=True,dual_buffer=1,dual_buffer_auto_frac=0.5,filter_failures=1,
            noise_basis_k=10,output_bound='tanh',action_magnitude=3.0,bottleneck256=True,
            hidden_dims=[256,256,256],learning_rate=1e-4,batch256=True,bc_steps_per_episode=100),
        data_adapter=dict(state_dim=14,cameras=3,query_frequency=50,
            prefix='complete saved autonomous chunks before takeover in finally-rescued episodes',
            expert='saved original29 all-rearrange corrections; nonoverlapping50 frames, tail padded',
            feature='official unmasked prefix-mean VLM feature + raw state',
            action_transform='existing task checkpoint transforms; official perstep FP K10 M5',
            initial_expert_seed_episodes=0,collection='fixed historic data, not fresh on-policy',
            boundary='exclude straddling autonomous chunk; no mixed synthetic action sequence'),
        evaluation=dict(episodes=450,old50=[200025,200074],new100=[300000,300099],policy_seed=42,
            official_success=True,no_expert=True,xla_flags='--xla_gpu_autotune_level=0'),
        official_sha256={n:sha(official/n) for n in modules},
        bridge_sha256={n:sha(ROOT/'robotwin_flowdagger'/n) for n in bridge},
        dependencies='isolated .runtime/official_deps; existing JAX0.5.3 runtime retained, TFP compatibility symbol export only')
    if (out/'plan.json').exists():assert read(out/'plan.json')==plan
    else:atomic(out/'plan.json',plan)
    snap=out/'source_snapshot';snap.mkdir(exist_ok=True)
    for directory,names,prefix in [(official,modules,'official_'),(ROOT/'robotwin_flowdagger',bridge,'bridge_')]:
        for name in names:
            p=snap/(prefix+name)
            if p.exists():assert sha(p)==sha(directory/name)
            else:p.write_bytes((directory/name).read_bytes())
    return plan


class Queue:
    def __init__(self,out):
        self.out=out;self.plan=read(out/'plan.json');self.children=[]

    def status(self,stage,**extra):
        atomic(self.out/'queue_status.json',dict(stage=stage,pid=os.getpid(),hostname=socket.gethostname(),
            updated_beijing=now(),predecessor=str(EMA/'queue_status.json'),**extra))

    def check(self):
        for key,root in [('official_sha256',ROOT/'official/flowdagger_pi05'),('bridge_sha256',ROOT/'robotwin_flowdagger')]:
            for name,digest in self.plan[key].items():assert sha(root/name)==digest,f'Source changed: {root/name}'

    def environment(self,gpu):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),XLA_FLAGS='--xla_gpu_autotune_level=0',
            XLA_PYTHON_CLIENT_PREALLOCATE='false',WANDB_MODE='disabled',TZ='Asia/Shanghai')
        env.pop('JAX_PLATFORMS',None)
        return env

    def analyze(self):
        subprocess.run([MODEL_PYTHON,str(ROOT/'robotwin_flowdagger/analyze_official_replay.py'),
            '--output',str(self.out)],cwd=ROOT,check=True)

    def command(self,cmd,log,gpu):
        with log.open('a') as stream:
            stream.write('\nCOMMAND '+json.dumps(cmd)+'\n');stream.flush()
            proc=subprocess.Popen(cmd,cwd=ROOT,env=self.environment(gpu),stdout=stream,
                stderr=subprocess.STDOUT,start_new_session=True)
            self.children.append(proc)
            code=proc.wait()
            if code:raise RuntimeError(f'Official task exited {code}; inspect {log}')

    def prepare_lane(self,gpu,records):
        sock=f'/tmp/fd_officialprep_{sha(self.out/"plan.json")[:10]}_{gpu}.sock'
        assert not Path(sock).exists(),sock
        proc,log=None,None
        try:
            proc,log=server(gpu,sock,self.out/f'prepare_gpu{gpu}.log')
            self.children.append(proc)
            ping=wait_ready(sock)
            assert ping['official_bridge'] and ping['physical_gpu']==str(gpu)
            result=[]
            for record in records:
                value=prepare_episode(record,self.out/'datasets',sock)
                print('OFFICIAL_DATA_READY',record['seed'],value['samples'],flush=True)
                result.append(value)
            return result
        finally:
            stop(proc,log)
            if Path(sock).exists():Path(sock).unlink()

    def run(self):
        with (self.out/'queue.lock').open('a') as own:
            fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.status('waiting_for_ema_completion');self.analyze()
            while True:
                status=read(EMA/'queue_status.json')
                if status['stage']=='complete':break
                if status['stage']=='failed':raise RuntimeError('Predecessor EMA queue failed; no overtaking')
                self.status('waiting_for_ema_completion',predecessor_stage=status['stage'],
                    predecessor_step=status.get('last_logged_step'))
                time.sleep(30)
            self.check()
            with (ROOT/'.parallel_scheduler.lock').open('a') as gpu_lock:
                fcntl.flock(gpu_lock,fcntl.LOCK_EX)
                usage=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'],text=True).splitlines()
                assert len(usage)==8 and all(int(x)<1000 for x in usage),'GPUs occupied'
                self.status('preparing_official_features_and_inversion_8gpu');self.analyze()
                records=read(self.out/'source_episodes.json')
                dataset_index=self.out/'dataset_index.json'
                if not dataset_index.exists():
                    with concurrent.futures.ThreadPoolExecutor(8) as pool:
                        tasks=[pool.submit(self.prepare_lane,g,records[g::8]) for g in range(8)]
                        results=[x for task in tasks for x in task.result()]
                    results.sort(key=lambda r:r['seed'])
                    assert len(results)==48
                    assert sum(r['rescued_prefix_samples'] for r in results)>0
                    atomic(dataset_index,results)
                    atomic(self.out/'buffer_provenance.json',dict(
                        intervention_chunks=sum(r['intervention_samples'] for r in results),
                        autonomous_chunks=sum(r['autonomous_samples'] for r in results),
                        rescued_prefix_chunks=sum(r['rescued_prefix_samples'] for r in results),
                        failed_episode_count=sum(not r['success'] for r in results)))
                if not (self.out/'smoke/summary.json').exists():
                    self.status('official_update_smoke');self.analyze()
                    self.command([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/train_official_replay.py'),
                        '--dataset',str(dataset_index),'--output',str(self.out/'smoke'),'--seed','42',
                        '--updates','5','--probe-only'],self.out/'smoke.log',0)
                self.status('official_training_seeds42_43_44');self.analyze()
                def train(seed):
                    dest=self.out/f'train_seed{seed}'
                    if (dest/'summary.json').exists():return
                    assert not dest.exists(),f'Partial training exists: {dest}'
                    self.command([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/train_official_replay.py'),
                        '--dataset',str(dataset_index),'--output',str(dest),'--seed',str(seed),
                        '--updates','4000'],self.out/f'train_seed{seed}.log',seed-42)
                with concurrent.futures.ThreadPoolExecutor(3) as pool:
                    list(pool.map(train,[42,43,44]))
            self.check()
            self.status('evaluating_450_episodes_8gpu');self.analyze()
            for attempt in range(2):
                try:
                    self.command([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/evaluate_official_heads.py'),
                        '--output',str(self.out)],self.out/'evaluation.log','0,1,2,3,4,5,6,7')
                    break
                except RuntimeError:
                    if attempt:raise
            self.status('complete');self.analyze()

    def stop_children(self):
        for proc in self.children:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    out=args.output.resolve();prepare(out)
    if not args.prepare_only:
        queue=Queue(out)
        def halt(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
        signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
        try:queue.run()
        except BaseException:
            queue.stop_children();queue.status('failed',error=traceback.format_exc());raise
