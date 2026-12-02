"""Eight-GPU paired RoboTwin evaluation of three upstream steering-policy seeds."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback

import numpy as np
from parallel_rounds import ROOT, MODEL_PYTHON, atomic, read, rpc, sha, wait_ready
from official_data_bridge import BASE
from analyze_prefix_sft import initial, paired, rows


def server(gpu, sock, output):
    robo = ROOT.parent / 'RoboTwin'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
        XLA_FLAGS='--xla_gpu_autotune_level=0', XLA_PYTHON_CLIENT_MEM_FRACTION='.45',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', WANDB_MODE='disabled',
        PYTHONPATH=f'{robo}:{robo}/XPolicyLab/policy/Pi_05/openpi/src', FLOWDAGGER_MODEL_PATH=str(BASE))
    env.pop('JAX_PLATFORMS', None)
    log = output.open('a')
    proc = subprocess.Popen([MODEL_PYTHON, '-u', str(ROOT / 'robotwin_flowdagger/official_model_server.py'),
        '--socket', sock, '--output', str(output.parent)], cwd=ROOT, env=env,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, log


def stop(proc, log):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(10)
    if log:
        log.close()


class Evaluation:
    def __init__(self, output):
        self.out = output
        self.eval = output / 'evaluation'
        self.eval.mkdir(exist_ok=True)
        self.plan = read(output / 'plan.json')
        self.lock = threading.RLock()
        self.active, self.errors, self.results = {}, {}, {}
        file = self.eval / 'results.jsonl'
        if file.exists():
            self.results = {r['id']: r for r in rows(file)}
        self.phase = 'running'
        historical = ROOT / 'artifacts/pretrained_mixed_sft_20261124'
        self.refs = {r['seed']: r for cohort in ('old50', 'new100')
            for r in rows(historical / f'eval_{cohort}/results.jsonl')}
        self.jobs = []
        for cohort, seeds in [('old50', range(200025,200075)), ('new100', range(300000,300100))]:
            for i, seed in enumerate(seeds):
                for training_seed in (42,43,44):
                    self.jobs.append(dict(id=f's{training_seed}_e{seed}', seed=seed,
                        training_seed=training_seed, cohort=cohort, gpu=i%8))

    def status(self):
        with self.lock:
            atomic(self.eval / 'status.json', dict(stage=self.phase,
                updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time()+28800)),
                completed=len(self.results), planned=450, successes=sum(r['success'] for r in self.results.values()),
                active=self.active, errors=self.errors,
                groups={f'{s}/{c}':dict(completed=len(v:=[r for r in self.results.values() if r['training_seed']==s and r['cohort']==c]),
                    successes=sum(r['success'] for r in v)) for s in (42,43,44) for c in ('old50','new100')}))

    def validate(self, job, dest, head):
        meta = read(dest / 'metadata.json')
        assert meta['completed_without_error'] and meta['seed'] == job['seed'] and meta['policy_seed'] == 42
        assert meta['instruction'] == self.plan['prompt'] and meta['latent_checkpoint'] == str(head)
        service = meta['model_service']
        assert service['official_bridge'] and service['model_checkpoint'] == str(BASE)
        assert service['xla_flags'] == '--xla_gpu_autotune_level=0'
        assert service['physical_gpu'] == meta['cuda_visible_devices'] == str(job['gpu'])
        expected_head = str((self.out/f'train_seed{job["training_seed"]}').resolve())
        assert service['official_checkpoint'] == expected_head
        row = dict(job, output=str(dest), success=meta['success'], steps=meta['steps'],
            completed_without_error=True, head_sha256=sha(head), model_service=service)
        actual, reference = initial(row), initial(self.refs[job['seed']])
        for key in ('physics','obs_state_sha256','prompt_sha256'):
            assert actual[key] == reference[key], f'Initial input mismatch {key}/{job["id"]}'
        row.update(initial=actual, initial_verified=True, initial_images_exact=actual==reference)
        return row

    def lane(self,gpu):
        jobs = [j for j in self.jobs if j['gpu']==gpu and j['id'] not in self.results]
        if not jobs:
            return
        sock = f'/tmp/fd_official_{sha(self.out/"plan.json")[:10]}_{gpu}.sock'
        assert not Path(sock).exists(), f'Socket exists: {sock}'
        proc, log = None, None
        try:
            proc, log = server(gpu,sock,self.eval/f'service_{gpu}.log')
            ping = wait_ready(sock)
            assert ping['official_bridge'] and ping['physical_gpu']==str(gpu)
            for job in jobs:
                with self.lock:
                    self.active[str(gpu)] = job
                    self.status()
                try:
                    head = (self.out/f'train_seed{job["training_seed"]}/official_head.pkl').resolve()
                    dest = self.eval/'episodes'/job['id']
                    if not (dest/'metadata.json').exists():
                        if dest.exists():
                            dest.rename(dest.with_name(dest.name+f'_incomplete_{time.time_ns()}'))
                        cmd=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',sock,
                            '--seed',str(job['seed']),'--policy-seed','42','--max-time','500','--audit',
                            '--latent',str(head),'--output',str(dest)]
                        with (self.eval/f'{job["id"]}.log').open('a') as stream:
                            subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(gpu)),
                                stdout=stream,stderr=subprocess.STDOUT,check=True)
                    row = self.validate(job,dest,head)
                    with self.lock:
                        self.results[job['id']] = row
                        tmp=self.eval/'results.jsonl.tmp'
                        tmp.write_text(''.join(json.dumps(r)+'\n' for r in self.results.values()))
                        tmp.replace(self.eval/'results.jsonl')
                        print('OFFICIAL_EVAL_DONE',job['id'],row['success'],flush=True)
                except Exception:
                    with self.lock:
                        self.errors[job['id']] = traceback.format_exc()
                finally:
                    with self.lock:
                        self.active.pop(str(gpu),None)
                        self.status()
        except Exception:
            with self.lock:
                self.errors[f'gpu{gpu}'] = traceback.format_exc()
        finally:
            stop(proc,log)
            if Path(sock).exists():
                Path(sock).unlink()
            self.status()

    def run(self):
        with (ROOT/'.parallel_scheduler.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.status()
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                list(pool.map(self.lane,range(8)))
            self.phase='complete' if len(self.results)==450 and not self.errors else 'partial'
            self.status()
            if self.phase!='complete':
                raise RuntimeError('Official head evaluation incomplete; inspect evaluation/status.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    Evaluation(args.output.resolve()).run()
