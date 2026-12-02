"""Recover the official-code evaluation queue without retraining saved heads."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

from parallel_rounds import ROOT, MODEL_PYTHON, read, atomic, sha


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))


def main(out):
    child=None
    def status(stage,**extra):
        atomic(out/'queue_status.json',dict(stage=stage,pid=os.getpid(),
            updated_beijing=now(),recovery='restore existing checkpoint4000; no retraining',**extra))
    def analyze():
        env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='')
        subprocess.run([MODEL_PYTHON,str(ROOT/'robotwin_flowdagger/analyze_official_replay.py'),
            '--output',str(out)],env=env,cwd=ROOT,check=True)
    def stop(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        with (out/'queue.lock').open('a') as own:
            fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
            heads={}
            for seed in (42,43,44):
                directory=out/f'train_seed{seed}';summary=read(directory/'summary.json')
                assert summary['updates']==4000 and summary['completed']
                assert sha(directory/'official_head.pkl')==summary['head_sha256']
                heads[str(seed)]=summary['head_sha256']
            plan=read(out/'plan.json')
            for name,digest in plan['official_sha256'].items():
                assert sha(ROOT/'official/flowdagger_pi05'/name)==digest
            atomic(out/'evaluation_recovery.json',dict(recovered_beijing=now(),heads_sha256=heads,
                reason='wrapper tried saving checkpoint4000 a second time after upstream already saved it',
                training_changes='none; restored already completed upstream checkpoints',
                runner_sha256=sha(__file__),original_plan_sha256=sha(out/'plan.json')))
            with (ROOT/'.parallel_scheduler.lock').open('a') as scheduler:
                status('waiting_for_8_free_gpus');analyze()
                while True:
                    usage=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                        '--format=csv,noheader,nounits'],text=True).splitlines()
                    free=len(usage)==8 and all(int(v)<1000 for v in usage)
                    acquired=False
                    if free:
                        try:
                            fcntl.flock(scheduler,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
                        except BlockingIOError:pass
                    if acquired:
                        # The evaluator owns this same scheduler lock. Hand it over
                        # immediately after checking that the shared scheduler is free.
                        fcntl.flock(scheduler,fcntl.LOCK_UN);break
                    status('waiting_for_8_free_gpus',gpu_memory_mib=[int(v) for v in usage])
                    time.sleep(30)
            env=dict(os.environ,TZ='Asia/Shanghai',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                XLA_PYTHON_CLIENT_PREALLOCATE='false')
            env.pop('JAX_PLATFORMS',None)
            status('evaluating_450_episodes_8gpu');analyze()
            with (out/'evaluation_recovery.log').open('a') as log:
                child=subprocess.Popen([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/evaluate_official_heads.py'),
                    '--output',str(out)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    path=out/'evaluation/status.json'
                    status('evaluating_450_episodes_8gpu',child_pid=child.pid,
                        evaluation=read(path) if path.exists() else {})
                    time.sleep(30)
                if child.returncode:raise RuntimeError(f'Evaluation exited {child.returncode}')
            status('complete');analyze()
    except BaseException:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
        status('failed',error=traceback.format_exc());analyze();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.output.resolve())
