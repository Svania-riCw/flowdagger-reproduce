"""Persisted queue: validate full-batch training, train mixed SFT, then eight-GPU evaluation."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from parallel_rounds import ROOT, MODEL_PYTHON, atomic

OUT = ROOT/'artifacts/pretrained_mixed_sft_20261124'
OUT.mkdir(parents=True,exist_ok=True)
OPENPI = ROOT.parent/'RoboTwin/XPolicyLab/policy/Pi_05/openpi'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))


def run(command,log,stage,env):
    atomic(OUT/'queue_status.json',dict(stage=stage,updated_beijing=now(),log=str(log),command=command))
    with log.open('a') as stream:
        stream.write('\nCOMMAND '+json.dumps(command)+'\n');stream.flush()
        proc = subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                text=log.read_text(errors='replace')
                steps=re.findall(r'Step (\d+):[^\n]*',text)
                atomic(OUT/'queue_status.json',dict(stage=stage,updated_beijing=now(),child_pid=proc.pid,
                    last_logged_step=int(steps[-1]) if steps else None,
                    target_steps=10000 if stage=='training' else (2 if stage=='smoke_training' else None),log=str(log)))
                time.sleep(20)
        except BaseException:
            proc.terminate()
            raise
        if proc.returncode:
            raise RuntimeError(f'{stage} exited {proc.returncode}; inspect {log}')


def main():
    env=dict(os.environ,PYTHONPATH=str(OPENPI),XLA_FLAGS='--xla_gpu_autotune_level=0',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',TOKENIZERS_PARALLELISM='false',TZ='Asia/Shanghai')
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Protect the shared policy/simulator scheduler for the entire training stage.
        with (ROOT/'.parallel_scheduler.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            usage=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            assert len(usage.splitlines())==8 and all(int(x)<1000 for x in usage.splitlines()), 'GPUs are occupied'
            trainer=[MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/train_pretrained_mixed_sft.py')]
            run(trainer+['--output',str(OUT/'smoke'),'--steps','2','--batch-size','64','--workers','4'],OUT/'smoke.log','smoke_training',env)
            assert (OUT/'smoke/checkpoints/1/_CHECKPOINT_METADATA').is_file()
            run(trainer+['--output',str(OUT/'train_seed42'),'--steps','10000','--batch-size','64','--workers','4'],OUT/'training.log','training',env)
        final=OUT/'train_seed42/checkpoints/9999'
        assert (final/'params').is_dir() and (final/'_CHECKPOINT_METADATA').is_file()
        run([MODEL_PYTHON,'-u',str(ROOT/'robotwin_flowdagger/evaluate_sft_checkpoint.py'),
             '--checkpoint',str(final),'--output',str(OUT/'eval_old50')],OUT/'evaluation.log','evaluation',env)
        atomic(OUT/'queue_status.json',dict(stage='complete',updated_beijing=now(),checkpoint=str(final),evaluation=str(OUT/'eval_old50/status.json')))

if __name__=='__main__':
    try:
        main()
    except Exception:
        atomic(OUT/'queue_status.json',dict(stage='failed',updated_beijing=now(),error=traceback.format_exc()))
        raise
