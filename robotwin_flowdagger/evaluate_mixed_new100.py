"""Evaluate the mixed SFT checkpoint on the pre-registered held-out 100 scenes."""
import argparse, concurrent.futures, json, os, signal, socket, subprocess, threading, time, traceback
from pathlib import Path
import numpy as np
from parallel_rounds import ROOT, atomic, read, wait_ready, sha

SEEDS=list(range(300000,300100)); PROMPT='Place the red, green, and blue blocks in a row from left to right.'
CONTROLS=ROOT/'artifacts/controls_20261121'; CONTROL_RESULTS=CONTROLS/'results.jsonl'
BASE=ROOT/'artifacts/pretrained_mixed_sft_20261124/train_seed42/checkpoints/9999'

class Eval:
 def __init__(self,checkpoint,out):
  self.checkpoint=Path(checkpoint).resolve();self.out=Path(out).resolve();self.out.mkdir(parents=True,exist_ok=True)
  rows=[json.loads(x) for x in CONTROL_RESULTS.read_text().splitlines() if x.strip()]
  valid=[r for r in rows if r.get('kind')=='evaluation' and r.get('completed_without_error')]
  self.references={};
  for head,noise in [('baseline',42),('baseline',43),('baseline',44),('original_latent048',42)]:
   self.references[head,noise]={r['environment_seed']:r for r in valid if r.get('head')==head and r.get('policy_seed')==noise}
   assert len(self.references[head,noise])==100,(head,noise,len(self.references[head,noise]))
  self.rows={};self.errors={};self.active={};self.lock=threading.RLock();self.phase='starting';self.services=[]
  plan=dict(checkpoint=str(self.checkpoint),checkpoint_metadata_sha256=sha(self.checkpoint/'_CHECKPOINT_METADATA'),
   control_results=str(CONTROL_RESULTS),control_results_sha256=sha(CONTROL_RESULTS),seeds=SEEDS,policy_seed=42,prompt=PROMPT,
   compiler_protocol='--xla_gpu_autotune_level=0',initial_audit='physics/state/prompt exact; image drift separately recorded')
  if (self.out/'plan.json').exists(): assert read(self.out/'plan.json')==plan,'evaluation plan changed'
  atomic(self.out/'plan.json',plan);self.result_file=self.out/'results.jsonl'
  if self.result_file.exists():
   for r in map(json.loads,self.result_file.read_text().splitlines()):
    if r.get('completed_without_error') and r.get('seed') in SEEDS:self.rows[r['seed']]=r
 def ref_initial(self,seed):
  ref=self.references['baseline',42][seed]['output']
  with Path(ref,'audit.jsonl').open() as stream:a=json.loads(next(stream));b=json.loads(next(stream))
  x={k:a[k] for k in ('obs_state_sha256','images_sha256','prompt_sha256')};x['physics']={k:b[k] for k in ('block_poses','qpos','qvel','drive_pos','grippers')};return x
 def audit(self,seed,dest):
  with (dest/'audit.jsonl').open() as f:a=json.loads(next(f));b=json.loads(next(f))
  x={k:a[k] for k in ('obs_state_sha256','images_sha256','prompt_sha256')};x['physics']={k:b[k] for k in ('block_poses','qpos','qvel','drive_pos','grippers')};ref=self.ref_initial(seed)
  assert x['physics']==ref['physics'],'physics mismatch';assert x['obs_state_sha256']==ref['obs_state_sha256'],'state mismatch';assert x['prompt_sha256']==ref['prompt_sha256'],'prompt mismatch'
  exact=x==ref
  return x,exact
 def summarize(self):
  with self.lock:
   good=sorted(self.rows.values(),key=lambda x:x['seed']); cohorts=[]
   refs={'baseline_n42':lambda s:self.references['baseline',42][s]['success'],'baseline_noise_avg':lambda s:np.mean([self.references['baseline',n][s]['success'] for n in (42,43,44)]),'original_latent048':lambda s:self.references['original_latent048',42][s]['success']}
   comps={}
   for name,fn in refs.items():
    if good:
     d=np.array([int(r['success'])-fn(r['seed']) for r in good]);rng=np.random.default_rng(20261125);boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1);comps[name]=dict(reference_success=float(np.mean([fn(r['seed']) for r in good])),difference=float(d.mean()),bootstrap95=np.quantile(boot,[.025,.975]).tolist())
   state=dict(stage=self.phase,updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800)),completed=len(good),planned=100,successes=sum(r['success'] for r in good),active=self.active,errors=self.errors,image_drift_seeds=[r['seed'] for r in good if not r['initial_images_exact']],comparisons=comps)
   atomic(self.out/'status.json',state)
   (self.out/'REPORT.md').write_text('# 混合 SFT：新100场景泛化评测\n\n'+json.dumps(state,ensure_ascii=False,indent=2)+'\n')
 def save(self):
  t=self.result_file.with_suffix('.tmp');t.write_text(''.join(json.dumps(r)+'\n' for r in sorted(self.rows.values(),key=lambda x:x['seed'])));t.replace(self.result_file)
 def lane(self,gpu):
  jobs=[s for s in SEEDS[gpu::8] if s not in self.rows];sock=f'/tmp/fd_mixed100_{sha(self.checkpoint/"_CHECKPOINT_METADATA")[:10]}_{gpu}.sock';proc=None;log=None
  if not jobs:return
  try:
   p=Path(sock)
   if p.exists():
    try:
     q=socket.socket(socket.AF_UNIX);q.connect(sock);q.close();raise RuntimeError('socket occupied '+sock)
    except ConnectionRefusedError:p.unlink()
   env=dict(os.environ,FLOWDAGGER_MODEL_GPU=str(gpu),FLOWDAGGER_SOCKET=sock,FLOWDAGGER_MODEL_PATH=str(self.checkpoint),FLOWDAGGER_SERVER_LOG=str(self.out/f'service_{gpu}.log'));env.pop('XLA_FLAGS',None)
   log=(self.out/f'launch_{gpu}.log').open('a');proc=subprocess.Popen(['bash',str(ROOT/'robotwin_flowdagger/run_reproducible_server.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);self.services.append((proc,log));ping=wait_ready(sock,1200);assert ping['physical_gpu']==str(gpu) and ping['xla_flags']=='--xla_gpu_autotune_level=0' and ping['model_checkpoint']==str(self.checkpoint)
   for seed in jobs:
    with self.lock:self.active[str(gpu)]={'seed':seed};self.summarize()
    try:
     dest=self.out/'episodes'/str(seed)
     if dest.exists(): dest.rename(dest.with_name(dest.name+f'_incomplete_{time.time_ns()}'))
     cmd=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',sock,'--seed',str(seed),'--policy-seed','42','--max-time','500','--audit','--output',str(dest)]
     with (self.out/f'episode_{seed}.log').open('w') as f:subprocess.run(cmd,env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(gpu)),stdout=f,stderr=subprocess.STDOUT,check=True)
     m=read(dest/'metadata.json');assert m['completed_without_error'] and m['seed']==seed and m['policy_seed']==42 and m['instruction']==PROMPT and m['latent_checkpoint'] is None and m['sft_checkpoint'] is None
     assert m['model_service']['model_checkpoint']==str(self.checkpoint) and m['model_service']['xla_flags']=='--xla_gpu_autotune_level=0' and m['model_service']['physical_gpu']==m['cuda_visible_devices']==str(gpu)
     x,exact=self.audit(seed,dest);row=dict(seed=seed,gpu=gpu,success=m['success'],steps=m['steps'],sim_time_s=m['sim_time_s'],output=str(dest),completed_without_error=True,initial_verified=True,initial_images_exact=exact,initial=x,model_service=m['model_service'])
     with self.lock:self.rows[seed]=row;self.save();print('DONE',seed,row['success'],flush=True)
    except Exception:
     with self.lock:self.errors[str(seed)]=traceback.format_exc();atomic(self.out/f'error_{seed}.json',{'seed':seed,'error':self.errors[str(seed)]})
    finally:
     with self.lock:self.active.pop(str(gpu),None);self.summarize()
  except Exception:
   with self.lock:self.errors[f'gpu{gpu}']=traceback.format_exc();self.summarize()
  finally:
   if proc is not None and proc.poll() is None:
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(15)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
   if log:log.close()
 def run(self):
  lock=(ROOT/'.parallel_scheduler.lock').open('a');import fcntl;fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);self.phase='running';self.summarize()
  with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(self.lane,range(8)))
  self.phase='complete' if len(self.rows)==100 and not self.errors else 'partial';self.summarize()
  if len(self.rows)!=100 or self.errors:raise RuntimeError('heldout evaluation incomplete; inspect status')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args();Eval(a.checkpoint,a.output).run()
