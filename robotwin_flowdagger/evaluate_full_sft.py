"""Eight GPU lanes: evaluate full SFT with physical-state audit and image-drift annotation."""
import concurrent.futures,fcntl,json,os,signal,subprocess,threading,time,traceback
from pathlib import Path
import numpy as np
from parallel_rounds import ROOT,atomic,read,wait_ready,sha
OUT=ROOT/'artifacts/full_sft_expert_20261124/eval_old50';OUT.mkdir(parents=True,exist_ok=True)
CKPT=ROOT/'artifacts/full_sft_expert_20261124/train_seed42/checkpoints/999';REFERENCE=ROOT/'artifacts/migration_sealab3_20261122/protocol_crossover_fresh_compile/results.jsonl';SEEDS=list(range(200025,200075))
refs={(r['seed'],r['method']):r for r in map(json.loads,REFERENCE.read_text().splitlines()) if r['protocol']=='fixed' and r.get('completed_without_error')};assert all((s,m) in refs for s in SEEDS for m in ('frozen','flowdagger'))
lock=threading.RLock();active={};rows={};phase='starting';services=[];results=OUT/'results.jsonl'
if results.exists():
 for r in map(json.loads,results.read_text().splitlines()):
  if r.get('completed_without_error') and r.get('seed') in SEEDS:rows[r['seed']]=r

def audit_initial(seed,episode):
 with (episode/'audit.jsonl').open() as f:first=json.loads(next(f));state=json.loads(next(f))
 cur={k:first[k] for k in ('obs_state_sha256','images_sha256','prompt_sha256')};cur.update({k:state[k] for k in ('block_poses','qpos','qvel','drive_pos','grippers')})
 ref=refs[seed,'frozen']['initial']; physical=all(cur[k]==ref['physics'][k] for k in ('block_poses','qpos','qvel','drive_pos','grippers'));state_ok=cur['obs_state_sha256']==ref['obs_state_sha256'] and cur['prompt_sha256']==ref['prompt_sha256'];image_drift=cur['images_sha256']!=ref['images_sha256']
 if not physical or not state_ok:raise RuntimeError(f'physical/state mismatch seed={seed}')
 return dict(initial_verified=True,image_render_drift=image_drift)

def status():
 with lock:
  good=list(rows.values());pairs={}
  for m in ('frozen','flowdagger'):
   if good:
    d=np.array([int(x['success'])-int(refs[x['seed'],m]['success']) for x in good]);rng=np.random.default_rng(20261124);ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1),[.025,.975]);pairs[m]={'n':len(d),'difference':float(d.mean()),'bootstrap95':ci.tolist(),'reference_successes_on_paired':sum(refs[x['seed'],m]['success'] for x in good)}
  atomic(OUT/'status.json',dict(stage=phase,updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800)),completed=len(good),planned=50,successes=sum(x['success'] for x in good),active=active,comparisons=pairs,errors=[]))
def lane(g):
 sock=f'/tmp/fd_full_sft_20261124_gpu{g}.sock';proc=log=None
 try:
  path=Path(sock)
  if path.exists():path.unlink()
  env=dict(os.environ,FLOWDAGGER_MODEL_GPU=str(g),FLOWDAGGER_SOCKET=sock,FLOWDAGGER_MODEL_PATH=str(CKPT),FLOWDAGGER_SERVER_LOG=str(OUT/f'service_{g}.log'));env.pop('XLA_FLAGS',None)
  log=(OUT/f'launch_{g}.log').open('a');proc=subprocess.Popen(['bash',str(ROOT/'robotwin_flowdagger/run_reproducible_server.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);services.append((proc,log));wait_ready(sock,1200)
  for seed in SEEDS[g::8]:
   if seed in rows:continue
   with lock:active[str(g)]={'seed':seed,'started_beijing':time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))};status()
   dest=OUT/'episodes'/str(seed)
   if dest.exists():
    import shutil;shutil.rmtree(dest)
   cmd=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',sock,'--seed',str(seed),'--policy-seed','42','--max-time','500','--audit','--output',str(dest)]
   with (OUT/f'episode_{seed}.log').open('w') as f:subprocess.run(cmd,env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(g)),stdout=f,stderr=subprocess.STDOUT,check=True)
   m=read(dest/'metadata.json');
   if not m.get('completed_without_error') or m['seed']!=seed or m['policy_seed']!=42 or m.get('latent_checkpoint') is not None:raise RuntimeError(f'metadata mismatch {seed}')
   audit=audit_initial(seed,dest);row=dict(seed=seed,gpu=g,success=m['success'],steps=m['steps'],output=str(dest),completed_without_error=True,**audit)
   with lock:rows[seed]=row;results.write_text(''.join(json.dumps(x)+'\n' for x in sorted(rows.values(),key=lambda x:x['seed'])));active.pop(str(g),None);status()
   print('DONE',seed,row['success'],row['image_render_drift'],flush=True)
 except Exception:
  with lock:active.pop(str(g),None);atomic(OUT/f'error_gpu{g}.json',{'gpu':g,'error':traceback.format_exc()});status()
  print(traceback.format_exc(),flush=True)
 finally:
  if proc is not None and proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
  if log is not None:log.close()
def main():
 global phase
 scheduler=(ROOT/'.parallel_scheduler.lock').open('a');fcntl.flock(scheduler,fcntl.LOCK_EX|fcntl.LOCK_NB);atomic(OUT/'plan.json',dict(checkpoint=str(CKPT),checkpoint_metadata_sha256=sha(CKPT/'_CHECKPOINT_METADATA'),reference=str(REFERENCE),reference_sha256=sha(REFERENCE),seeds=SEEDS,policy_seed=42,protocol='XLA autotune level 0; physical audit; image drift annotation',gpus=list(range(8))));phase='running';status()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lane,range(8)))
 phase='complete' if len(rows)==50 else 'partial';status()
if __name__=='__main__':main()
