"""Train matched SFT/FlowDAGGER heads and evaluate them on paired scenes."""
import concurrent.futures,json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ENV=ROOT.parent/'RoboTwin/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python';RUN=ROOT/'robotwin_flowdagger/run_env.sh';MODEL=ROOT/'robotwin_flowdagger/model_server.py'
OUT=ROOT/'artifacts/sft_vs_flowdagger_20261124';OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
DATA=ROOT/'artifacts/strict_dual_buffer.npz';SFTDATA=ROOT/'artifacts/sft_strict_dual_buffer.npz';SEEDS=list(range(200025,200075));TRAIN=(42,43,44)
heads={}
def write_status(stage,**kw):
 d=dict(stage=stage,updated_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),**kw)
 if 'heads' in d:d['heads']={f'{k[0]}_s{k[1]}':v for k,v in d['heads'].items()}
 (OUT/'status.json').write_text(json.dumps(d,indent=2)+'\n')
def train_one(spec):
 method,seed=spec;name=f'{method}_s{seed}';out=OUT/'heads'/f'{name}.pkl';out.parent.mkdir(exist_ok=True)
 if method=='sft':cmd=[str(ENV),str(ROOT/'robotwin_flowdagger/train_sft.py'),'--dataset',str(SFTDATA),'--output',str(out),'--seed',str(seed),'--steps','2000']
 else:cmd=[str(ENV),str(ROOT/'robotwin_flowdagger/train_control_head.py'),'--dataset',str(DATA),'--output',str(out),'--seed',str(seed),'--mode','reset','--steps','2000']
 log=(OUT/'logs'/f'train_{name}.log').open('w');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(seed-42),XLA_PYTHON_CLIENT_MEM_FRACTION='.08',XLA_FLAGS='--xla_gpu_autotune_level=0')
 try:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 finally:log.close()
 return name
def rpc_ready(sock):
 from multiprocessing.connection import Client
 with Client(sock,family='AF_UNIX',authkey=b'local-flowdagger') as c:c.send({'op':'ping'});r=c.recv();return r
def evaluate(job):
 method,scene,train_seed,lane=job;name=f'{method}_s{train_seed}_e{scene}'
 head=OUT/'heads'/f'{method}_s{train_seed}.pkl';sock=f'/tmp/sft_fd_20261124_m{lane}.sock';dest=OUT/'episodes'/name;meta=dest/'metadata.json'
 if not meta.exists():
  cmd=['bash',str(RUN),'rollout','--socket',sock,'--seed',str(scene),'--policy-seed','42','--max-time','500','--audit','--output',str(dest)]
  cmd += ['--sft',str(head)] if method=='sft' else ['--latent',str(head)]
  env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(4+lane));log=(OUT/'logs'/f'{name}.log').open('w')
  try:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  finally:log.close()
 m=json.loads(meta.read_text());return dict(id=name,method=method,train_seed=train_seed,environment_seed=scene,success=bool(m['success']),completed_without_error=bool(m.get('completed_without_error')),output=str(dest))
def main():
 specs=[(m,s) for m in ('sft','flowdagger') for s in TRAIN]
 write_status('training',planned_training=len(specs),completed_training=0)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  fs=[pool.submit(train_one,x) for x in specs];done=[]
  for f in concurrent.futures.as_completed(fs):done.append(f.result());write_status('training',planned_training=6,completed_training=len(done),completed_heads=done)
 for m,s in specs:heads[(m,s)]=str(OUT/'heads'/f'{m}_s{s}.pkl')
 # Four model GPUs and four simulation GPUs; each service is fixed-protocol.
 procs=[];socks=[]
 for lane in range(4):
  sock=f'/tmp/sft_fd_20261124_m{lane}.sock';socks.append(sock)
  try:os.unlink(sock)
  except FileNotFoundError:pass
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane),XLA_FLAGS='--xla_gpu_autotune_level=0',XLA_PYTHON_CLIENT_MEM_FRACTION='.18')
  log=(OUT/'logs'/f'model{lane}.log').open('w');p=subprocess.Popen([str(ENV),str(MODEL),'--socket',sock,'--output',str(OUT)],env=env,stdout=log,stderr=subprocess.STDOUT);procs.append((p,log))
 for _ in range(120):
  if all(Path(s).exists() for s in socks):
   try:
    for s in socks:rpc_ready(s)
    break
   except Exception:pass
  time.sleep(1)
 else:raise RuntimeError('model services not ready')
 jobs=[]
 for mi,(m,s) in enumerate(specs):
  for ei,e in enumerate(SEEDS):jobs.append((m,e,s,ei%4))
 write_status('evaluation',planned_evaluation=len(jobs),completed_evaluation=0,heads=heads)
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(evaluate,j) for j in jobs]
  for f in concurrent.futures.as_completed(fs):
   rows.append(f.result());(OUT/'results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));write_status('evaluation',planned_evaluation=len(jobs),completed_evaluation=len(rows),heads=heads)
 for p,l in procs:p.terminate();l.close()
 groups={}
 for m,s in specs:
  z=[r for r in rows if r['method']==m and r['train_seed']==s];groups[f'{m}_s{s}']={'successes':sum(r['success'] for r in z),'completed':len(z)}
 result=dict(stage='complete',groups=groups,planned=len(jobs),completed=len(rows),updated_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()))
 (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');write_status('complete',**result)
if __name__=='__main__':
 try:main()
 except Exception:
  (OUT/'error.json').write_text(json.dumps({'error':traceback.format_exc()},indent=2)+'\n');write_status('failed');raise
