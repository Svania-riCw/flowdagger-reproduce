import sys,json,os,time,fcntl,threading,traceback,subprocess,concurrent.futures
from pathlib import Path
import numpy as np
from parallel_rounds import ROOT,atomic,read,sha
from compare_protocols import service_provenance

out=ROOT/'artifacts/preserve_prefix_old50_fixed_20261123'
out.mkdir(parents=True,exist_ok=True)
old=ROOT/'artifacts/migration_sealab3_20261122/protocol_crossover_fresh_compile'
ref={(r['seed'],r['method']):r for r in map(json.loads,(old/'results.jsonl').read_text().splitlines()) if r['protocol']=='fixed' and r.get('completed_without_error')}
heads={s:str(ROOT/f'artifacts/controls_20261121/heads/expert_preserve_prefix_s{s}.pkl') for s in (42,43,44)}
seeds=list(range(200025,200075))
lock=threading.RLock(); active={}; rows={}; phase='starting'; services={}; failure=threading.Event()
file=out/'results.jsonl'
if file.exists(): rows.update({r['id']:r for r in map(json.loads,file.read_text().splitlines())})

def update():
 with lock:
  valid=[r for r in rows.values() if r.get('completed_without_error')]
  groups={str(s):{'completed':sum(r['head_seed']==s for r in valid),'successes':sum(r['success'] for r in valid if r['head_seed']==s)} for s in heads}
  atomic(out/'status.json',dict(stage=phase,updated_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),completed=len(valid),planned=150,groups=groups,active=dict(active),errors=[r['id'] for r in rows.values() if not r.get('completed_without_error')]))
  idx={(r['seed'],r['head_seed']):r for r in valid}
  paired=[e for e in seeds if all((e,s) in idx for s in heads)]
  analysis={'groups':groups,'paired_scenes':len(paired),'comparisons':{},'initial_checks_passed':len(valid),'planned':150,'stage':phase}
  for method in ('frozen','flowdagger'):
   if paired:
    delta=np.array([np.mean([idx[e,s]['success'] for s in heads])-int(ref[e,method]['success']) for e in paired]);rng=np.random.default_rng(20261123);boots=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)
    analysis['comparisons'][method]={'mean_difference':float(delta.mean()),'scene_bootstrap_95':np.quantile(boots,[.025,.975]).tolist()}
  atomic(out/'analysis.json',analysis)
  lines=['# 保留前缀训练头：旧50场景、新协议评测','',f'状态：{phase}，完成 {len(valid)}/150 条；北京时间 '+time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))+'。','','相同旧场景（200025–200074）、prompt、策略噪声 seed 42，新固定编译协议；保留前缀三个训练种子各测50次，自主评测，不在测试时介入。初始观测、图像、prompt及物理状态与既有新协议基线逐条核对。','','| 策略 | 成功/完成 |','|---|---:|']
  for s,g in groups.items():lines.append(f'| 保留前缀训练 seed {s} | {g["successes"]}/{g["completed"]} |')
  for m in ('frozen','flowdagger'):lines.append(f'| 既有新协议 {m} | {sum(ref[e,m]["success"] for e in seeds)}/50 |')
  lines+=['','三头与对照差值按场景配对，并按场景 bootstrap；同一场景的三个头不视作独立场景。未完成50场景前仅为阶段性数字。']
  for method,v in analysis['comparisons'].items():lines.append(f'\n对 {method}：{v["mean_difference"]*100:+.1f} 个百分点，95%区间 [{v["scene_bootstrap_95"][0]*100:+.1f}, {v["scene_bootstrap_95"][1]*100:+.1f}]，配对 {len(paired)} 场景。')
  (out/'REPORT.md').write_text('\n'.join(lines)+'\n')

def task(g,e,s):
 ident=f'preserve_s{s}_e{e}'
 if rows.get(ident,{}).get('completed_without_error'):return
 with lock:active[str(g)]={'id':ident,'start_utc':time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())};update()
 dest=out/'episodes'/ident
 try:
  if service_provenance(services[g]['socket'],False)['process']!=services[g]['process']:raise RuntimeError('model service changed')
  if sha(heads[s])!=plan['heads'][str(s)]['sha256']:raise RuntimeError('head changed')
  if not (dest/'metadata.json').exists():
   env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(g));cmd=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',services[g]['socket'],'--seed',str(e),'--policy-seed','42','--max-time','500','--audit','--output',str(dest),'--latent',heads[s]]
   with (out/'logs'/f'{ident}.log').open('a') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  m=read(dest/'metadata.json')
  if not m.get('completed_without_error') or (m['seed'],m['policy_seed'],m['latent_checkpoint'],m['instruction'])!=(e,42,heads[s],plan['prompt']):raise RuntimeError('rollout metadata mismatch')
  with (dest/'audit.jsonl').open() as stream:first=json.loads(next(stream));physics=json.loads(next(stream))
  initial={k:first[k] for k in ['obs_state_sha256','images_sha256','prompt_sha256']};initial['physics']=physics
  if initial!=ref[e,'frozen']['initial'] or initial!=ref[e,'flowdagger']['initial']:raise RuntimeError('initial state differs from reference')
  r=dict(id=ident,seed=e,head_seed=s,gpu=g,success=m['success'],steps=m['steps'],output=str(dest),initial_verified=True,completed_without_error=True)
 except Exception:
  r=dict(id=ident,seed=e,head_seed=s,gpu=g,completed_without_error=False,error=traceback.format_exc());failure.set()
 with lock:
  rows[ident]=r;tmp=out/'results.jsonl.tmp';tmp.write_text(''.join(json.dumps(x)+'\n' for x in rows.values()));tmp.replace(file);active.pop(str(g),None);update()
 print('DONE',ident,r.get('success'),r['completed_without_error'],flush=True)

def lane(g):
 for i,e in enumerate(seeds):
  if i%8==g:
   for s in heads:
    if failure.is_set():return
    task(g,e,s)

def main():
 global phase,plan
 (out/'logs').mkdir(exist_ok=True)
 scheduler=(ROOT/'.parallel_scheduler.lock').open('a');fcntl.flock(scheduler,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if len(ref)!=100 or any((e,m) not in ref for e in seeds for m in ('frozen','flowdagger')):raise RuntimeError('reference incomplete')
 for g in range(8):
  sock=f'/tmp/fd_sealab3_20261122_fixed{g}.sock';service=service_provenance(sock)
  if service['process']['gpu']!=str(g) or service['ping']['physical_gpu']!=str(g) or '--xla_gpu_autotune_level=0' not in service['process']['xla_flags']:raise RuntimeError(f'wrong service {g}: {service}')
  services[g]=service
 cp=read(ROOT/'artifacts/controls_20261121/plan.json')
 plan=dict(seeds=seeds,heads={str(s):dict(path=p,sha256=sha(p)) for s,p in heads.items()},prompt=cp['prompt'],policy_seed=42,services=services,reference=str(old),reference_sha256=sha(old/'results.jsonl'))
 atomic(out/'plan.json',plan);phase='running';update()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lane,range(8)))
 phase='failed' if failure.is_set() else 'complete';update()
 if failure.is_set():raise RuntimeError('rollout or initial audit failed; inspect status and logs')

if __name__=='__main__':
 try:main()
 except Exception:
  phase='failed';atomic(out/'error.json',{'error':traceback.format_exc()});update();raise
