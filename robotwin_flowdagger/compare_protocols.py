"""Revisit the original 50 scenes with matched legacy/fixed compiler services."""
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
import numpy as np
from parallel_rounds import ROOT,atomic,read,rpc,sha

PYENV='/2025233210/lmx/conda_envs/robotwin-eval/bin/python'


def now():return time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())


def service_provenance(socket, ping=True):
    found=[]
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():continue
        try:
            args=(directory/'cmdline').read_bytes().split(b'\0')
            if not any(arg.endswith(b'/model_server.py') for arg in args):continue
            if b'--socket' not in args:continue
            i=args.index(b'--socket')
            if args[i+1].decode()!=socket:continue
            env=dict(x.split('=',1) for x in (directory/'environ').read_bytes().decode().split('\0') if '=' in x)
            found.append(dict(pid=int(directory.name),start_ticks=(directory/'stat').read_text().split()[21],
                gpu=env.get('CUDA_VISIBLE_DEVICES'),xla_flags=env.get('XLA_FLAGS','')))
        except (OSError,ValueError,IndexError):continue
    if len(found)!=1:raise RuntimeError(f'Expected one original service process: {socket}, {found}')
    return dict(socket=socket,process=found[0],ping=rpc(socket,op='ping') if ping else None)


class Comparison:
    def __init__(self,output):
        self.out=Path(output).resolve();self.out.mkdir(parents=True,exist_ok=True)
        self.plan=read(self.out/'plan.json');self.lock=threading.RLock();self.active={};self.phase='waiting_for_controls';self.stop=threading.Event()
        file=self.out/'results.jsonl';self.rows={r['id']:r for r in map(json.loads,file.read_text().splitlines())} if file.exists() else {}

    def status(self):
        with self.lock:atomic(self.out/'status.json',dict(updated_utc=now(),stage=self.phase,completed=sum(r.get('completed_without_error',False) for r in self.rows.values()),planned=len(self.plan['jobs']),active=dict(self.active),errors=[r['id'] for r in self.rows.values() if not r.get('completed_without_error')]))

    def heartbeat(self):
        while not self.stop.wait(30):self.status()

    def analyze(self):
        rows=[r for r in self.rows.values() if r.get('completed_without_error')];index={(r['protocol'],r['seed'],r['method']):r for r in rows}
        result=dict(updated_utc=now(),stage=self.phase,completed=len(rows),planned=len(self.plan['jobs']),groups={},paired_effects={},errors=[r for r in self.rows.values() if not r.get('completed_without_error')],
                    historical_compiled_instances_preserved=self.plan.get('historical_compiled_instances_preserved',True),cohort=self.plan.get('cohort','original_live_compiled_instances'))
        for protocol in ['legacy','fixed']:
            for method in ['frozen','flowdagger']:
                group=[r for r in rows if r['protocol']==protocol and r['method']==method]
                result['groups'][protocol+'/'+method]=dict(completed=len(group),successes=sum(r['success'] for r in group))
        differences={name:[] for name in ['protocol_effect_frozen','protocol_effect_flowdagger','legacy_adaptation_effect','fixed_adaptation_effect','protocol_by_adaptation_interaction']}
        flips={m:dict(failed_to_success=0,success_to_failed=0,initial_checks_exact=True) for m in ['frozen','flowdagger']}
        historical_flips=[]
        for seed in self.plan['seeds']:
            for method in ['frozen','flowdagger']:
                old=index.get(('legacy',seed,method));new=index.get(('fixed',seed,method))
                if old and new:
                    exact=all(old['initial'][k]==new['initial'][k] for k in ['obs_state_sha256','images_sha256','prompt_sha256','physics'])
                    flips[method]['initial_checks_exact'] &= exact
                    if not exact:raise RuntimeError(f'Initial input mismatch: {seed}/{method}')
                    delta=int(new['success'])-int(old['success']);differences['protocol_effect_'+method].append(delta)
                    flips[method]['failed_to_success']+=delta==1;flips[method]['success_to_failed']+=delta==-1
                if old:
                    reference=self.plan['historical'][str(seed)][method]
                    if old['success']!=reference['success']:historical_flips.append(dict(seed=seed,method=method,historical=reference['success'],repeat=old['success']))
            for protocol in ['legacy','fixed']:
                b=index.get((protocol,seed,'frozen'));h=index.get((protocol,seed,'flowdagger'))
                if b and h:differences[protocol+'_adaptation_effect'].append(int(h['success'])-int(b['success']))
            cells=[index.get((protocol,seed,method)) for protocol in ['legacy','fixed'] for method in ['frozen','flowdagger']]
            if all(cells):
                lb,lh,fb,fh=cells;differences['protocol_by_adaptation_interaction'].append((int(fh['success'])-int(fb['success']))-(int(lh['success'])-int(lb['success'])))
        for name,values in differences.items():
            if not values:continue
            v=np.asarray(values);rng=np.random.default_rng(20261121);means=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1)
            result['paired_effects'][name]=dict(scenes=len(v),mean=float(v.mean()),scene_bootstrap_95=np.quantile(means,[.025,.975]).tolist())
        result.update(flips=flips,historical_outcome_flips=historical_flips)
        atomic(self.out/'analysis.json',result)
        fresh=self.plan.get('historical_compiled_instances_preserved') is False
        service_note=('本批旧/新协议均重新编译，原中断38条不合并；旧协议成败与历史单列比较。' if fresh else '旧协议沿用原存活服务，复测与历史结果单列核验。')
        lines=['# 相同旧场景上的新旧编译协议交叉对照','',f'状态：{self.phase}；完成{len(rows)}/200条；更新：{now()}。','',
          '**要验证什么：**旧50场景中，仅改变编译协议是否改变基线、适配头的表现，以及两种策略的差值。','',
          '**设计依据：**每个场景沿用其原模型GPU和仿真GPU；同原checkpoint、原最终头、prompt、noise42、1200动作/500秒。新协议和旧协议各测基线/适配，四条件配对。'+service_note,'',
          '| 协议 | 策略 | 成功/完成 |','|---|---|---:|']
        for key,r in result['groups'].items():lines.append(f'| {key.split("/")[0]} | {key.split("/")[1]} | {r["successes"]}/{r["completed"]} |')
        lines+=['','| 配对效应（左减右） | 完整场景 | 差/百分点 | 场景bootstrap95%区间/百分点 |','|---|---:|---:|---|']
        for key,r in result['paired_effects'].items():
            lo,hi=r['scene_bootstrap_95'];lines.append(f'| {key} | {r["scenes"]} | {r["mean"]*100:+.2f} | [{lo*100:+.2f},{hi*100:+.2f}] |')
        lines+=['','protocol_effect=固定协议减旧协议；adaptation_effect=适配减基线；interaction=新协议下适配收益减旧协议下适配收益。','',
          '**结论规则：**未完成全部50场景时不作最终结论。完成后按固定头与这50场景报告配对差和区间；区间包含0时不能声称方向明确。旧服务复测若与历史不同，必须先报告差异，不能静默替换旧结果。','',
          f'本批旧协议相对历史成败翻转数：{len(historical_flips)}。编译协议间逐样例翻转和初始输入核对见analysis.json。','',
          '**边界：**这是历史50场景的诊断，不是新泛化测试。旧协议仅代表'+('本批新编译的实例' if fresh else '保留的原编译实例')+'，不代表所有自动调优重编译结果；新旧两组初始观测和记录的物理状态需要逐组一致。记录源模型文件、服务PID/启动标识和GPU，以识别重启。']
        temp=self.out/'REPORT.md.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(self.out/'REPORT.md')
        if self.phase=='complete':
            summary=ROOT/'EXPERIMENT_SUMMARY.md';text=summary.read_text();marker='\n## 15. 相同旧场景上的协议交叉结果\n'
            from meeting_results import protocol_result
            if protocol_result(summary,self.out,result):return
            if marker in text:text=text.split(marker)[0]
            text+=marker+f'\n已完成200条四条件运行。详见[独立报告]({self.out}/REPORT.md)。\n\n'
            for key,r in result['paired_effects'].items():
                lo,hi=r['scene_bootstrap_95'];text+=f'- {key}：{r["mean"]*100:+.2f}个百分点，场景95%区间[{lo*100:+.2f},{hi*100:+.2f}]。\n'
            summary.write_text(text)

    def task(self,job):
        if self.rows.get(job['id'],{}).get('completed_without_error'):return
        out=self.out/'episodes'/job['id'];meta=out/'metadata.json'
        with self.lock:self.active[job['worker']]=dict(id=job['id'],started_utc=now());self.status()
        try:
            service=service_provenance(job['socket']);expected=self.plan['services'][job['socket']]
            if service['process']!=expected['process']:raise RuntimeError('Source model service restarted; compiler identity no longer matches plan')
            if not meta.exists():
                cmd=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',job['socket'],'--seed',str(job['seed']),'--policy-seed','42','--max-time','500','--audit','--output',str(out)]
                if job['method']=='flowdagger':cmd+=['--latent',self.plan['latent']]
                env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(job['simulation_gpu']))
                log=self.out/'logs'/(job['id']+'.log');log.parent.mkdir(exist_ok=True)
                with log.open('a') as stream:subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            m=read(meta)
            if not m.get('completed_without_error'):raise RuntimeError('Incomplete rollout')
            expected_latent=self.plan['latent'] if job['method']=='flowdagger' else None
            if (m['seed'],m['policy_seed'],m['latent_checkpoint'],m['instruction'])!=(job['seed'],42,expected_latent,self.plan['prompt']):raise RuntimeError('Input configuration mismatch')
            with (out/'audit.jsonl').open() as stream:first=json.loads(next(stream));physics=json.loads(next(stream))
            initial={k:first[k] for k in ['obs_state_sha256','images_sha256','prompt_sha256']};initial['physics']=physics
            r=dict(**job,completed_without_error=True,success=m['success'],steps=m['steps'],output=str(out),initial=initial,service=service)
        except Exception:r=dict(**job,completed_without_error=False,error=traceback.format_exc())
        with self.lock:
            self.rows[job['id']]=r;temp=self.out/'results.jsonl.tmp';temp.write_text(''.join(json.dumps(x)+'\n' for x in self.rows.values()));temp.replace(self.out/'results.jsonl')
            self.active.pop(job['worker'],None);self.status();self.analyze()
        print('PROTOCOL_TRIAL',job['id'],r.get('success'),r['completed_without_error'],flush=True)
        if not r['completed_without_error']:raise RuntimeError(r['error'])

    def lane(self,worker):
        for job in self.plan['jobs']:
            if job['worker']==worker:self.task(job)

    def run(self,scheduler_lock_held=False):
        threading.Thread(target=self.heartbeat,daemon=True).start();self.status();self.analyze()
        try:
            if not scheduler_lock_held:
                while True:
                    state=read(self.plan['wait_for_status'])
                    if state['stage']=='failed':raise RuntimeError('Preceding controls failed; fix before starting protocol comparison')
                    if state['stage']=='complete':break
                    time.sleep(30)
                lock=(ROOT/'.parallel_scheduler.lock').open('a');self.phase='waiting_for_scheduler_lock';self.status()
                fcntl.flock(lock,fcntl.LOCK_EX)
            else:
                # The parent Controls owns the global lock throughout this stage.
                probe=(ROOT/'.parallel_scheduler.lock').open('a')
                try:
                    fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:
                    fcntl.flock(probe,fcntl.LOCK_UN)
                    raise RuntimeError('Inline comparison requires an existing scheduler lock')
                finally:probe.close()
            if sha(self.plan['latent'])!=self.plan['latent_sha256']:raise RuntimeError('Latent checkpoint changed')
            self.phase='evaluating';self.status()
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                futures=[pool.submit(self.lane,w) for w in ['worker1','worker2','worker3']]
                for future in concurrent.futures.as_completed(futures):future.result()
            if sum(r.get('completed_without_error',False) for r in self.rows.values())!=200:raise RuntimeError('Incomplete comparison')
            self.phase='complete';self.status();self.analyze()
        except Exception:
            self.phase='failed';atomic(self.out/'error.json',dict(error=traceback.format_exc()));self.status();self.analyze();raise
        finally:self.stop.set()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args();Comparison(args.output).run()
