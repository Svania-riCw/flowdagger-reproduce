"""Resume-safe eight-lane evaluation; exact-image subset separated from render drift."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import traceback

import numpy as np
from parallel_rounds import ROOT, atomic, read, wait_ready, sha

REFERENCE = ROOT / 'artifacts/migration_sealab3_20261122/protocol_crossover_fresh_compile/results.jsonl'
SEEDS = list(range(200025, 200075))
PROMPT = 'Place the red, green, and blue blocks in a row from left to right.'

class Evaluation:
    def __init__(self, checkpoint, output):
        self.checkpoint, self.output = Path(checkpoint).resolve(), Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.ref = {(r['seed'], r['method']):r for r in map(json.loads, REFERENCE.read_text().splitlines())
                    if r['protocol'] == 'fixed' and r.get('completed_without_error')}
        assert all((s,m) in self.ref for s in SEEDS for m in ('frozen','flowdagger'))
        self.outcomes = {key: row['success'] for key, row in self.ref.items()}
        previous_sft = ROOT / 'artifacts/full_sft_expert_20261124/eval_old50'
        previous_audit = read(previous_sft / 'final_initial_audit.json')
        assert previous_audit['checked'] == previous_audit['exact_images_count'] == 50
        for row in map(json.loads, (previous_sft / 'results.jsonl').read_text().splitlines()):
            if row.get('completed_without_error'):
                self.outcomes[row['seed'], 'recovery_sft'] = row['success']
        assert all((seed, 'recovery_sft') in self.outcomes for seed in SEEDS)
        self.rows, self.errors, self.active = {}, {}, {}
        self.lock, self.phase = threading.RLock(), 'starting'
        self.socket_tag = sha(self.checkpoint / '_CHECKPOINT_METADATA')[:10]
        manifest = read(self.checkpoint.parent.parent / 'dataset_manifest.json')
        self.report_title = f'通用预训练π0.5 SFT：原始{manifest["original_episodes"]}条示范＋{manifest["intervention_episodes"]}条专家轨迹（{manifest.get("expert_variant", "legacy_all")}）'
        plan = dict(checkpoint=str(self.checkpoint), checkpoint_metadata_sha256=sha(self.checkpoint / '_CHECKPOINT_METADATA'),
                    reference=str(REFERENCE), reference_sha256=sha(REFERENCE), seeds=SEEDS, policy_seed=42,
                    previous_sft_results_sha256=sha(previous_sft / 'results.jsonl'),
                    prompt=PROMPT, xla_flags='--xla_gpu_autotune_level=0',
                    initial_audit='physical state and prompt required; image-exact and drift results reported separately',
                    train_config_sha256=sha(self.checkpoint.parent.parent / 'config.json'))
        previous = self.output / 'plan.json'
        if previous.exists():
            assert read(previous) == plan, 'Refusing to combine different evaluation plans'
        atomic(previous, plan)
        self.result_file = self.output / 'results.jsonl'
        if self.result_file.exists():
            for r in map(json.loads, self.result_file.read_text().splitlines()):
                if r.get('completed_without_error'):
                    self.rows[r['seed']] = r

    def validate(self, seed, dest):
        m = read(dest / 'metadata.json')
        assert m['completed_without_error'] and m['seed'] == seed and m['policy_seed'] == 42
        assert m['instruction'] == PROMPT and not m['latent_checkpoint'] and not m['sft_checkpoint']
        service = m['model_service']
        assert service['model_checkpoint'] == str(self.checkpoint)
        assert service['xla_flags'] == '--xla_gpu_autotune_level=0'
        assert service['physical_gpu'] == m['cuda_visible_devices'] == str(SEEDS.index(seed) % 8)
        with (dest / 'audit.jsonl').open() as f:
            first, physical = json.loads(next(f)), json.loads(next(f))
        initial = {k:first[k] for k in ('obs_state_sha256','images_sha256','prompt_sha256')}
        initial['physics'] = physical
        for method in ('frozen','flowdagger'):
            ref = self.ref[seed,method]['initial']
            assert initial['physics'] == ref['physics'], f'physical mismatch {seed}/{method}'
            assert initial['obs_state_sha256'] == ref['obs_state_sha256'], f'state mismatch {seed}/{method}'
            assert initial['prompt_sha256'] == ref['prompt_sha256'], f'prompt mismatch {seed}/{method}'
        exact = all(initial == self.ref[seed,m]['initial'] for m in ('frozen','flowdagger'))
        return dict(seed=seed, success=m['success'], steps=m['steps'], gpu=m['cuda_visible_devices'],
                    output=str(dest), completed_without_error=True, initial_verified=True,
                    initial_images_exact=exact, initial=initial, model_service=service)

    def summarize(self):
        with self.lock:
            good = sorted(self.rows.values(), key=lambda x:x['seed'])
            cohorts = {}
            for name, rows in [('all_physical_matched',good),('exact_images_only',[r for r in good if r['initial_images_exact']])]:
                comparisons = {}
                for method in ('frozen','flowdagger','recovery_sft'):
                    if rows:
                        d = np.array([int(r['success'])-int(self.outcomes[r['seed'],method]) for r in rows])
                        rng = np.random.default_rng(20261124)
                        ci = np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1),[.025,.975])
                        comparisons[method] = dict(difference=float(d.mean()), bootstrap95=ci.tolist(),
                            reference_successes=sum(self.outcomes[r['seed'],method] for r in rows))
                cohorts[name] = dict(completed=len(rows),successes=sum(r['success'] for r in rows),comparisons=comparisons)
            result = dict(stage=self.phase,updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800)),
                          completed=len(good),planned=50,successes=sum(r['success'] for r in good),active=self.active,
                          image_drift_seeds=[r['seed'] for r in good if not r['initial_images_exact']],
                          errors=self.errors,cohorts=cohorts)
            atomic(self.output / 'status.json',result)
            lines = ['# ' + self.report_title,'',
                     f'状态：{self.phase}；完成 {len(good)}/50；北京时间 {result["updated_beijing"]}。','',
                     '固定编译协议、相同环境种子、固定 prompt 和 policy seed 42；测试全程自主。',
                     '图像哈希不同的场景只进入物理状态匹配统计，严格输入一致比较另外报告。','',
                     '| 统计集合 | 混合SFT成功/完成 | 冻结基线成功 | FlowDAGGER成功 | 接管续训SFT成功 |','|---|---:|---:|---:|---:|']
            for name,c in cohorts.items():
                comparisons = c['comparisons']
                lines.append(f'| {name} | {c["successes"]}/{c["completed"]} | {comparisons.get("frozen",{}).get("reference_successes",0)} | {comparisons.get("flowdagger",{}).get("reference_successes",0)} | {comparisons.get("recovery_sft",{}).get("reference_successes",0)} |')
            lines += ['', '初始化、数据构成与训练预算相对旧 SFT 均改变；本结果不能隔离混入原数据的独立作用。',
                      '单个训练 seed 和50个场景不能验证论文所有基准；配对差值和区间见 status.json。']
            (self.output / 'REPORT.md').write_text('\n'.join(lines)+'\n')

    def save_rows(self):
        temp = self.result_file.with_suffix('.jsonl.tmp')
        temp.write_text(''.join(json.dumps(r)+'\n' for r in sorted(self.rows.values(),key=lambda r:r['seed'])))
        temp.replace(self.result_file)

    def lane(self, gpu):
        jobs = [s for s in SEEDS[gpu::8] if s not in self.rows]
        if not jobs:
            return
        sock = f'/tmp/fd_mixed_{self.socket_tag}_g{gpu}.sock'
        proc = None
        try:
            if Path(sock).exists():
                probe=socket.socket(socket.AF_UNIX)
                try:
                    probe.connect(sock)
                except ConnectionRefusedError:
                    Path(sock).unlink()
                else:
                    raise RuntimeError(f'Active service already on {sock}')
                finally:
                    probe.close()
            env = dict(os.environ,FLOWDAGGER_MODEL_GPU=str(gpu),FLOWDAGGER_SOCKET=sock,
                       FLOWDAGGER_MODEL_PATH=str(self.checkpoint),FLOWDAGGER_SERVER_LOG=str(self.output/f'service_{gpu}.log'))
            env.pop('XLA_FLAGS',None)
            with (self.output/f'launch_{gpu}.log').open('a') as launch:
                proc = subprocess.Popen(['bash',str(ROOT/'robotwin_flowdagger/run_reproducible_server.sh')],
                    env=env,stdout=launch,stderr=subprocess.STDOUT,start_new_session=True)
                ping = wait_ready(sock,1200)
                assert ping['model_checkpoint'] == str(self.checkpoint) and ping['physical_gpu'] == str(gpu)
                assert ping['xla_flags'] == '--xla_gpu_autotune_level=0'
                for seed in jobs:
                    try:
                        with self.lock:
                            self.active[str(gpu)] = dict(seed=seed)
                            self.summarize()
                        dest = self.output/'episodes'/str(seed)
                        if (dest/'metadata.json').exists():
                            row = self.validate(seed,dest)
                        else:
                            if dest.exists():
                                dest.rename(dest.with_name(dest.name+f'_incomplete_{time.time_ns()}'))
                            command = ['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',sock,
                                       '--seed',str(seed),'--policy-seed','42','--max-time','500','--audit','--output',str(dest)]
                            with (self.output/f'episode_{seed}.log').open('a') as log:
                                subprocess.run(command,env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(gpu)),stdout=log,stderr=subprocess.STDOUT,check=True)
                            row = self.validate(seed,dest)
                        with self.lock:
                            self.rows[seed] = row
                            self.errors.pop(str(seed),None)
                            self.save_rows()
                        print('DONE',seed,row['success'],row['initial_images_exact'],flush=True)
                    except Exception:
                        with self.lock:
                            self.errors[str(seed)] = traceback.format_exc()
                            atomic(self.output/f'error_{seed}.json',dict(seed=seed,error=self.errors[str(seed)]))
                    finally:
                        with self.lock:
                            self.active.pop(str(gpu),None)
                            self.summarize()
        except Exception:
            with self.lock:
                self.errors[f'gpu{gpu}'] = traceback.format_exc()
                self.summarize()
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)

    def run(self):
        with (ROOT/'.parallel_scheduler.lock').open('a') as scheduler:
            fcntl.flock(scheduler,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.phase = 'running'; self.summarize()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(self.lane,range(8)))
            self.phase = 'complete' if len(self.rows)==50 else 'partial'
            self.summarize()
            if len(self.rows)!=50:
                raise RuntimeError('Evaluation incomplete; inspect status.json')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    Evaluation(args.checkpoint,args.output).run()
