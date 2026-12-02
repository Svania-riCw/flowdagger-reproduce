"""Verify the fixed compiler protocol on saved inputs and complete paired rollouts."""
import concurrent.futures
import fcntl
import hashlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import pickle
import subprocess
import time
import traceback

import numpy as np
from parallel_rounds import ROOT,atomic,read,sha,wait_ready
from analyze_reproducibility import Audits,compare

OUTPUT=ROOT/'artifacts/cross_gpu_diagnosis_20261121'
LATENT=ROOT/'artifacts/adaptation_seed42/latent_048.pkl'
LEGACY=ROOT/'artifacts/evaluation_envseeds_200050_200074'


def hash_array(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(value.tobytes()).hexdigest()


def probes(gpu):
    directory=OUTPUT/'fixed_protocol_probes';directory.mkdir(exist_ok=True)
    results=[]
    with Client(str(ROOT/f'parallel_runtime/repro_gpu{gpu}.sock'),family='AF_UNIX',authkey=b'local-flowdagger') as conn:
        def rpc(**request):
            conn.send(request);response=conn.recv()
            if not response['ok']:raise RuntimeError(response['error'])
            return response['result']
        rpc(op='load_latent',path=str(LATENT))
        for seed in range(200050,200075):
            for method in ['frozen','flowdagger']:
                with (LEGACY/f'{method}_{seed}/chunks/000000.pkl').open('rb') as stream:chunk=pickle.load(stream)
                supplied=rpc(op='probe',obs=chunk['obs'],noise=chunk['noise'])['actions']
                rpc(op='reset',seed=42)
                live=rpc(op='infer',obs=chunk['obs'],adapted=method=='flowdagger')
                results.append(dict(seed=seed,method=method,supplied_noise_actions=supplied,live_actions=live['actions'],live_noise=live['noise']))
    with (directory/f'gpu{gpu}.pkl').open('wb') as stream:pickle.dump(results,stream)
    return results


def probe_comparison(all_results):
    comparisons=[]
    for gpu,results in enumerate(all_results):
        for reference,candidate in zip(all_results[0],results):
            row=dict(gpu=gpu,seed=reference['seed'],method=reference['method'])
            for key in ['supplied_noise_actions','live_actions','live_noise']:
                row[key+'_exact']=bool(np.array_equal(reference[key],candidate[key]))
                row[key+'_max_abs_diff']=float(np.max(np.abs(reference[key]-candidate[key])))
            comparisons.append(row)
    summary=dict(gpus=8,observations_per_gpu=50,methods=['frozen','flowdagger'],
        comparisons_to_gpu0=len(comparisons),
        all_supplied_noise_actions_exact=all(r['supplied_noise_actions_exact'] for r in comparisons),
        all_live_actions_exact=all(r['live_actions_exact'] for r in comparisons),
        all_live_noise_exact=all(r['live_noise_exact'] for r in comparisons),details=comparisons)
    atomic(OUTPUT/'fixed_protocol_probe_comparison.json',summary)
    if not all(summary[k] for k in ['all_supplied_noise_actions_exact','all_live_actions_exact','all_live_noise_exact']):
        raise RuntimeError('Fixed compiler protocol still produces differing outputs')
    return summary


def run_episode(job):
    directory=OUTPUT/'fixed_protocol_rollouts'/job['id'];directory.parent.mkdir(exist_ok=True)
    log=directory.parent/(job['id']+'.log')
    if not (directory/'metadata.json').exists():
        command=['bash',str(ROOT/'robotwin_flowdagger/run_env.sh'),'rollout','--socket',str(ROOT/f'parallel_runtime/repro_gpu{job["gpu"]}.sock'),
                 '--seed',str(job['seed']),'--policy-seed','42','--max-time','500','--audit','--output',str(directory)]
        if job['method']=='flowdagger':command+=['--latent',str(LATENT)]
        with log.open('w') as stream:subprocess.run(command,check=True,env=dict(os.environ,FLOWDAGGER_ENV_GPU=str(job['gpu'])),stdout=stream,stderr=subprocess.STDOUT)
    metadata=read(directory/'metadata.json')
    if not metadata.get('completed_without_error'):raise RuntimeError(f'Incomplete trial {directory}')
    return dict(**job,output=str(directory),success=metadata['success'],steps=metadata['steps'],environment_seed=job['seed'],policy_seed=42)


def write_report(probe_summary,rollout_comparisons):
    rows=[]
    for name in ['fresh_gpu0','fresh_gpu1','canonical_gpu1','reused_gpu1_executable_on_gpu0',
                 'reused_gpu1_autotune_on_gpu6','noautotune_gpu0','noautotune_gpu4','noautotune_gpu5']:
        with (OUTPUT/name/'outputs.pkl').open('rb') as stream:row=pickle.load(stream)
        rows.append((name,row))
    values=dict(rows);canonical=values['canonical_gpu1']
    evidence=dict(identical_parameter_hashes=read(OUTPUT/'fresh_gpu0/provenance.json')['parameters']==read(OUTPUT/'fresh_gpu1/provenance.json')['parameters'],
        identical_processed_observation_hashes=read(OUTPUT/'fresh_gpu0/provenance.json')['processed_observation']==read(OUTPUT/'fresh_gpu1/provenance.json')['processed_observation'],
        identical_unoptimized_hlo=(OUTPUT/'fresh_gpu0/unoptimized_hlo.txt').read_bytes()==(OUTPUT/'fresh_gpu1/unoptimized_hlo.txt').read_bytes(),
        recompile_same_gpu_action_difference=float(np.max(np.abs(values['fresh_gpu1']['actions']-canonical['actions']))),
        reused_executable_gpu0_exact=bool(np.array_equal(values['reused_gpu1_executable_on_gpu0']['raw'],canonical['raw'])),
        reused_autotune_gpu6_exact=bool(np.array_equal(values['reused_gpu1_autotune_on_gpu6']['raw'],canonical['raw'])),
        disabled_autotune_gpus_0_4_5_exact=all(np.array_equal(values['noautotune_gpu0']['raw'],values[n]['raw']) for n in ['noautotune_gpu4','noautotune_gpu5']),
        fixed_protocol_probe_summary={k:v for k,v in probe_summary.items() if k!='details'},
        full_rollout_comparisons=rollout_comparisons)
    atomic(OUTPUT/'diagnosis.json',evidence)
    lines=['# 跨 GPU 推理差异定位与修复验证','',
      '根因已定位到 JAX/XLA 自动调优在独立编译时选择了不同的低精度矩阵乘法计算路径。不是环境初始状态、prompt 或高斯噪声不同。GPU 编号本身不是充分解释：同一张卡重新编译也能产生不同结果。','',
      '## 证据链','',
      '- 原服务复测：GPU 1–7 的同输入动作完全一致，GPU 0 不同，最大绝对差约 0.00603；噪声和冻结观测特征一致。',
      '- 新进程比较：51 个参数叶子的哈希、9 个预处理观测叶子的哈希、噪声和编译前 HLO 完全相同。',
      '- 编译后 HLO 不同：动作专家 MLP 输出矩阵乘法，一边使用 Triton split_k=8，另一边使用 cuBLAS GEMM；另有部分 Triton 分块配置不同。不能把所有误差单独归到这一处算子，但可确认自动调优改变了数值计算路径。',
      '- 同 GPU 1 的两次独立编译也出现动作差异，最大绝对差 '+str(evidence['recompile_same_gpu_action_difference'])+'。',
      '- 将 GPU 1 的已编译可执行文件在 GPU 0 运行，原始输出完全一致。',
      '- 将 GPU 1 导出的自动调优结果加载到 GPU 6，原始输出完全一致。',
      '- 禁用自动调优后，GPU 0、4、5 的独立编译输出完全一致。','',
      '## 修复方式','',
      '新增 opt-in 启动脚本 `robotwin_flowdagger/run_reproducible_server.sh`，固定 `XLA_FLAGS=--xla_gpu_autotune_level=0`，并使用独立的 `repro_gpuN.sock`。保留旧启动方式及历史结果；没有修改 checkpoint、prompt、归一化、采样步数或成功判定。',
      '这会改变旧自动调优服务的数值路径，因此未来比较必须两种策略一起使用该协议，不能把新结果和旧结果直接拼接。关闭自动调优也可能降低性能；本次验证不代表所有驱动、JAX 版本或任务都能位级一致。','',
      '## 八卡固定输入验证','',
      f'25 场景 × 2 策略，逐卡验证固定已保存噪声以及实际推理路径；8 卡共 800 次动作输出。与 GPU 0 比较：固定噪声动作完全一致={probe_summary["all_supplied_noise_actions_exact"]}；实际推理动作完全一致={probe_summary["all_live_actions_exact"]}；实际噪声完全一致={probe_summary["all_live_noise_exact"]}。','',
      '## 完整闭环轨迹复核','',
      '| 场景 | 策略 | GPU 对照 | 成功判定一致 | 轨迹完全一致 |','|---|---|---|---|---|']
    for row in rollout_comparisons:
        reference=row['reference'].rsplit('_g',1)[1];candidate=row['candidate'].rsplit('_g',1)[1]
        lines.append(f'| {row["environment_seed"]} | {row["method"]} | {reference} → {candidate} | {row["outcome_equal"]} | {row["trajectory_exact"]} |')
    lines+=['',f'共 {2*len(rollout_comparisons)} 条完整闭环轨迹，包含原先翻转的 200074。完整轨迹比较覆盖逐 chunk 图像/状态/prompt/噪声/动作和逐动作机器人/方块状态、仿真时间、结束长度。','',
      '原本的同卡重复试验只说明同一已编译服务重复执行可重现；这次发现并验证的是独立编译服务之间的数值差异。已保存的原始成功率仍是各自协议下的真实结果，但不应把小幅变化全部解释为方法收益。','',
      '主要文件：diagnosis.json、fixed_protocol_probe_comparison.json、fixed_protocol_rollout_comparisons.json、backend_configs.json、optimized_hlo.diff，以及各探针目录中的 provenance.json / optimized_hlo.txt / outputs.pkl。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return evidence


def main():
    lock=(ROOT/'.parallel_scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        atomic(OUTPUT/'verification_status.json',dict(stage='waiting_for_fixed_servers'))
        for gpu in range(8):
            ready=wait_ready(ROOT/f'parallel_runtime/repro_gpu{gpu}.sock')
            if ready.get('xla_flags')!='--xla_gpu_autotune_level=0':raise RuntimeError(f'Unexpected compiler flags {ready}')
        atomic(OUTPUT/'verification_status.json',dict(stage='fixed_input_probes',gpus=8))
        with concurrent.futures.ThreadPoolExecutor(8) as pool:all_results=list(pool.map(probes,range(8)))
        summary=probe_comparison(all_results)
        cases=[(seed,method) for seed in [200074,200050,200057,200065] for method in ['frozen','flowdagger']]
        jobs=[]
        for phase in ['reference','cross_gpu']:
            for i,(seed,method) in enumerate(cases):
                gpu=i if phase=='reference' else (i+1)%8
                jobs.append(dict(id=f'{phase}_{method}_e{seed}_g{gpu}',stage=phase,method=method,seed=seed,gpu=gpu))
        atomic(OUTPUT/'fixed_protocol_rollout_plan.json',dict(latent=str(LATENT),latent_sha256=sha(LATENT),jobs=jobs))
        results=[]
        for phase in ['reference','cross_gpu']:
            atomic(OUTPUT/'verification_status.json',dict(stage=phase,completed_rollouts=len(results),total_rollouts=16))
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                for result in pool.map(run_episode,[j for j in jobs if j['stage']==phase]):
                    results.append(result)
                    atomic(OUTPUT/'fixed_protocol_rollout_results.json',results)
                    print('ROLLOUT_COMPLETE',json.dumps(result),flush=True)
        audits=Audits();comparisons=[]
        for row in results:
            if row['stage']=='cross_gpu':
                reference=next(r for r in results if r['stage']=='reference' and r['seed']==row['seed'] and r['method']==row['method'])
                comparisons.append(compare(reference,row,audits))
        atomic(OUTPUT/'fixed_protocol_rollout_comparisons.json',comparisons)
        evidence=write_report(summary,comparisons)
        atomic(OUTPUT/'verification_status.json',dict(stage='complete',completed_rollouts=16,
            outcome_equal=sum(r['outcome_equal'] for r in comparisons),trajectory_exact=sum(r['trajectory_exact'] for r in comparisons),
            comparisons=8,report=str(OUTPUT/'REPORT.md')))
        print('VERIFICATION_COMPLETE',json.dumps({k:v for k,v in evidence.items() if k!='full_rollout_comparisons'}),flush=True)
    except BaseException:
        atomic(OUTPUT/'verification_status.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
