"""Analyze repeatability separately from Gaussian-sampling variability."""
import argparse
from collections import OrderedDict
import csv
import json
import math
from pathlib import Path
import numpy as np

from parallel_rounds import atomic, read


def wilson(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    p = successes / count
    center = (p + z*z/(2*count)) / (1+z*z/count)
    half = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/(1+z*z/count)
    return [max(0., center-half), min(1., center+half)]


class Audits:
    def __init__(self):
        self.cache = OrderedDict()

    def get(self, directory):
        key = str(directory)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        records = [json.loads(line) for line in (Path(directory)/'audit.jsonl').read_text().splitlines()]
        data = dict(chunks=[r for r in records if r['kind']=='chunk'],
                    states=[r for r in records if r['kind'] in ['state','final']])
        self.cache[key] = data
        if len(self.cache)>12:
            self.cache.popitem(last=False)
        return data


def compare(reference, candidate, audits):
    a, b = audits.get(reference['output']), audits.get(candidate['output'])
    chunk_fields = ['obs_state_sha256','images_sha256','prompt_sha256','noise_sha256','actions_sha256']
    first_chunk = None
    differing = {key:0 for key in chunk_fields}
    for x,y in zip(a['chunks'],b['chunks']):
        keys = [key for key in chunk_fields if x[key]!=y[key]]
        for key in keys:
            differing[key]+=1
        if keys and first_chunk is None:
            first_chunk = dict(index=x['index'],step=x['step'],fields=keys)
    first_state = None
    max_position = 0.
    max_qpos = 0.
    state_fields = ['time_s','block_poses','qpos','qvel','drive_pos','grippers']
    for x,y in zip(a['states'],b['states']):
        keys = [key for key in state_fields if x[key]!=y[key]]
        if keys and first_state is None:
            first_state = dict(step=x['step'],fields=keys)
        max_position = max(max_position,float(np.max(np.abs(np.asarray(x['block_poses'])[:,:3]-np.asarray(y['block_poses'])[:,:3]))))
        max_qpos = max(max_qpos,max(float(np.max(np.abs(np.asarray(left)-np.asarray(right)))) for left,right in zip(x['qpos'],y['qpos'])))
    length_equal = len(a['chunks'])==len(b['chunks']) and len(a['states'])==len(b['states'])
    initial_fields = ['obs_state_sha256','images_sha256','prompt_sha256']
    initial_exact = all(a['chunks'][0][key]==b['chunks'][0][key] for key in initial_fields)
    return dict(reference=reference['id'],candidate=candidate['id'],stage=candidate['stage'],method=candidate['method'],
                environment_seed=candidate['environment_seed'],policy_seed=candidate['policy_seed'],
                reference_success=reference['success'],candidate_success=candidate['success'],
                outcome_equal=reference['success']==candidate['success'],steps_equal=reference['steps']==candidate['steps'],
                initial_observation_exact=initial_exact,trajectory_lengths_equal=length_equal,
                trajectory_exact=length_equal and first_chunk is None and first_state is None,
                first_chunk_difference=first_chunk,first_state_difference=first_state,
                differing_chunk_counts=differing,max_common_prefix_block_position_difference_m=max_position,
                max_common_prefix_qpos_difference=max_qpos,
                reference_output=reference['output'],candidate_output=candidate['output'])


def analyze(output, complete=False):
    output = Path(output)
    plan = read(output/'plan.json')
    result_file = output/'results.jsonl'
    results = [json.loads(line) for line in result_file.read_text().splitlines() if line.strip()] if result_file.exists() else []
    valid = {r['id']:r for r in results if r.get('completed_without_error')}
    refs = {(r['method'],r['environment_seed']):r for r in valid.values() if r['stage']=='repeat' and r['repeat']==0}
    comparisons = []
    audits = Audits()
    for row in valid.values():
        if row['stage']=='repeat' and row['repeat']==0:
            continue
        if row['stage'] in ['repeat','cross_gpu','adapted_noise_control']:
            reference=refs.get((row['method'],row['environment_seed']))
            if reference:
                comparisons.append(compare(reference,row,audits))
    atomic(output/'comparisons.json',comparisons)
    if comparisons:
        with (output/'comparisons.csv').open('w') as stream:
            fields=['stage','method','environment_seed','policy_seed','reference_success','candidate_success',
                    'outcome_equal','initial_observation_exact','trajectory_exact','steps_equal',
                    'max_common_prefix_block_position_difference_m','max_common_prefix_qpos_difference',
                    'reference','candidate']
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(comparisons)
    conditional=read(output/'conditional_replay_queue.json') if (output/'conditional_replay_queue.json').exists() else []
    summary=dict(complete=complete,planned=plan['total_planned_episodes']+len(conditional),
                 planned_primary_episodes=plan['total_planned_episodes'],conditional_action_replays=len(conditional),completed=len(valid),
                 infrastructure_failures=[r for r in results if not r.get('completed_without_error')],
                 latent_sha256=plan['latent_sha256'],fixed_prompt=plan['prompt'],
                 distinct_environment_scenes=len(plan['environment_seeds']),groups={})
    for stage in ['repeat','cross_gpu','adapted_noise_control']:
        summary['groups'][stage]={}
        for method in ['frozen','flowdagger']:
            selected=[r for r in comparisons if r['stage']==stage and r['method']==method]
            if not selected:continue
            scenes={r['environment_seed'] for r in selected}
            flipped={r['environment_seed'] for r in selected if not r['outcome_equal']}
            summary['groups'][stage][method]=dict(comparisons=len(selected),scenes=len(scenes),
                outcome_disagreements=sum(not r['outcome_equal'] for r in selected),
                scenes_with_outcome_disagreement=len(flipped),
                scene_disagreement_rate_wilson_95=wilson(len(flipped),len(scenes)),
                initial_input_exact_matches=sum(r['initial_observation_exact'] for r in selected),
                exact_trajectory_matches=sum(r['trajectory_exact'] for r in selected))
    summary['repeat_success_rates']={}
    for method in ['frozen','flowdagger']:
        summary['repeat_success_rates'][method]=[]
        for repeat in range(3):
            rows=[r for r in valid.values() if r['stage']=='repeat' and r['method']==method and r['repeat']==repeat]
            summary['repeat_success_rates'][method].append(dict(repeat=repeat,episodes=len(rows),successes=sum(r['success'] for r in rows)))
    sampling=[]
    for noise in plan['policy_noise_seeds']:
        selected=[r for r in valid.values() if r['method']=='frozen' and r['policy_seed']==noise
                  and ((noise==42 and r['stage']=='repeat' and r['repeat']==0) or r['stage']=='sampling')]
        sampling.append(dict(policy_seed=noise,episodes=len(selected),successes=sum(r['success'] for r in selected)))
    summary['baseline_gaussian_sampling']=sampling
    sampling_controls=[]
    for row in valid.values():
        if row['stage']!='sampling':continue
        reference=refs.get(('frozen',row['environment_seed']))
        if not reference:continue
        x=audits.get(reference['output'])['chunks'][0]
        y=audits.get(row['output'])['chunks'][0]
        sampling_controls.append(dict(environment_seed=row['environment_seed'],policy_seed=row['policy_seed'],
            initial_observation_exact=all(x[key]==y[key] for key in ['obs_state_sha256','images_sha256','prompt_sha256']),
            first_gaussian_noise_changed=x['noise_sha256']!=y['noise_sha256'],
            first_action_changed=x['actions_sha256']!=y['actions_sha256']))
    summary['sampling_input_controls']=dict(comparisons=len(sampling_controls),
        initial_observation_exact_matches=sum(r['initial_observation_exact'] for r in sampling_controls),
        first_gaussian_noise_changed=sum(r['first_gaussian_noise_changed'] for r in sampling_controls),
        first_action_changed=sum(r['first_action_changed'] for r in sampling_controls),details=sampling_controls)
    if (output/'action_replay_comparisons.json').exists():
        summary['action_replay_comparisons']=read(output/'action_replay_comparisons.json')
    matrix=[];adapted=[]
    for seed in plan['environment_seeds']:
        controls=[refs.get(('frozen',seed))]
        controls.extend(next((r for r in valid.values() if r['stage']=='sampling' and r['environment_seed']==seed and r['policy_seed']==noise),None) for noise in plan['policy_noise_seeds'][1:])
        head=refs.get(('flowdagger',seed))
        if all(controls) and head:
            matrix.append([int(r['success']) for r in controls]);adapted.append(int(head['success']))
    if matrix:
        matrix=np.asarray(matrix,dtype=float);adapted=np.asarray(adapted,dtype=float)
        difference=adapted-matrix.mean(axis=1)
        rng=np.random.default_rng(20261120)
        bootstrap=difference[rng.integers(0,len(difference),size=(10000,len(difference)))].mean(axis=1)
        summary['sampling_comparison']=dict(complete_scenes=len(matrix),baseline_success_rate=float(matrix.mean()),
            adapted_success_rate=float(adapted.mean()),adapted_minus_baseline=float(difference.mean()),
            scene_bootstrap_difference_95=np.quantile(bootstrap,[.025,.975]).tolist(),
            scenes_sensitive_to_gaussian_seed=int(np.sum(matrix.min(axis=1)!=matrix.max(axis=1))),
            note='Each scene is one bootstrap unit. Baseline averages five fixed noise seeds. Repeats are not independent scenes. This does not measure training-seed variability.')
    atomic(output/'analysis.json',summary)
    lines=['# RoboTwin 评测可重复性与采样波动实验','',
           f'状态：{"全部完成" if complete else "进行中，以下为暂存分析"}。有效回合 {len(valid)}/{plan["total_planned_episodes"]}；不同初始场景 {len(plan["environment_seeds"])} 个。',
           '',f'固定噪声头 SHA256：`{plan["latent_sha256"]}`。无训练、无专家介入；prompt 固定。',
           '', '## 固定种子的同卡重复', '', '| 策略 | 第一次 | 第二次 | 第三次 |','|---|---:|---:|---:|']
    for method,repeats in summary['repeat_success_rates'].items():
        lines.append('| '+method+' | '+' | '.join(f'{r["successes"]}/{r["episodes"]}' for r in repeats)+' |')
    lines+=['','## 一致性检查','','| 对照 | 策略 | 比较次数 | 结果不一致 | 初始输入完全一致 | 轨迹完全一致 |','|---|---|---:|---:|---:|---:|']
    for stage,methods in summary['groups'].items():
        for method,r in methods.items():
            lines.append(f'| {stage} | {method} | {r["comparisons"]} | {r["outcome_disagreements"]} | {r["initial_input_exact_matches"]} | {r["exact_trajectory_matches"]} |')
    lines+=['','轨迹完全一致要求：观测 RGB/状态/prompt、噪声与动作哈希一致，逐动作机器人/方块状态、仿真时间和轨迹长度一致。结果一致仅指成功/失败一致。零次翻转也不能证明对所有场景严格确定；置信区间按不同场景计，详见 analysis.json。',
            '', '## 更换高斯采样种子','','| 噪声 seed | 成功 / 完成 |','|---|---:|']
    for r in sampling:lines.append(f'| {r["policy_seed"]} | {r["successes"]}/{r["episodes"]} |')
    controls=summary['sampling_input_controls']
    lines+=['',f'采样输入校验：{controls["comparisons"]} 个对照中，初始观测完全相同 {controls["initial_observation_exact_matches"]} 个，第一组高斯噪声确实改变 {controls["first_gaussian_noise_changed"]} 个。']
    if 'sampling_comparison' in summary:
        r=summary['sampling_comparison'];lo,hi=r['scene_bootstrap_difference_95']
        lines+=['',f'在 {r["complete_scenes"]} 个完整场景上，基线跨五个噪声种子的平均成功率 {r["baseline_success_rate"]:.1%}，适配策略 {r["adapted_success_rate"]:.1%}；差值 {r["adapted_minus_baseline"]*100:.1f} 个百分点，按场景 bootstrap 的 95% 区间 [{lo*100:.1f}, {hi*100:.1f}] 个百分点。',
                f'有 {r["scenes_sensitive_to_gaussian_seed"]} 个场景的基线成功判定随噪声种子改变。这里只测一个训练种子的模型，不能推广成跨训练种子的结论。']
    if complete:
        fixed=[r for methods in [summary['groups']['repeat'],summary['groups']['cross_gpu']] for r in methods.values()]
        flips=sum(r['outcome_disagreements'] for r in fixed)
        exact=all(r['exact_trajectory_matches']==r['comparisons'] for r in fixed)
        lines+=['','## 结论','',
          ('本次固定输入对照没有观察到成功判定翻转。' if not flips else f'固定输入对照发现 {flips} 次成功判定翻转，需要先排查环境/调度/数值差异。'),
          ('记录的逐步轨迹也全部完全一致。' if exact else '部分轨迹不完全一致；首次分歧和最大物体位置差异记录在 comparisons.json，不能把成功率相同解释成轨迹确定。'),
          '可重复性与成功条件是否符合任务意图是两项检查；本实验保持原成功判定，不改变评测标准。',
          '后续应在固定评测协议下做专家恢复策略对照，再增加独立训练种子；本队列不重新训练模型。']
    if summary.get('action_replay_comparisons'):
        lines+=['','## 已记录动作回放诊断','','| 方法 | 场景 seed | 成功判定一致 | 轨迹完全一致 | 最大方块位置差 / m |','|---|---:|---|---|---:|']
        for r in summary['action_replay_comparisons']:
            lines.append(f'| {r["method"]} | {r["environment_seed"]} | {r["outcome_equal"]} | {r["trajectory_exact"]} | {r["max_common_prefix_block_position_difference_m"]:.3g} |')
        lines+=['','回放使用参考回合的同一 GPU，固定已记录动作，隔离闭环重新推理的影响；这不是完整的跨 GPU 物理仿真确定性证明。']
    lines+=['','完整配置：plan.json；逐回合结果：results.jsonl；逐场景差异：comparisons.json / comparisons.csv；数值汇总：analysis.json；原始视频、动作、噪声、状态及 audit.jsonl 在 episodes/ 下。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output');parser.add_argument('--complete',action='store_true')
    args=parser.parse_args();print(json.dumps(analyze(args.output,args.complete),indent=2))
