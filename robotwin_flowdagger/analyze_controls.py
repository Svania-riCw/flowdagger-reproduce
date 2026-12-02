"""Report all predefined controls; incomplete stages are never final conclusions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from parallel_rounds import ROOT,atomic,read


def analyze(output,complete=False):
    output=Path(output);plan=read(output/'plan.json');file=output/'results.jsonl'
    rows=[json.loads(l) for l in file.read_text().splitlines() if l.strip()] if file.exists() else []
    valid=[r for r in rows if r.get('completed_without_error')]
    evaluations=[r for r in valid if r['kind']=='evaluation'];groups=defaultdict(list)
    for r in evaluations:groups[(r['head'],r['policy_seed'])].append(r)
    result=dict(complete=complete,evaluation_completed=len(evaluations),evaluation_planned=1600,
                recoveries_completed=sum(r['kind']=='recovery' for r in valid),outcomes={},expert_recoveries={},
                errors=[dict(id=r['id'],error=r.get('error')) for r in rows if not r.get('completed_without_error')],contrasts={})
    for (head,noise),values in groups.items():
        result['outcomes'][head+f'/noise{noise}']=dict(head=head,noise_seed=noise,episodes=len(values),successes=sum(r['success'] for r in values),
            successes_with_tighter_geometry=sum(r['final_geometric_audit']['official_and_tighter_geometry'] for r in values))
    for variant in ['all','preserve_prefix']:
        for gate in plan['gate_variants']:
            values=[r for r in valid if r['kind']=='recovery' and r['expert_variant']==variant and r['gate']==gate]
            if values:result['expert_recoveries'][variant+'/'+gate]=dict(attempts=len(values),successes=sum(r['success'] for r in values),
                mean_samples=float(np.mean([r['samples'] for r in values])),preserved_prefix_counts={str(k):sum(r['preserved_prefix']==k for r in values) for k in range(4)})
    index={(r['head'],r['environment_seed'],r['policy_seed']):r for r in evaluations}
    def contrast(name,left_heads,right_heads,right_noises=[42]):
        differences=[]
        for seed in plan['evaluation_environment_seeds']:
            left=[index.get((h,seed,42)) for h in left_heads]
            right=[index.get((h,seed,n)) for h in right_heads for n in right_noises]
            if all(left) and all(right):differences.append(float(np.mean([r['success'] for r in left])-np.mean([r['success'] for r in right])))
        if not differences:return
        values=np.asarray(differences);rng=np.random.default_rng(20261121)
        means=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
        result['contrasts'][name]=dict(complete_scenes=len(values),left=left_heads,right=right_heads,right_noise_seeds=right_noises,
            mean_success_difference=float(values.mean()),scene_bootstrap_95=np.quantile(means,[.025,.975]).tolist(),
            note='Scene-cluster bootstrap, fixed training seeds averaged; not a population training-seed confidence interval.')
    contrast('C01_original_head_minus_noise_averaged_baseline',['original_latent048'],['baseline'],[42,43,44])
    contrast('C03_warm_minus_reset',[f'warm_s{s}' for s in [42,43,44]],[f'reset_s{s}' for s in [42,43,44]])
    contrast('C04_preserve_minus_all',[f'expert_preserve_prefix_s{s}' for s in [42,43,44]],[f'expert_all_s{s}' for s in [42,43,44]])
    result['interpretations']={}
    for name,r in result['contrasts'].items():
        lo,hi=r['scene_bootstrap_95']
        if r['complete_scenes']<len(plan['evaluation_environment_seeds']):
            interpretation='预定场景尚未全部完成，不作最终收益判断。'
        elif lo<=0<=hi:
            interpretation='场景bootstrap区间包含0，当前对照不足以支持稳定的方向性差异。'
        else:
            interpretation='在预定场景和所用训练种子内，左组'+('优于' if lo>0 else '低于')+'右组；不外推到全部训练种子或其它任务。'
        result['interpretations'][name]=interpretation
    atomic(output/'analysis.json',result)
    state=read(output/'status.json') if (output/'status.json').exists() else {}
    label='全部完成' if complete else ('队列遇到基础设施错误，待修复续跑' if state.get('stage')=='failed' else '运行中，数值仅为已完成子集')
    lines=['# 缺失对照实验：预注册队列与结果','',f'状态：{label}；自主评测 {len(evaluations)}/1600，专家恢复 {result["recoveries_completed"]}/128。',
        '', '全部新评测使用固定编译设置；100个环境种子300000–300099。每个场景固定GPU，两种策略使用同一prompt和上限，无专家介入。','',
        '## 自主评测','','| 噪声头 | 噪声seed | 成功/完成 | 另满足更严格几何条件 |','|---|---:|---:|---:|']
    for key,r in sorted(result['outcomes'].items()):lines.append(f'| {r["head"]} | {r["noise_seed"]} | {r["successes"]}/{r["episodes"]} | {r["successes_with_tighter_geometry"]}/{r["episodes"]} |')
    lines+=['','## 配对效应','','| 对照 | 完整场景 | 成功率差/百分点 | 场景bootstrap 95%区间/百分点 |','|---|---:|---:|---|']
    for name,r in result['contrasts'].items():
        lo,hi=r['scene_bootstrap_95'];lines.append(f'| {name} | {r["complete_scenes"]} | {100*r["mean_success_difference"]:.2f} | [{100*lo:.2f}, {100*hi:.2f}] |')
    for name,interpretation in result['interpretations'].items():lines+=['',name+'：'+interpretation]
    lines+=['','只比较同一场景上已完成的全部预定条件，避免把完成速度差异当成功率差异。C02/C03为固定数据多初始化种子，不能外推完整在线DAgger训练seed方差。C04训练只使用两种专家都成功的同一组来源；全部恢复成功率另列，避免隐藏专家失败。','',
        '## 专家与选点','','| 专家 | 介入时刻 | 成功/完成 | 平均记录采样点 | 跳过前缀数0/1/2/3 |','|---|---|---:|---|']
    for key,r in sorted(result['expert_recoveries'].items()):
        variant,gate=key.split('/');lines.append(f'| {variant} | {gate} | {r["successes"]}/{r["attempts"]} | {r["mean_samples"]:.1f} | {r["preserved_prefix_counts"]} |')
    lines+=['','保留前缀规则事先固定：稳定红块位于可用左侧区间，稳定绿块在其右侧5.5–12cm、y差≤2cm时保留；剩余目标相对保留块布置。它使用仿真真实状态，只是一个专家变体；若无可保留前缀则执行剩余完整整理。','',
        'C04保留前缀时会相对已保留块重新选择剩余目标点，因此同时改变抓放次数和最终布局；只能评价整体专家变体，不能唯一归因于减少冗余动作。','',
        'C06只检验同一失败轨迹从不同时间接管的恢复结果和成本，不等价于训练后策略收益。C07附加条件为相邻x间距5.5–12cm、全体y跨度≤2cm、z跨度≤2cm；官方成功标签不变，没有人工判定或持续稳定保持测试。','',
        '## 自动分析原则','',
        '- 报告全部预先固定的模型、场景和种子，不挑最好模型。',
        '- 以不同场景为bootstrap单位；训练seed只有3个，不能夸大跨训练seed的统计确定性。',
        '- 区间覆盖0时不称稳定提升；出现训练/恢复/推理错误时单列基础设施错误，不当任务失败。',
        '- 旧协议的训练特征/反演数据用于固定数据训练对照，测试推理使用新固定协议；C04两种专家的特征/反演均重新在新协议下生成。',
        '- C05完整在线多seed、C06训练收益、C07人工/稳定时长和C08论文原基准尚未由本队列完成。','',
        '计划：plan.json；实时状态：status.json；逐任务来源：results.jsonl；每阶段任务表：*_jobs.json；训练头：heads/；恢复：recoveries/；评测：evaluation/。']
    temporary=output/'REPORT.md.tmp';temporary.write_text('\n'.join(lines)+'\n');temporary.replace(output/'REPORT.md')
    if complete:
        summary=ROOT/'EXPERIMENT_SUMMARY.md';text=summary.read_text();marker='\n## 14. 新增对照实验完成结果\n'
        from meeting_results import controls_result
        if controls_result(summary,output,result):return result
        protocol_marker='\n## 15. 相同旧场景上的协议交叉结果\n'
        protocol_appendix=''
        if protocol_marker in text:
            text,appendix=text.split(protocol_marker,1)
            protocol_appendix=protocol_marker+appendix
        if marker in text:text=text.split(marker)[0]
        text+=marker+'\n'+f'新增实验已完成，详情见 [对照实验报告]({output}/REPORT.md)。\n\n'
        text+='| 对照 | 完整场景 | 成功率差/百分点 | 场景bootstrap 95%区间/百分点 |\n|---|---:|---:|---|\n'
        for name,r in result['contrasts'].items():
            lo,hi=r['scene_bootstrap_95'];text+=f'| {name} | {r["complete_scenes"]} | {r["mean_success_difference"]*100:.2f} | [{lo*100:.2f}, {hi*100:.2f}] |\n'
        for name,interpretation in result['interpretations'].items():text+='\n'+name+'：'+interpretation+'\n'
        text+='\n本批只完成预定的固定数据/专家对照及部分选点、几何审计；完整在线多seed、门控训练收益、人工/持续稳定及论文原基准仍按第12节保留未完成状态。\n'
        summary.write_text(text+protocol_appendix)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output');parser.add_argument('--complete',action='store_true');args=parser.parse_args()
    print(json.dumps(analyze(args.output,args.complete),indent=2))
