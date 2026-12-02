"""Summarize official-code fixed-data training and paired held-out evaluations."""
import argparse
from pathlib import Path
import time
import numpy as np
from parallel_rounds import ROOT, atomic, read
from analyze_prefix_sft import rows, initial


def analyze(out):
    stage=read(out/'queue_status.json') if (out/'queue_status.json').exists() else {'stage':'queued'}
    data=rows(out/'evaluation/results.jsonl')
    old=rows(ROOT/'artifacts/migration_sealab3_20261122/protocol_crossover_fresh_compile/results.jsonl')
    controls=rows(ROOT/'artifacts/controls_20261121/results.jsonl')
    sft=ROOT/'artifacts/pretrained_mixed_sft_20261124'
    result=dict(stage=stage['stage'],updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800)),cohorts={})
    lines=['# 官方FlowDAgger代码：RoboTwin固定数据回放对照','',
        '**验证目标：**在相同RoboTwin任务和原任务10k冻结checkpoint上，直接使用官方适配头、缓冲插入/过滤、双缓冲采样和连续训练代码，观察结果与之前本地实现的差异。','',
        '**实验范围：**复用已保存48条rollout，16条自主成功、29条专家救回成功、3条最终失败；专家段采用原全整理接管，未改用保留前缀。救回轨迹接管前完整自主chunk进入自主缓冲，专家chunk进入介入缓冲；失败episode由官方过滤。','',
        '**官方模块保持原样：**`steering_policy.py`、`nets.py`、`buffer.py`、`train_utils.py`、`dagger_loop.py`和反演器，源文件SHA256存档。只替换轨迹读取入口及MetaWorld专用的观测/动作/测评接口。默认10个DCT基、tanh±3、256维瓶颈和三层256 MLP、Adam1e-4、batch256（128+128），参数/Adam跨episode连续保留。','',
        '**明确差异：**这是固定历史数据回放，不是各训练seed重新在线采集；控制器状态14维、三相机、50步查询来自RoboTwin任务接口。去掉没有对应数据的10条MetaWorld初始纯专家episode；最终4000步按官方循环的边界参数`max_steps=3999`执行，不改循环代码。接管边界跨越自主/专家的chunk不伪造拼接，完整自主前缀及独立专家chunk分别读取。','',
        f'队列阶段：`{stage["stage"]}`；更新时间：{result["updated_beijing"]}（北京时间）。','',
        '| 模型 | 旧50成功/完成 | 新100成功/完成 |','|---|---:|---:|']
    byseed={}
    for training_seed in (42,43,44):
        cells=[]
        for cohort,count in [('old50',50),('new100',100)]:
            values=[r for r in data if r['training_seed']==training_seed and r['cohort']==cohort]
            byseed[training_seed,cohort]={r['seed']:r for r in values}
            n=len(values);success=sum(r['success'] for r in values)
            cells.append(f'{success}/{n}（{success/n:.1%}）' if n else '待评测')
        lines.append(f'| 官方训练seed {training_seed} | {cells[0]} | {cells[1]} |')
    lines+=['| 原本地FlowDAgger头 | 21/50（42%） | 43/100（43%） |',
            '| 同任务混合SFT，原50＋全整理29 | 37/50（74%） | 74/100（74%） |','',
            '| 场景 | 对照 | 配对集合 | 场景数 | 官方三seed平均减对照/百分点 | 场景bootstrap95%区间 |',
            '|---|---|---|---:|---:|---|']
    for cohort,count in [('old50',50),('new100',100)]:
        models={s:byseed[s,cohort] for s in (42,43,44)}
        result['cohorts'][cohort]=dict(seeds={str(s):dict(completed=len(v),successes=sum(r['success'] for r in v.values())) for s,v in models.items()})
        if not all(len(v)==count for v in models.values()):continue
        if cohort=='old50':
            refs={m:{r['seed']:r for r in old if r['protocol']=='fixed' and r['method']==m} for m in ('frozen','flowdagger')}
        else:
            refs={m:{r['environment_seed']:r for r in controls if r.get('kind')=='evaluation' and r.get('head')==h and r.get('policy_seed')==42} for m,h in [('frozen','baseline'),('flowdagger','original_latent048')]}
        refs['mixed_sft']={r['seed']:r for r in rows(sft/f'eval_{cohort}/results.jsonl')}
        comparisons={}
        for name,ref in refs.items():
            seeds=sorted(ref)
            exact=[]
            for seed in seeds:
                a=initial(ref[seed]);matches=True
                for model in models.values():
                    b=initial(model[seed])
                    assert all(a[k]==b[k] for k in ('physics','obs_state_sha256','prompt_sha256'))
                    matches=matches and a==b
                if matches:exact.append(seed)
            comparisons[name]={}
            for subset,selected in [('physical_matched',seeds),('exact_inputs',exact)]:
                if not selected:continue
                diff=np.array([np.mean([models[s][e]['success'] for s in (42,43,44)])-int(ref[e]['success']) for e in selected])
                rng=np.random.default_rng(20261126)
                boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
                ci=np.quantile(boot,[.025,.975]).tolist()
                comparisons[name][subset]=dict(scenes=len(selected),difference=float(diff.mean()),bootstrap95=ci)
                lines.append(f'| {cohort} | {name} | {subset} | {len(selected)} | {100*diff.mean():+.1f} | [{100*ci[0]:+.1f},{100*ci[1]:+.1f}] |')
        result['cohorts'][cohort]['comparisons']=comparisons
    for seed in (42,43,44):
        summary_path=out/f'train_seed{seed}/summary.json'
        if summary_path.exists():
            summary=read(summary_path)
            lines+=['',f'训练seed {seed}：完成{summary["updates"]}步；实际读取{summary["replayed_episodes"]}/48条保存轨迹，达到预定更新预算后停止；介入缓冲{summary["intervention_buffer"]}条、自主缓冲{summary["autonomous_buffer"]}条。']
    if (out/'evaluation_recovery.json').exists():
        lines+=['','**2026-11-29恢复说明：**三seed此前均完成4000步并保存checkpoint4000；封装末尾再次保存同名checkpoint导致导出中断。已修复重复保存，并直接恢复原checkpoint导出适配头，恢复输出逐位一致，无重新训练。评测排队等待8卡空闲；未完成评测前没有官方实现的成功率结论。']
    lines+=['','**解释边界：**三训练seed共享同一批历史数据，不能估计重新在线采集的方差。官方默认结构、噪声降维、连续优化与旧本地实现同时不同，不能将差异唯一归因于自主前缀。所有测评无专家、使用固定XLA协议、seed42和官方成功标准；图像完全一致的子集另列。']
    atomic(out/'analysis.json',result)
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    doc=ROOT/'EXPERIMENT_SUMMARY.md';text=doc.read_text()
    start,end='<!-- AUTO_OFFICIAL_REPLAY_START -->','<!-- AUTO_OFFICIAL_REPLAY_END -->'
    block='\n'.join([start,'## 21. 官方FlowDAgger模块：固定RoboTwin数据回放对照','',
        '**验证目标：**保留官方适配头、双缓冲分流和连续Adam更新，替换RoboTwin数据/观测动作接口与冻结checkpoint。补入最终救回成功轨迹的自主前缀。','',
        f'阶段：`{stage["stage"]}`；排在EMA训练与150条评测全部完成后。8卡准备数据，seed42/43/44分别训练4000步，再8卡执行旧50＋新100，共450条自主评测。','',
        '**范围：**官方仓库代码未改动；固定历史数据回放代替在线收集，因此不是完整on-policy三seed复现。默认DCT10、tanh±3、batch256、1:1双缓冲；初始纯专家种子episode无对应历史数据，明确不补造。', '',
        f'配置、源代码哈希、配对结果和审计见[官方代码对照报告]({out}/REPORT.md)。',end])
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+block+after
    else:text=text.rstrip()+'\n\n'+block+'\n'
    tmp=doc.with_suffix('.official.tmp');tmp.write_text(text);tmp.replace(doc)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyze(a.output.resolve())
