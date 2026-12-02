"""EMA ablation report: compare identical mixed-SFT data, plus initial-image audits."""
import argparse
from pathlib import Path
import time

from parallel_rounds import ROOT, atomic, read
from analyze_prefix_sft import rows, paired


def analyze(output):
    plan = read(output / 'plan.json')
    status_path = output / 'queue_status.json'
    status = read(status_path) if status_path.exists() else {'stage': 'queued'}
    historical = Path(plan['reference_output'])
    result = dict(updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() + 28800)),
        stage=status['stage'], training_steps=status.get('last_logged_step'), cohorts={})
    lines = ['# 混合SFT的EMA对照', '',
        '**验证目标：**相同原始50条示范＋相同29条全整理专家接管数据、相同初始化和训练配置下，将EMA从关闭改为0.99，是否改变自主成功率。', '',
        '**控制变量：**官方pi05_base初始化、全部参数更新、seed42、10000次更新、batch64（32原数据＋32纠错）、相同采样顺序与归一化、warmup1000步、峰值学习率2.5e-5、10000步衰减至2.5e-6、每1000步保存。',
        '模型推理加载EMA平滑权重。关闭EMA的同数据历史对照为旧50场景37/50、新100场景74/100。历史原50条EMA baseline还使用不同学习率衰减周期，仅作背景，不用于隔离EMA效应。', '',
        f'当前阶段：`{status["stage"]}`；北京时间：{result["updated_beijing"]}。', '',
        '| 场景 | EMA0.99成功/完成 | 关闭EMA成功/完成 |', '|---|---:|---:|']
    for cohort, count in [('old50', 50), ('new100', 100)]:
        left = {r['seed']: r for r in rows(output / f'eval_{cohort}/results.jsonl')}
        right = {r['seed']: r for r in rows(historical / f'eval_{cohort}/results.jsonl')}
        assert len(right) == count
        result['cohorts'][cohort] = dict(completed=len(left), planned=count,
            successes=sum(r['success'] for r in left.values()), reference_successes=sum(r['success'] for r in right.values()))
        if len(left) == count:
            result['cohorts'][cohort]['ema_minus_no_ema'] = paired(left, right)
        current = f'{sum(r["success"] for r in left.values())}/{len(left)}' if left else '待评测'
        lines.append(f'| {cohort} | {current} | {sum(r["success"] for r in right.values())}/{count} |')
    lines += ['', '| 场景 | 输入集合 | 配对场景 | EMA减关闭EMA/百分点 | 场景bootstrap95%区间 |',
        '|---|---|---:|---:|---|']
    for cohort, value in result['cohorts'].items():
        for subset, contrast in value.get('ema_minus_no_ema', {}).items():
            lo, hi = [100 * x for x in contrast['bootstrap95']]
            lines.append(f'| {cohort} | {subset} | {contrast["scenes"]} | {100*contrast["difference"]:+.1f} | [{lo:+.1f}, {hi:+.1f}] |')
    complete = status['stage'] == 'complete'
    if complete:
        summaries = []
        for cohort, value in result['cohorts'].items():
            contrast = value['ema_minus_no_ema']['physical_matched']
            lo, hi = contrast['bootstrap95']
            conclusion = '该批场景支持EMA提高成功率' if lo > 0 else ('该批场景支持EMA降低成功率' if hi < 0 else '区间包含0，尚未确认EMA优劣')
            summaries.append(f'{cohort}：{conclusion}。')
        lines[2:2] = ['**完成结论：**' + ' '.join(summaries), '']
    lines += ['', '**审计与解释范围：**每场景固定GPU、prompt、policy seed42、XLA协议和官方成功判定，评测全程无专家。初始物理状态/观测/prompt须吻合参考；图像漂移与完全一致子集单列。只有一个训练seed，场景区间不能代替跨训练seed方差；不把两组训练时的EMA差异与历史baseline的学习率差异混为一谈。', '',
        '逐条评测见 `eval_old50/results.jsonl`、`eval_new100/results.jsonl`，数据选择和源文件哈希见 `plan.json` 以及 `training/dataset_manifest.json`。']
    atomic(output / 'analysis.json', result)
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    start, end = '<!-- AUTO_EMA_SFT_START -->', '<!-- AUTO_EMA_SFT_END -->'
    block = '\n'.join([start, '## 20. 相同混合数据的EMA对照', '',
        '**验证目标：**原始50条示范＋原29条全整理接管，除EMA由关闭改为0.99外，保持pi05_base初始化、seed42、batch64、10000步、学习率计划和预处理不变。复用相同数据的关闭EMA结果旧50为37/50、新100为74/100。', '',
        f'状态：`{status["stage"]}`；更新时间：{result["updated_beijing"]}（北京时间）。8卡训练后自动进行旧50和新100的8卡自主评测，固定最终9999 checkpoint。', '',
        '| 场景 | EMA0.99成功/完成 | 关闭EMA成功/完成 |', '|---|---:|---:|'] +
        [line for line in lines if line.startswith('| old50 |') or line.startswith('| new100 |')][:2] + ['',
        f'场景配对区间、输入一致子集和结论见[EMA对照报告]({output}/REPORT.md)。不与历史原数据baseline的不同学习率设置混淆；单训练seed不代表跨训练seed结果。', end])
    document = ROOT / 'EXPERIMENT_SUMMARY.md'
    text = document.read_text()
    if start in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + block + after
    else:
        text = text.rstrip() + '\n\n' + block + '\n'
    temp = document.with_suffix('.ema.tmp')
    temp.write_text(text)
    temp.replace(document)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.output.resolve())
