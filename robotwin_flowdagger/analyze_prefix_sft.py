"""Report paired expert SFT comparisons without mixing scenes or selecting best seeds."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from parallel_rounds import ROOT, atomic, read

GROUPS = ('preserve_prefix23', 'all23', 'original50')
LABELS = dict(preserve_prefix23='保留前缀23条＋原50条 SFT', all23='全整理23条＋原50条 SFT',
              original50='仅原50条 SFT（匹配训练配置）', legacy29='历史全整理29条＋原50条 SFT',
              frozen='历史原50条 SFT baseline', flowdagger='原FlowDAGGER适配头')
KEYS = ('block_poses', 'qpos', 'qvel', 'drive_pos', 'grippers')


def rows(path):
    if not path.exists():
        return []
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get('completed_without_error')]


def initial(row):
    if 'initial' in row:
        value = row['initial']
    else:
        with (Path(row['output']) / 'audit.jsonl').open() as stream:
            first, physics = json.loads(next(stream)), json.loads(next(stream))
        value = {k: first[k] for k in ('obs_state_sha256', 'images_sha256', 'prompt_sha256')}
        value['physics'] = physics
    return {**{k: value[k] for k in ('obs_state_sha256', 'images_sha256', 'prompt_sha256')},
            'physics': {k: value['physics'][k] for k in KEYS}}


def paired(left, right):
    seeds = sorted(set(left) & set(right))
    physical, exact = [], []
    for seed in seeds:
        a, b = initial(left[seed]), initial(right[seed])
        assert all(a[k] == b[k] for k in ('obs_state_sha256', 'prompt_sha256', 'physics')), f'Unpaired physical input {seed}'
        physical.append(seed)
        if a == b:
            exact.append(seed)
    output = {}
    for name, selected in [('physical_matched', physical), ('exact_inputs', exact)]:
        if not selected:
            continue
        diff = np.array([int(left[s]['success']) - int(right[s]['success']) for s in selected])
        rng = np.random.default_rng(20261126)
        means = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
        output[name] = dict(scenes=len(selected), left_successes=sum(left[s]['success'] for s in selected),
            right_successes=sum(right[s]['success'] for s in selected), difference=float(diff.mean()),
            bootstrap95=np.quantile(means, [.025, .975]).tolist(),
            left_only_success=sum(left[s]['success'] and not right[s]['success'] for s in selected),
            right_only_success=sum(right[s]['success'] and not left[s]['success'] for s in selected))
    return output


def analyze(output):
    plan = read(output / 'plan.json')
    stage = read(output / 'queue_status.json') if (output / 'queue_status.json').exists() else {'stage': 'queued'}
    result = dict(updated_beijing=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(time.time() + 28800)),
                  queue_stage=stage['stage'], cohorts={})
    historical = ROOT / 'artifacts/pretrained_mixed_sft_20261124'
    controls = rows(ROOT / 'artifacts/controls_20261121/results.jsonl')
    crossover = rows(ROOT / 'artifacts/migration_sealab3_20261122/protocol_crossover_fresh_compile/results.jsonl')
    lines = ['# 配对专家数据的混合SFT实验', '',
        '**验证目标：**在相同初始化与训练配置下，保留前缀专家和全整理专家的数据，训练后自主成功率是否不同；加入纠错数据相对匹配配置的原数据SFT是否有收益。', '',
        '两种专家使用两者都成功恢复的同23条失败来源、同一首失败接管时刻；各加入原50条示范。历史29条全整理SFT只作背景参考。',
        '三组均从官方pi05_base开始，全参数更新10000步，batch64、seed42、8卡FSDP；关闭EMA，warmup1000，峰值学习率2.5e-5，衰减周期10000步。',
        '混合组每batch为32原数据＋32纠错，原数据组为64原数据；按50帧动作片段有放回抽样。每1000步保存，使用完成10000次更新的9999 checkpoint，预先固定，不挑最好checkpoint。', '',
        f'当前阶段：`{stage["stage"]}`；更新时间（北京时间）：{result["updated_beijing"]}。', '',
        '| 组别 | 旧50成功/完成 | 新100成功/完成 |', '|---|---:|---:|']
    cohort_methods = {}
    for cohort, count in [('old50', 50), ('new100', 100)]:
        methods = {g: {r['seed']: r for r in rows(output / g / f'eval_{cohort}/results.jsonl')} for g in GROUPS}
        methods['legacy29'] = {r['seed']: r for r in rows(historical / f'eval_{cohort}/results.jsonl')}
        if cohort == 'old50':
            for method in ('frozen', 'flowdagger'):
                methods[method] = {r['seed']: r for r in crossover if r['protocol'] == 'fixed' and r['method'] == method}
        else:
            for method, head in [('frozen', 'baseline'), ('flowdagger', 'original_latent048')]:
                methods[method] = {r['environment_seed']: r for r in controls
                    if r.get('kind') == 'evaluation' and r.get('head') == head and r.get('policy_seed') == 42}
        outcome = {g: dict(completed=len(v), planned=count, successes=sum(r['success'] for r in v.values())) for g, v in methods.items()}
        contrasts = {}
        comparisons = [('preserve_prefix23', 'all23'), ('preserve_prefix23', 'original50'), ('all23', 'original50'),
                       ('preserve_prefix23', 'flowdagger'), ('all23', 'flowdagger'), ('preserve_prefix23', 'legacy29')]
        for left, right in comparisons:
            if len(methods[left]) == len(methods[right]) == count:
                contrasts[f'{left}_minus_{right}'] = paired(methods[left], methods[right])
        result['cohorts'][cohort] = dict(outcomes=outcome, contrasts=contrasts)
        cohort_methods[cohort] = methods
    for group in (*GROUPS, 'legacy29', 'frozen', 'flowdagger'):
        cells = []
        for cohort in ('old50', 'new100'):
            values = result['cohorts'][cohort]['outcomes'][group]
            n, s = values['completed'], values['successes']
            cells.append(f'{s}/{n}（{s/n:.1%}）' + ('，未完成' if n != values['planned'] else '') if n else '待评测')
        lines.append(f'| {LABELS[group]} | {cells[0]} | {cells[1]} |')
    lines += ['', '历史baseline的新100结果在noise42为31%；noise42/43/44逐场景平均为28.7%。三次噪声重复不作为300个独立场景。', '',
        '| 场景 | 对比（左减右） | 输入集合 | 配对场景数 | 成功率差/百分点 | 场景bootstrap 95%区间 |',
        '|---|---|---|---:|---:|---|']
    for cohort, values in result['cohorts'].items():
        for contrast, subsets in values['contrasts'].items():
            left, right = contrast.split('_minus_')
            for subset, r in subsets.items():
                lo, hi = np.array(r['bootstrap95']) * 100
                lines.append(f'| {cohort} | {LABELS[left]} − {LABELS[right]} | {subset} | {r["scenes"]} | {r["difference"]*100:+.1f} | [{lo:+.1f}, {hi:+.1f}] |')
    lines += ['', '**分析原则：**仅在某组完整评测完成后进行该组的配对推断；物理初态、机器人观测、prompt须一致，图像完全一致的子集另报。输入漂移不冒充任务失败。全程自主，无专家在评测中接管；保留官方成功标准。', '',
        '**边界：**只有一个训练seed。两种专家的动作片段数、轨迹长度和目标布局不同，本实验比较整体专家方案；同23个成功来源排除了来源差异，但不能评价专家恢复覆盖率。与FlowDAGGER比较时训练参数、目标、数据混合和预算不同。', '',
        '完整数据选择与哈希见 `plan.json`、`preserve_prefix_selection.json`、`all_selection.json`；逐条评测与审计见各组的 `eval_old50/` 和 `eval_new100/`。']
    atomic(output / 'analysis.json', result)
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    document = ROOT / 'EXPERIMENT_SUMMARY.md'
    start, end = '<!-- AUTO_PREFIX_SFT_START -->', '<!-- AUTO_PREFIX_SFT_END -->'
    block = '\n'.join([start, '## 19. 配对专家数据的混合SFT：保留前缀、全整理与原数据对照', '',
        '**验证目标：**固定原50条示范、初始化、训练配置、预算和测试场景，比较同23个首失败接管来源的两种专家方案。另用相同训练实现训练原50条SFT，控制历史baseline与混合SFT之间的EMA和学习率差异。', '',
        f'队列阶段：`{stage["stage"]}`。三组各训练10000步，8卡FSDP，随后8卡评测旧50、新100，共30000步训练和450个自主episode。', '',
        '顺序：保留前缀23条＋原50条 → 配对全整理23条＋原50条 → 仅原50条；每组训完先完成评测再进入下一组。两种专家轨迹长度不同，不声称逐样本数据量相同。', '',
        '| 组别 | 旧50成功/完成 | 新100成功/完成 |', '|---|---:|---:|---:|'] +
        [line for line in lines if line.startswith('| ') and any(line.startswith('| ' + LABELS[g] + ' |') for g in GROUPS)] + ['',
        f'详细结果、场景配对区间和审计见[配对专家SFT报告]({output}/REPORT.md)。单训练seed结果不能外推跨训练seed稳定性；历史29条全整理的74%保留为背景参考。', end])
    text = document.read_text()
    if start in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + block + after
    else:
        text = text.rstrip() + '\n\n' + block + '\n'
    temp = document.with_suffix('.prefix.tmp')
    temp.write_text(text)
    temp.replace(document)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.output.resolve())
