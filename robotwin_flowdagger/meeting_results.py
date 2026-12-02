"""Update bounded result blocks without expanding the meeting report's scope."""
from pathlib import Path
import re


STYLE='<!-- REPORT_STYLE: METHOD_MEETING_V1 -->'


def update_block(summary,kind,body):
    summary=Path(summary);text=summary.read_text()
    if STYLE not in text:return False
    # Older already-running controllers can still append their legacy section.
    # The new report keeps those results inside its dedicated bounded blocks.
    text=re.split(r'\n## (?:14\. 新增对照实验完成结果|15\. 相同旧场景上的协议交叉结果)\n',text,maxsplit=1)[0]
    start=f'<!-- AUTO_{kind}_RESULTS_START -->'
    end=f'<!-- AUTO_{kind}_RESULTS_END -->'
    if text.count(start)!=1 or text.count(end)!=1:raise RuntimeError('Meeting result block missing or duplicated')
    left,tail=text.split(start,1);_,right=tail.split(end,1)
    updated=left+start+'\n'+body.strip()+'\n'+end+right
    temp=summary.with_suffix('.md.tmp');temp.write_text(updated);temp.replace(summary)
    return True


def controls_result(summary,output,result):
    lines=['**完整方法对照已完成。**具体组别与全部结果见[独立报告]('+str(output)+'/REPORT.md)。',
           '', '| 方法对照 | 完整场景 | 成功率差/百分点 | 场景bootstrap95%区间/百分点 |',
           '|---|---:|---:|---|']
    for name,r in result['contrasts'].items():
        lo,hi=r['scene_bootstrap_95']
        lines.append(f'| {name} | {r["complete_scenes"]} | {r["mean_success_difference"]*100:+.2f} | [{lo*100:+.2f},{hi*100:+.2f}] |')
    lines+=['','区间以场景为抽样单位，固定数据三训练seed不等于完整在线三seed复现；专家方案对照还同时改变剩余目标布局。']
    for name,interpretation in result.get('interpretations',{}).items():lines+=['',name+'：'+interpretation]
    return update_block(summary,'CONTROLS','\n'.join(lines))


def protocol_result(summary,output,result):
    fresh=result.get('historical_compiled_instances_preserved') is False
    provenance=('本批为原服务退出后的全新编译批次，不与此前原实例38条合并。' if fresh else '本批使用保留的原编译实例。')
    lines=['**旧场景四条件协议交叉实验已完成200条。**'+provenance+'详见[独立报告]('+str(output)+'/REPORT.md)。',
           '', '| 协议 | 策略 | 成功/完成 |','|---|---|---:|']
    for key,r in result['groups'].items():
        protocol,method=key.split('/');lines.append(f'| {protocol} | {method} | {r["successes"]}/{r["completed"]} |')
    lines+=['','| 配对效应 | 场景 | 差/百分点 | 场景95%区间/百分点 |','|---|---:|---:|---|']
    for key,r in result['paired_effects'].items():
        lo,hi=r['scene_bootstrap_95'];lines.append(f'| {key} | {r["scenes"]} | {r["mean"]*100:+.2f} | [{lo*100:+.2f},{hi*100:+.2f}] |')
    lines+=['',f'本批旧协议相对历史成败翻转：{len(result["historical_outcome_flips"])}条；翻转逐项列在独立报告的analysis.json。',
            '', '协议效应为新减旧；适配效应为适配减基线；交互效应为新协议下适配收益减旧协议下适配收益。区间包含0时不能确认方向。结果限于这50个旧场景和本批使用的编译实例，不充当新泛化测试。']
    return update_block(summary,'PROTOCOL','\n'.join(lines))
