"""Wait for the queue, then create the final report and standalone figures."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from analyze_reproducibility import analyze,wilson
from parallel_rounds import atomic,read,sha


def figures(output,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rows=[json.loads(line) for line in (output/'results.jsonl').read_text().splitlines() if line.strip()]
    rows=[r for r in rows if r.get('completed_without_error')]
    plan=read(output/'plan.json');seeds=plan['environment_seeds'];noises=plan['policy_noise_seeds']
    matrix=np.full((len(seeds),len(noises)+1),np.nan)
    for i,seed in enumerate(seeds):
        for j,noise in enumerate(noises):
            row=next((r for r in rows if r['environment_seed']==seed and r['method']=='frozen' and r['policy_seed']==noise and
                      ((r['stage']=='repeat' and r['repeat']==0) or r['stage']=='sampling')),None)
            if row:matrix[i,j]=int(row['success'])
        row=next((r for r in rows if r['environment_seed']==seed and r['method']=='flowdagger' and r['stage']=='repeat' and r['repeat']==0),None)
        if row:matrix[i,-1]=int(row['success'])
    fig,(ax,heat)=plt.subplots(1,2,figsize=(12,9),gridspec_kw={'width_ratios':[1.1,1]})
    sampling=summary['baseline_gaussian_sampling'];rates=[];bounds=[]
    for row in sampling:
        if row['episodes']:
            value=row['successes']/row['episodes'];lo,hi=wilson(row['successes'],row['episodes'])
            rates.append(value);bounds.append((value-lo,hi-value))
        else:rates.append(np.nan);bounds.append((0,0))
    ax.errorbar(range(len(noises)),rates,yerr=np.asarray(bounds).T,fmt='o-',capsize=4,label='Frozen policy, Wilson 95% interval')
    adapted=summary['repeat_success_rates']['flowdagger'][0]
    if adapted['episodes']:ax.axhline(adapted['successes']/adapted['episodes'],color='tab:orange',label='Adapted policy, repeat 0')
    ax.set(xticks=range(len(noises)),xticklabels=noises,xlabel='Policy Gaussian-noise seed',ylabel='Success fraction',ylim=(-.03,1.03),title='Same 25 scenes; fixed prompt and checkpoint')
    ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=8)
    cmap=ListedColormap(['#c64747','#2a9d6f']);cmap.set_bad('#eeeeee')
    heat.imshow(matrix,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=1)
    heat.set(xticks=range(len(noises)+1),xticklabels=[f'Base\n{n}' for n in noises]+['Adapted'],yticks=range(len(seeds)),yticklabels=seeds,title='Per-scene outcomes (green = success)')
    heat.tick_params(axis='y',labelsize=7)
    fig.suptitle('RoboTwin repeatability and Gaussian sampling audit\nOne trained head; repeated episodes are not independent scenes',fontsize=12)
    fig.tight_layout()
    fig.savefig(output/'sampling_results.png',dpi=180);fig.savefig(output/'sampling_results.pdf');plt.close(fig)
    matrix_rows=[]
    for method in ['frozen','flowdagger']:
        for seed in seeds:
            values=[]
            for repeat in range(3):
                row=next((r for r in rows if r['stage']=='repeat' and r['method']==method and r['environment_seed']==seed and r['repeat']==repeat),None)
                values.append(int(row['success']) if row else np.nan)
            row=next((r for r in rows if r['stage']=='cross_gpu' and r['method']==method and r['environment_seed']==seed),None)
            values.append(int(row['success']) if row else np.nan);matrix_rows.append(values)
    fig,ax=plt.subplots(figsize=(7,11))
    ax.imshow(matrix_rows,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=1)
    labels=[f'{method} {seed}' for method in ['frozen','adapted'] for seed in seeds]
    ax.set(xticks=range(4),xticklabels=['Same GPU A','Same GPU B','Same GPU C','Different GPU'],yticks=range(len(labels)),yticklabels=labels,title='Fixed scene, prompt and noise seed 42\nGreen = success; red = failure')
    ax.tick_params(axis='y',labelsize=6);ax.axhline(len(seeds)-.5,color='black',linewidth=1)
    fig.tight_layout();fig.savefig(output/'repeatability_outcomes.png',dpi=180);fig.savefig(output/'repeatability_outcomes.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    output=Path(args.output).resolve()
    atomic(output/'finalizer_status.json',dict(stage='waiting_for_queue'))
    while True:
        status_path=output/'status.json'
        if status_path.exists():
            status=read(status_path)
            if status['stage'] in ['complete','failed']:break
        time.sleep(15)
    try:
        complete=status['stage']=='complete'
        plan=read(output/'plan.json')
        if sha(plan['latent_checkpoint'])!=plan['latent_sha256']:
            raise RuntimeError('Noise-head checkpoint changed during evaluation')
        summary=analyze(output,complete=complete)
        figures(output,summary)
        with (output/'REPORT.md').open('a') as stream:
            stream.write('\n## 图表\n\n![采样成功率与逐场景结果](sampling_results.png)\n\n![固定输入重复结果](repeatability_outcomes.png)\n\n图表同时保存为 PDF，便于导出。误差条按每个种子的 25 个场景计算；同场景重复运行不作为独立场景。\n')
        atomic(output/'finalizer_status.json',dict(stage='complete' if complete else 'partial_queue_failed',
            report=str(output/'REPORT.md'),analysis=str(output/'analysis.json'),
            completed_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())))
        print('FINAL_REPORT_WRITTEN',output/'REPORT.md',flush=True)
    except BaseException:
        import traceback
        atomic(output/'finalizer_status.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
