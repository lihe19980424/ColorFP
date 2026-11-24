"""Publication artifacts for measured PPL and attribution, with group bootstrap."""
from provenance.paths import resolve_config
import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from colorfp_experiments.data import atomic_json,load_jsonl
from colorfp_experiments.metrics import classification_metrics


def bootstrap(rows,labels,repeats,seed):
    groups={}
    for r in rows:groups.setdefault(r['group_id'],[]).append(r)
    keys=sorted(groups);rng=np.random.default_rng(seed);ppl=[];f1=[]
    for _ in range(repeats):
        selected=[r for i in rng.integers(0,len(keys),len(keys)) for r in groups[keys[i]]]
        f1.append(classification_metrics([r['model_id'] for r in selected],[r['prediction'] for r in selected],labels)['macro_f1'])
        means=[]
        for label in labels:
            data=[r for r in selected if r['model_id']==label]
            means.append(sum(r['ppl']['nll_sum'] for r in data)/sum(r['ppl']['scored_tokens'] for r in data))
        ppl.append(math.exp(np.mean(means)))
    return {'ppl_ci95':np.quantile(ppl,[.025,.975]).tolist(),'f1_ci95':np.quantile(f1,[.025,.975]).tolist(),
            'resampling_unit':'prompt group (all model outputs jointly)','replicates':repeats}


def plot(root,publish=False):
    root=Path(root);summary=json.loads((root/'summary.json').read_text());cfg=resolve_config(summary['config'])
    if publish and 'smoke' in cfg['version']:raise ValueError('Cannot publish smoke outputs as formal paper figures')
    baseline=summary['baseline']['test']['macro_geometric_ppl'];figures=root/'figures';figures.mkdir(exist_ok=True)
    records=[];intervals={}
    for h in cfg['active_bits']:
        for method in ['fixed','prefix']:
            key=f'{method}_h{h}';r=summary['conditions'][key]
            rows=load_jsonl(root/'results'/key/'test_predictions.jsonl')
            ci=bootstrap(rows,list(cfg['models']),cfg['bootstrap_replicates'],cfg['seed']+h)
            intervals[key]=ci
            records.append({'method':method,'total_bits':8,'active_bits':h,'ppl':r['ppl']['macro_geometric_ppl'],
                 'ppl_ratio_vs_unwatermarked':r['ppl']['macro_geometric_ppl']/baseline,
                 'macro_f1_percent':100*r['test']['macro_f1'],'accuracy_percent':100*r['test']['accuracy'],
                 'test_n':r['test']['num_samples'],'threshold':r['threshold'],
                 'ppl_ci_low':ci['ppl_ci95'][0],'ppl_ci_high':ci['ppl_ci95'][1],
                 'f1_ci_low_percent':100*ci['f1_ci95'][0],'f1_ci_high_percent':100*ci['f1_ci95'][1]})
    atomic_json(root/'confidence_intervals.json',intervals)
    with (root/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    def panel(ax,which):
        for method,color,marker in [('prefix','#d97706','s'),('fixed','#1764a0','o')]:
            rows=sorted([r for r in records if r['method']==method],key=lambda r:r['active_bits'])
            xs=[r['active_bits'] for r in rows]
            ys=[r['ppl'] if which=='ppl' else r['macro_f1_percent'] for r in rows]
            lower=[r['ppl_ci_low'] if which=='ppl' else r['f1_ci_low_percent'] for r in rows]
            upper=[r['ppl_ci_high'] if which=='ppl' else r['f1_ci_high_percent'] for r in rows]
            ax.plot(xs,ys,color=color,marker=marker,label=f'ColorFP({method})',linewidth=1.7)
            ax.fill_between(xs,lower,upper,color=color,alpha=.12,linewidth=0)
        if which=='ppl':ax.axhline(baseline,color='#777777',linestyle='--',label='Unwatermarked reference',linewidth=1)
        ax.axvline(4,color='#777777',linestyle=':',linewidth=1)
        ax.set_xticks(cfg['active_bits']);ax.set_xlabel('Active bits h (total k = 8)');ax.grid(alpha=.2)
        if which=='ppl':ax.set_ylabel('Source-model PPL (geometric mean)')
        else:ax.set_ylabel('Attribution Macro-F1 (%)');ax.set_ylim(0,102)
        ax.legend(fontsize=8,frameon=False)
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.8),layout='constrained')
    panel(axes[0],'ppl');panel(axes[1],'f1');axes[0].set_title('(a) Text quality');axes[1].set_title('(b) Model attribution')
    for extension in ['pdf','svg','png']:fig.savefig(figures/f'fig4ab_effective_bits.{extension}',dpi=250)
    plt.close(fig)
    for which,name in [('ppl','fig4a_ppl'),('f1','fig4b_f1')]:
        fig,ax=plt.subplots(figsize=(5.2,3.8),layout='constrained');panel(ax,which)
        for extension in ['pdf','svg','png']:fig.savefig(figures/f'{name}.{extension}',dpi=250)
        plt.close(fig)
    lines=['# ColorFP effective-bit ablation (k=8)','','Measured curves only; no monotonicity or optimum is imposed.','','| Method | Active bits | PPL | PPL / unwatermarked | Macro-F1 (%) | Accuracy (%) | tau |','|---|---:|---:|---:|---:|---:|---:|']
    for r in records:lines.append(f'| {r["method"]} | {r["active_bits"]} | {r["ppl"]:.3f} | {r["ppl_ratio_vs_unwatermarked"]:.3f} | {r["macro_f1_percent"]:.2f} | {r["accuracy_percent"]:.2f} | {r["threshold"]:.2f} |')
    lines += ['',f'Unwatermarked source-model geometric PPL: {baseline:.3f}.',
              'Shading: 95% prompt-group bootstrap intervals; single generation seed, not seed-to-seed uncertainty.',
              'All candidate tokenizers are evaluated; no true-label tokenizer routing. Thresholds selected on val only.',
              'PPL is a model-based quality proxy, not a guarantee of human-rated fluency. Models/tokenizers differ, so per-model PPL is also preserved in summary.json.',
              'Continuation protocol, model identities, codebook selection, prefix boundary handling and differences are documented in README.md.','']
    (root/'RESULTS.md').write_text('\n'.join(lines))
    if publish:
        target=Path(__file__).resolve().parents[1]/'paper/figures/colorfp_ablation';target.mkdir(parents=True,exist_ok=True)
        for p in figures.iterdir():shutil.copyfile(p,target/p.name)
        tex=target.parents[1]/'tables/colorfp_effective_bits_fig4ab.tex'
        tex.parent.mkdir(parents=True,exist_ok=True)
        tex.write_text('\n'.join([r'\begin{figure*}[t]',r'\centering',
            r'\includegraphics[width=\textwidth]{figures/colorfp_ablation/fig4ab_effective_bits.pdf}',
            r'\caption{Fixed-width ($k=8$) constant-weight fingerprint ablation. (a) Perplexity under the corresponding unwatermarked source model (geometric macro mean). (b) Held-out model-attribution Macro-F1. All generation parameters are fixed across weights; thresholds are calibrated on validation prompts only. Shading indicates 95\% prompt-group bootstrap intervals. The vertical line marks $h=4$ as a reference, not a presupposed optimum. Continuation-protocol reproduction.}',
            r'\label{fig:colorfp_effective_bits_reproduced}',r'\end{figure*}','']))
    print('Created',figures,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run-dir',required=True);p.add_argument('--publish-paper-assets',action='store_true')
    a=p.parse_args();plot(a.run_dir,a.publish_paper_assets)
