"""Auditable smoke checks and LaTeX tables made exclusively from real outputs."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from .common import HERE, RUN, atomic_json, atomic_jsonl, fingerprint, load_jsonl, protocol
from .generation import condition
from .scoring import generation_rows, merged_scores
from .modelio import load_tokenizer, make_watermark
from .evaluate import metrics, bootstrap
from colorfp_experiments.metrics import calibrate


def mean_std(values, scale=1.):
    values = np.asarray(values, dtype=float)*scale
    return f'{values.mean():.2f} $\\pm$ {values.std(ddof=1):.2f}' if len(values)>1 else f'{values[0]:.2f}'


def write_table(path, caption, columns, rows, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['% Generated from recorded thesis experiment outputs only.', '\\begin{table}[htbp]',
             '\\centering', '\\caption{'+caption+'}', '\\begin{tabular}{'+'l'+'c'*(len(columns)-1)+'}',
             '\\hline', ' & '.join(columns)+r' \\', '\\hline']
    lines += [' & '.join(map(str,row))+r' \\' for row in rows]
    lines += ['\\hline', '\\end{tabular}', '\\par\\smallskip', '{\\footnotesize '+note+'}', '\\end{table}', '']
    path.write_text('\n'.join(lines))


def plot_ablation(ablation,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=HERE/'figures';directory.mkdir(exist_ok=True)
    weights=cfg['ablation_weights']
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for variant,marker in [('fixed','o'),('prefix','s')]:
        runs=[ablation[variant+'/'+str(h)]['runs'] for h in weights]
        for axis,extract in [(axes[0],lambda r:r['macro_mean_ppl_ratio_to_plain']),
                             (axes[1],lambda r:100*r['test']['macro_f1'])]:
            values=np.array([[extract(r) for r in rows] for rows in runs])
            axis.errorbar(weights,values.mean(axis=1),yerr=values.std(axis=1,ddof=1) if values.shape[1]>1 else None,
                          marker=marker,capsize=3,label='ColorFP('+variant+')')
    for axis in axes:
        axis.set_xlabel('Active bits h (k = 8)');axis.set_xticks(weights);axis.grid(alpha=.25);axis.legend()
    axes[0].set_ylabel('Source PPL / matched plain PPL')
    axes[1].set_ylabel('5-class Macro-F1 (%)');axes[1].set_ylim(0,100)
    fig.tight_layout();fig.savefig(directory/'effective_bits.pdf');fig.savefig(directory/'effective_bits.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for axis,name in zip(axes.flat,cfg['models']):
        for variant,marker in [('fixed','o'),('prefix','s')]:
            values=np.array([[r['token_weighted_source_ppl_by_model'][variant][name]
                              for r in ablation[variant+'/'+str(h)]['runs']] for h in weights])
            axis.errorbar(weights,values.mean(axis=1),yerr=values.std(axis=1,ddof=1) if values.shape[1]>1 else None,
                          marker=marker,capsize=2,label=variant)
        controls=[r['token_weighted_source_ppl_by_model']['plain'][name] for r in ablation['fixed/4']['runs']]
        axis.axhline(np.mean(controls),linestyle='--',color='gray',label='plain')
        axis.set_title(name);axis.set_xlabel('Active bits h');axis.set_ylabel('Source PPL');axis.grid(alpha=.25)
    axes.flat[-1].axis('off');axes.flat[0].legend();fig.tight_layout()
    fig.savefig(directory/'effective_bits_ppl_by_model.pdf');fig.savefig(directory/'effective_bits_ppl_by_model.png',dpi=200);plt.close(fig)


def smoke_audit(root):
    cfg = protocol(); torch.set_num_threads(1); report = {}
    for candidate, spec in cfg['models'].items():
        tok = load_tokenizer(spec)
        for variant in ['plain','fixed','prefix']:
            detector = make_watermark(candidate, 'prefix' if variant=='prefix' else 'fixed', tokenizer=tok)
            path = Path(root)/'partitions'/condition(variant,4)/(candidate+'.json')
            if json.loads(path.read_text())['partition_id'] != detector.utils.partition_id:
                raise ValueError('CPU/GPU partition identities disagree')
            directory = Path(root)/'generations'/candidate/condition(variant,4)/'2026/val'
            rows = [row for p in sorted(directory.glob('batch_*.jsonl')) for row in load_jsonl(p)]
            if len(rows)!=2 or {r['domain'] for r in rows}!={'QA','Writing'}:
                raise ValueError('Incomplete two-domain smoke corpus: '+candidate+' '+variant)
            entries = []
            for row in rows:
                if not row['text'].strip() or not math.isfinite(row['source_ppl']['ppl']):
                    raise ValueError('Empty/nonfinite smoke output')
                result = detector.detect_watermark(row['text'])
                if sum(result['color_counts'])+result['background_count'] != result['num_tokens']:
                    raise ValueError('Color count conservation failed')
                entries.append({'sample_id':row['sample_id'],'text_sha256':row['text_sha256'],
                    'text':row['text'],'prompt_tokens':len(row['prompt_token_ids']),
                    'generated_tokens':len(row['generated_token_ids']),
                    'source_ppl':row['source_ppl'],'detector_result':result})
            report[candidate+'/'+variant] = entries
    atomic_json(HERE/'results/smoke_audit.json', report)
    print('SMOKE_AUDIT_OK',len(report),'model/condition pairs',flush=True)
    return report


def report(root):
    cfg = protocol(); audit = json.loads((HERE/'data/manifest.json').read_text())
    summary = json.loads((Path(root)/'results/summary.json').read_text())
    table_root = HERE/'tables'
    main = []
    for variant in ['fixed','prefix']:
        values = [summary['aggregate'][f'{variant}_h4/{s}'] for s in ['3','5']]
        main.append(['ColorFP('+variant+')', *[f'{v["macro_f1_mean"]*100:.2f} $\\pm$ {v["macro_f1_std"]*100:.2f}' for v in values]])
    write_table(table_root/'main_colorfp.tex', 'Modern-model attribution on authentic task inputs.',
                ['Method','3 classes','5 classes'],main,
                'Macro-F1 (\\%), mean $\\pm$ sample standard deviation over three generation seeds. Rejections count as errors. No human class is included.')
    ood = []
    for variant in ['fixed','prefix']:
        for setting in ['3','5']:
            entries = [summary['per_seed'][f'{variant}_h4/{setting}/{s}'] for s in cfg['generation_seeds']]
            for direction in ['QA2W','W2QA']:
                data = [e['ood'][direction] for e in entries]
                ood.append(['ColorFP('+variant+')',setting,direction,
                            mean_std([d['target_matched_id']['macro_f1'] for d in data],100),
                            mean_std([d['target_test']['macro_f1'] for d in data],100),
                            mean_std([d['relative_f1_change_percent'] for d in data]) if all(d['relative_f1_change_percent'] is not None for d in data) else '--'])
    write_table(table_root/'ood_colorfp.tex','Domain transfer with source-domain calibration only.',
                ['Method','Classes','Direction','Target ID','OOD','Relative change (\\%)'],ood,
                'Target ID calibrates on target validation inputs; OOD calibrates only on source validation inputs. Both use identical target test texts. This is a new thesis benchmark.')
    lengths = defaultdict(list)
    for variant in ['plain','fixed','prefix']:
        for seed in cfg['generation_seeds']:
            for row in generation_rows(root,variant,4,seed,'test'):
                lengths[variant+'/'+row['source']].append({'words':len(row['text'].split()),
                    'source_tokens':len(row['generated_token_ids']),'hit_max':row['hit_max_new_tokens']})
    for row in load_jsonl(HERE/'data/groups/test.jsonl'):
        lengths['human/'+row['source']].append({'words':len(row['human_reference'].split())})
    length_report = {k:{'n':len(v),'mean_words':float(np.mean([r['words'] for r in v])),
                        'min_words':min(r['words'] for r in v),'max_words':max(r['words'] for r in v),
                        'hit_max_new_tokens':sum(r.get('hit_max',False) for r in v)} for k,v in lengths.items()}
    atomic_json(HERE/'results/length_audit.json',length_report)
    if not summary['complete_ablation']:
        return
    # Every h, including h=4 and the plain PPL control, uses the same held-out
    # groups. Full-main h=4 metrics must not be compared with smaller h subsets.
    report_ablation(root)


def report_ablation(root):
    cfg = protocol()
    audit = json.loads((HERE/'data/manifest.json').read_text())
    table_root = HERE/'tables'
    ablation = {}; rows_tex = []
    for variant in ['fixed','prefix']:
        for h in cfg['ablation_weights']:
            book = audit['codebooks'][str(h)]; runs = []; predictions = []; ratios_per_seed = []
            for seed in cfg['generation_seeds'][:1]:
                val = [r for r in merged_scores(root,variant,h,variant,seed,'val') if r['group_id'] in audit['ablation_groups']['val']]
                test = [r for r in merged_scores(root,variant,h,variant,seed,'test') if r['group_id'] in audit['ablation_groups']['test']]
                tau,curve = calibrate(val,book,cfg['threshold_grid'])
                result,pred = metrics(test,book,tau); predictions.append(pred)
                per_model = {}
                for corpus in [variant,'plain']:
                    totals = {n:[0.,0] for n in cfg['models']}
                    for row in generation_rows(root,corpus,h if corpus==variant else 4,seed,'test'):
                        if row['group_id'] in audit['ablation_groups']['test']:
                            totals[row['model_id']][0] += row['source_ppl']['nll_sum']
                            totals[row['model_id']][1] += row['source_ppl']['scored_tokens']
                    per_model[corpus] = {n:math.exp(nll/count) for n,(nll,count) in totals.items()}
                ratios = {n:per_model[variant][n]/per_model['plain'][n] for n in cfg['models']}
                mean_ratio = float(np.mean(list(ratios.values())));ratios_per_seed.append(mean_ratio)
                runs.append({'seed':seed,'threshold':tau,'calibration_curve':curve,'test':result,
                             'token_weighted_source_ppl_by_model':per_model,'ppl_ratio_to_plain_by_model':ratios,
                             'macro_mean_ppl_ratio_to_plain':mean_ratio})
                atomic_jsonl(Path(root)/'results/paired_ablation'/variant/str(h)/str(seed)/'predictions.jsonl',pred)
            key = variant+'/'+str(h)
            ablation[key] = {'runs':runs,**bootstrap(predictions,list(book),cfg['bootstrap_replicates'])}
            rows_tex.append(['ColorFP('+variant+')',h,mean_std([r['test']['macro_f1'] for r in runs],100),mean_std(ratios_per_seed)])
    atomic_json(HERE/'results/paired_ablation.json',ablation)
    write_table(table_root/'ablation_colorfp.tex','Effective-bit ablation on matched task groups.',
                ['Method','$h$','5-class Macro-F1 (\\%)','PPL/plain'],rows_tex,
                'Generation seed 2026. All $h=1,\\ldots,7$ use identical validation/test groups and $k=8$. PPL is token-weighted within each source model; the final column averages per-model ratios to matched plain controls. Absolute PPL values for different tokenizers are not pooled.')
    plot_ablation(ablation,cfg)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir',default=str(RUN));parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--ablation-only',action='store_true')
    args=parser.parse_args()
    smoke_audit(args.run_dir) if args.smoke else report_ablation(args.run_dir) if args.ablation_only else report(args.run_dir)
