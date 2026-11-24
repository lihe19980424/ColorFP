"""Export all supported settings and mark pending/unsupported cells explicitly."""
import json
from pathlib import Path
from colorfp_experiments.data import atomic_json

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
METHODS=['sniffer','t5_sentinel','seqxgpt','dna_wscore','dna_bscore','poger','colorfp','prefix_onebit','prefix_half']
NAMES={'sniffer':'Sniffer','t5_sentinel':'T5-Sentinel','seqxgpt':'SeqXGPT','dna_wscore':'DNA-GPT White',
       'dna_bscore':'DNA-GPT Black','poger':'POGER','colorfp':'ColorFP(fixed)',
       'prefix_onebit':'ColorFP(prefix, 1-bit)','prefix_half':'ColorFP(prefix, matched)'}
PARENTS={'sniffer':'poger8_blackbox_seed2026','t5_sentinel':'poger8_seed2026',
         'seqxgpt':'poger8_blackbox_seed2026','poger':'poger8_official_features_seed2026'}


def read(path):return json.loads(path.read_text()) if path.exists() else None

def fmt(x):return '--' if x is None else f'{100*x:.2f}'


def main():
    rows=[]
    for method in METHODS:
        for k in ([3,5] if method.startswith('prefix_') else [3,5,8]):
            row={'method':method,'classes':k,'status':'pending','macro_f1':None,'accuracy':None,'QA2W':None,'W2QA':None}
            if k==8 and method in ['dna_wscore','dna_bscore','colorfp']:
                row.update(status='unsupported_original_setting',reason='Human/source-model access or generation-time watermark unavailable for original POGER eight classes.')
            elif method in ['dna_wscore','dna_bscore']:
                p=HERE/f'runs/dna_gpt_{k}class';d=read(p/'metrics.json')
                if d:
                    key=method.removeprefix('dna_');m=d['all'][key]
                    preds=[json.loads(s) for s in (p/'predictions.jsonl').open()]
                    row.update(status='complete',macro_f1=m['macro_f1'],accuracy=sum(r['label']==r['predictions'][key] for r in preds)/len(preds),test_n=m['n'])
            elif method.startswith('prefix_'):
                p=ROOT/f'colorfp_prefix_experiments/runs/{method}_seed2026'
                d=read(p/'results/summary.json');o=read(p/'ood/summary.json')
                if d:
                    m=d[str(k)]['test'];row.update(status='main_complete_ood_pending',macro_f1=m['macro_f1'],accuracy=m['accuracy'],test_n=m['num_samples'])
                    if o:
                        directions=o['settings'][str(k)]['directions']
                        row.update(status='complete',QA2W=directions['QA2W']['target_test']['macro_f1'],W2QA=directions['W2QA']['target_test']['macro_f1'])
            elif method=='colorfp':
                d=read(ROOT/'colorfp_experiments/runs/poger_prefix50_seed2026/results/summary.json')
                o=read(ROOT/'colorfp_experiments/runs/poger_ood_prefix50_seed2026/summary.json')
                m=d[str(k)]['test'];directions=o['settings'][str(k)]['directions']
                row.update(status='complete',macro_f1=m['macro_f1'],accuracy=m['accuracy'],test_n=m['num_samples'],
                           QA2W=directions['QA2W']['target_test']['macro_f1'],W2QA=directions['W2QA']['target_test']['macro_f1'])
            else:
                p=(ROOT/f'baseline_experiments/{method}/runs/{PARENTS[method]}' if k==8 else HERE/f'runs/{method}_{k}class')
                d=read(p/'results/summary.json')
                if d:
                    m=d['in_distribution']['test'];row.update(status='complete',macro_f1=m['macro_f1'],accuracy=m['accuracy'],
                          test_n=m['num_samples'],QA2W=d['QA2W']['test']['macro_f1'],W2QA=d['W2QA']['test']['macro_f1'])
            attack=read(HERE/f'runs/attack_pilot/results/{method}_{k}class/metrics.json')
            if attack:row['attack_pilot']=attack
            rows.append(row)
    out=HERE/'results';out.mkdir(exist_ok=True)
    atomic_json(out/'summary.json',{'rows':rows,'warning':'Original POGER eight-class unavailable for DNA and ColorFP; no surrogate scores fabricated.'})
    lines=['# Additional classification settings and attack pilot','','All numbers are local runs. No averaging of eight-class class columns to represent retraining.','','| Method | Classes | ID Macro-F1 (%) | ID accuracy (%) | QA→Writing F1 (%) | Writing→QA F1 (%) | Status |','|---|---:|---:|---:|---:|---:|---|']
    for r in rows:lines.append(f'| {NAMES[r["method"]]} | {r["classes"]} | {fmt(r["macro_f1"])} | {fmt(r["accuracy"])} | {fmt(r["QA2W"])} | {fmt(r["W2QA"])} | {r["status"]} |')
    lines+=['','## Paired attack pilot','','Two predeclared test groups, one QA and one Writing. Accuracy and macro F1 in %. Results are not full test-set estimates.','','| Method | Classes | N per condition | Clean Acc / F1 | Substitution Acc / F1 | Paraphrase Acc / F1 |','|---|---:|---:|---|---|---|']
    attack_rows=[]
    for r in rows:
        if 'attack_pilot' not in r:continue
        m=r['attack_pilot']['metrics'];values=[f'{fmt(m.get(v,{}).get("accuracy"))} / {fmt(m.get(v,{}).get("macro_f1"))}' for v in ['clean','substitution','paraphrase']]
        lines.append(f'| {NAMES[r["method"]]} | {r["classes"]} | {m["clean"]["num_samples"]} | '+' | '.join(values)+' |')
        attack_rows.append((r,m))
    lines+=['','POGER attacked-text features are unavailable: clean probabilities must not be reused after editing. No paid API calls.','ColorFP uses separate watermarked continuations; the baseline corpus is original unwatermarked text.','Substitution modifies floor(0.30*T) original RoBERTa BPE positions with nonidentity MLM predictions; DIPPER rewrites full text.','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    tables=ROOT/'paper/tables';tables.mkdir(exist_ok=True)
    tex=[r'% Requires booktabs,graphicx. Auto-generated local results; no paper values.',r'\begin{table*}[t]',r'\centering\small',
         r'\caption{Additional class settings. F1 and accuracy in percent. Class definitions and text protocols differ across methods.}',
         r'\label{tab:additional_class_settings}',r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrr}',r'\toprule',
         r'Method & Classes & ID Macro-F1 & ID Accuracy & QA$\to$Writing F1 & Writing$\to$QA F1 \\',r'\midrule']
    for r in rows:tex.append(' & '.join([NAMES[r['method']],str(r['classes']),fmt(r['macro_f1']),fmt(r['accuracy']),fmt(r['QA2W']),fmt(r['W2QA'])])+r' \\')
    tex += [r'\bottomrule\end{tabular}}',r'\par\footnotesize --: pending or unsupported; see the machine-readable summary for cell status. DNA-GPT uses $K=3$. DNA-GPT eight-class human attribution and generation-time watermarks for the original closed-source models are unavailable. ColorFP is a watermarked continuation protocol; baselines use original unwatermarked text. Prefix 1-bit uses $h=1$; matched prefix uses the same fingerprints and $h=\lceil k/2\rceil$ as fixed. POGER uses the authors\textquotesingle{} fixed seven-channel features.',r'\end{table*}','']
    (tables/'additional_class_settings.tex').write_text('\n'.join(tex).replace(r'authors\textquotesingle{}',"authors'"))
    tex=[r'\begin{table*}[t]',r'\centering\small',r'\caption{Paired pilot attacks: attribution accuracy and Macro-F1 (\%). Two test groups; not full-test estimates.}',
         r'\label{tab:attack_pilot}',r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrr}',r'\toprule',
         r'Method & Classes & $N$ & Clean Acc. & Clean F1 & Sub. Acc. & Sub. F1 & Para. Acc. & Para. F1 \\',r'\midrule']
    for r,m in attack_rows:
        cells=[NAMES[r['method']],str(r['classes']),str(m['clean']['num_samples'])]
        for v in ['clean','substitution','paraphrase']:cells.extend([fmt(m.get(v,{}).get('accuracy')),fmt(m.get(v,{}).get('macro_f1'))])
        tex.append(' & '.join(cells)+r' \\')
    tex += [r'\bottomrule\end{tabular}}',r'\par\footnotesize Substitution changes 30\% of original RoBERTa token positions, rounded down. Paraphrase uses local DIPPER. ColorFP has separate watermarked input. Full POGER attack evaluation requires freshly extracted attacked-text seven-model features and is not reported from stale clean features.',r'\end{table*}','']
    paired=tables/'prefix_fixed_paired_attacks.tex'
    if paired.exists():
        tex += [r'% Full-cohort paired ColorFP results are a separate table, not pilot estimates.',r'\input{tables/prefix_fixed_paired_attacks.tex}','']
    (tables/'attack_pilot.tex').write_text('\n'.join(tex))
    print('Exported',sum(r['status']=='complete' for r in rows),'complete class settings and',len(attack_rows),'attack settings.',flush=True)

if __name__=='__main__':main()
