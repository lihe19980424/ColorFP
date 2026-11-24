"""Refresh recent LaTeX tables from completed full runs, without placeholder scores."""
import json
from pathlib import Path
from colorfp_experiments.data import atomic_json
from . import adapter
from .attacks import BASE

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
NAMES={'fixed':'ColorFP(fixed)','prefix_onebit':'ColorFP(prefix, 1-bit)','prefix_half':'ColorFP(prefix, matched)'}
MODELS=['gpt2-xl','gpt-j-6b','Llama-2-13b-chat-hf','vicuna-13b-v1.5','alpaca-7b']


def load(path):return json.loads(path.read_text()) if path.exists() else None

def num(x):return '--' if x is None else f'{100*x:.2f}'


def change(x):return '--' if x is None else f'{x:+.2f}'


def main():
    rows=[];states={}
    for variant in ['fixed','prefix_onebit','prefix_half']:
        root=adapter.FIXED if variant=='fixed' else adapter.variant_root(variant)
        main_result=load(root/'results/summary.json')
        ood=load(adapter.FIXED_OOD/'summary.json') if variant=='fixed' else load(root/'ood/summary.json')
        for setting in ['3','5']:
            report=main_result.get(setting) if main_result else None
            row={'variant':variant,'classes':int(setting),'active_bits':1 if variant=='prefix_onebit' else (int(setting)+1)//2,
                 'status':'pending','metrics':report['test'] if report else None,
                 'threshold':report['threshold'] if report else None,'QA2W':None,'W2QA':None}
            if report:
                row['status']='main_complete_ood_pending'
                if ood:
                    row['QA2W']=ood['settings'][setting]['directions']['QA2W']['target_test']
                    row['W2QA']=ood['settings'][setting]['directions']['W2QA']['target_test'];row['status']='complete'
            rows.append(row)
    paired=load(BASE/'summary.json')
    out=HERE/'results';out.mkdir(exist_ok=True)
    atomic_json(out/'summary.json',{'main':rows,'paired_attacks':paired,'protocol':'full validation/test, paired by common prompt and source model'})
    lines=['# ColorFP prefix 完整主实验、OOD 与配对攻击','','主实验为 prefix h=1；matched 为与 fixed 使用相同半数码本的独立对照。原始提示词缺失，采用已确认的人类文本前50词续写协议。',
      '三分类完整验证／测试目标为795／396条，五分类为1325／660条；如预定拒答规则剔除整组，报告实际数量和审计，不在攻击后挑选样本。','',
      '| 方法 | 类别 | h | 测试N | Macro-F1 (%) | Accuracy (%) | Coverage (%) | QA→Writing F1 (%) | Writing→QA F1 (%) | 状态 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        m=r['metrics'] or {}
        lines.append(f'| {NAMES[r["variant"]]} | {r["classes"]} | {r["active_bits"]} | {m.get("num_samples","--")} | {num(m.get("macro_f1"))} | {num(m.get("accuracy"))} | {num(m.get("coverage"))} | {num((r["QA2W"] or {}).get("macro_f1"))} | {num((r["W2QA"] or {}).get("macro_f1"))} | {r["status"]} |')
    tables=ROOT/'paper/tables';tables.mkdir(exist_ok=True)
    tex=[r'\begin{table*}[t]',r'\centering\small',r'\caption{Full ColorFP continuation-protocol main and OOD results (F1 in \%). Prefix 1-bit is the paper variant; matched prefix is a separate equal-weight partition control.}',
        r'\label{tab:colorfp_prefix_full}',r'\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrrrr}',r'\toprule',
        r'Method & Classes & $h$ & GPT2-XL & GPT-J & LLaMA2 & Vicuna & Alpaca & Macro-F1 & QA$\to$Writing & Writing$\to$QA & Test $N$ \\',r'\midrule']
    for r in rows:
        m=r['metrics'] or {};classes=m.get('classes',{})
        cells=[NAMES[r['variant']],str(r['classes']),str(r['active_bits']),*[num(classes.get(name,{}).get('f1')) for name in MODELS],
               num(m.get('macro_f1')),num((r['QA2W'] or {}).get('macro_f1')),num((r['W2QA'] or {}).get('macro_f1')),str(m.get('num_samples','--'))]
        assert len(cells)==12;tex.append(' & '.join(cells)+r' \\')
    tex += [r'\bottomrule\end{tabular}}',r'\par\footnotesize -- denotes pending or excluded classes. Each threshold is selected on clean validation data, on source-domain validation only for OOD. Complete official groups are used subject to the predeclared generation filter. Rejections count as failures. Prefix detection skips only the first continuation token with unknown preceding prompt context.',r'\end{table*}','']
    (tables/'prefix_full_results.tex').write_text('\n'.join(tex))
    attack_tex=[r'\begin{table*}[t]',r'\centering\scriptsize',
        r'\caption{Full paired ColorFP attacks (\%). Each comparison uses common test prompt groups and source-model identities; failed attacks remain in the denominator. $\Delta$ is the relative F1 change from the paired clean cohort.}',
        r'\label{tab:colorfp_prefix_fixed_paired_attacks}',r'\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrrrrrr}',r'\toprule',
        r'Comparison & Method & Classes & $N$ & Clean F1 & Sub. F1 & $\Delta$ (\%) & Para. F1 & $\Delta$ (\%) & Clean Acc. & Sub. Acc. & Para. Acc. \\',r'\midrule']
    if paired:
        lines+=['','## 完整配对攻击','','同一对照内以相同提示词组和来源模型配对。原始生成文本因水印方案不同，不要求逐字相同。攻击后不删样本，不重新选择阈值。','',
              '| 比较 | 类别 | 方法 | N | 原文 F1 / Acc (%) | 替换 F1 / Acc (%) | 改写 F1 / Acc (%) | 攻击失败数 Sub / Para |',
              '|---|---:|---|---:|---|---|---|---|']
        for other,settings in paired['comparisons'].items():
            for setting,result in settings.items():
                for v,metrics in result['metrics'].items():
                    label='Paper h=1' if other=='prefix_onebit' else 'Matched h'
                    cells=[label,NAMES[v],setting,str(result['paired_samples_per_condition']),num(metrics['clean']['macro_f1']),
                        num(metrics['substitution']['macro_f1']),change(metrics['substitution']['relative_change_vs_paired_clean_percent']),
                        num(metrics['paraphrase']['macro_f1']),change(metrics['paraphrase']['relative_change_vs_paired_clean_percent']),
                        num(metrics['clean']['accuracy']),num(metrics['substitution']['accuracy']),num(metrics['paraphrase']['accuracy'])]
                    assert len(cells)==12;attack_tex.append(' & '.join(cells)+r' \\')
                    values=[num(metrics[k]['macro_f1'])+' / '+num(metrics[k]['accuracy']) for k in ['clean','substitution','paraphrase']]
                    lines.append('| '+label+' | '+setting+' | '+NAMES[v]+' | '+str(result['paired_samples_per_condition'])+' | '+' | '.join(values)+' | '+str(metrics['substitution']['attack_failures'])+' / '+str(metrics['paraphrase']['attack_failures'])+' |')
                lines+=['','成功编辑的共同整组对照（两种方案该组全部编辑成功，原始全量统计仍保留）：','',
                        '| 攻击 | 方法 | N | 同组干净 F1 / Acc (%) | 攻击后 F1 / Acc (%) |','|---|---|---:|---|---|']
                for condition,entry in result.get('successful_edit_group_comparisons',{}).items():
                    for v,ms in entry['metrics'].items():
                        clean=ms['clean'] or {};attacked=ms[condition] or {}
                        lines.append('| '+condition+' | '+NAMES[v]+' | '+str(entry['n_per_arm'])+' | '+
                            num(clean.get('macro_f1'))+' / '+num(clean.get('accuracy'))+' | '+
                            num(attacked.get('macro_f1'))+' / '+num(attacked.get('accuracy'))+' |')
    else:
        attack_tex.append(r'\multicolumn{12}{c}{Full-cohort attacks are running; numerical results are pending.} \\')
        lines+=['','完整配对攻击尚在运行，不以旧 pilot 分数填充。']
    attack_tex += [r'\bottomrule\end{tabular}}',r'\par\footnotesize Substitution changes floor($0.30T$) original RoBERTa BPE positions. Local batched DIPPER (lexical diversity 60, order diversity 0, bfloat16) rewrites the full text. Clean-validation thresholds are frozen. Paper prefix and fixed differ in active-bit count; matched prefix and fixed share their fingerprints and isolate the partition rule. This is a full attempted-cohort pipeline report: failed text edits receive no attribution credit. Pure detector metrics on common groups with successful edits, filtered unpaired groups, and all failure counts are additionally disclosed in the source report. This table is separate from the earlier two-group pilot.',r'\end{table*}','']
    (tables/'prefix_fixed_paired_attacks.tex').write_text('\n'.join(attack_tex))
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Updated prefix main/OOD and full paired attack tables.',flush=True)

if __name__=='__main__':main()
