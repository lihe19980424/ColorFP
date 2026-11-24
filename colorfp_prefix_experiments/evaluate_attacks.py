"""Full paired-cohort attack metrics with validation-locked thresholds."""
from provenance.paths import resolve_config
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from colorfp_experiments.data import atomic_json,atomic_jsonl,fingerprint,load_jsonl
from colorfp_experiments.metrics import predict,classification_metrics
from colorfp_experiments.run import load_tokenizer
from colorfp_experiments import run as core
from . import adapter
from .attacks import BASE,source_root,source_rows,sha

HERE=Path(__file__).resolve().parent
FIXED_WATERMARK=core.make_watermark


def score_variant(variant):
    torch.set_num_threads(1)
    root=BASE/variant;manifest=json.loads((root/'manifest.json').read_text())
    rows=load_jsonl(root/'samples.jsonl')
    if fingerprint(rows)!=manifest['source_samples_sha256']:raise ValueError('Changed attack source samples')
    current,_,_=source_rows(variant)
    if fingerprint(rows)!=fingerprint(current):raise ValueError('Source generation changed after attacks')
    parent=source_root(variant);cfg=resolve_config(json.loads((parent/'manifest.json').read_text())['config'])
    tokenizers={m:load_tokenizer(cfg['models'][m]) for m in cfg['models']}
    summary={}
    for setting in ['3','5']:
        maker=FIXED_WATERMARK if variant=='fixed' else adapter.make_watermark
        detectors={m:maker(cfg,setting,m,tokenizers[m]) for m in cfg['fingerprints'][setting]}
        partitions={m:d.utils.partition_id for m,d in detectors.items()}
        for m in detectors:
            expected=json.loads((parent/'partitions'/setting/(m+'.json')).read_text())['partition_id']
            if expected!=partitions[m]:raise ValueError('Detector/generator partition mismatch')
        threshold=json.loads((parent/'results'/setting/'metrics.json').read_text())['threshold']
        clean={}
        for r in load_jsonl(parent/'scores'/setting/'test.jsonl'):clean[(r['group_id'],r['model_id'])]=r
        for kind in ['clean','substitution','paraphrase']:
            output=[]
            for i,r in enumerate([s for s in rows if s['setting']==setting]):
                failed=False
                if kind=='clean':
                    scored=clean[(r['group_id'],r['model_id'])]
                    if scored['text_sha256']!=r['text_sha256']:raise ValueError('Clean score text mismatch')
                    scores=scored['scores'];text_sha=r['text_sha256']
                    if any(scores[m]['partition_id']!=partitions[m] for m in detectors):raise ValueError('Clean partition mismatch')
                else:
                    attack=json.loads((root/kind/(r['id']+'.json')).read_text())
                    if attack['source_text_sha256']!=r['text_sha256'] or attack['run_id']!=manifest['run_id']:raise ValueError('Stale attack text')
                    if attack['attacked_text_sha256']!=hashlib.sha256(attack['text'].encode()).hexdigest():raise ValueError('Corrupt attacked text')
                    failed=attack['attack_status']!='complete';text_sha=attack['attacked_text_sha256']
                    path=root/'score_cache'/setting/kind/(r['id']+'.json')
                    if path.exists():
                        cache=json.loads(path.read_text())
                        if cache['text_sha256']!=text_sha or cache['partitions']!=partitions:raise ValueError('Stale attacked-text scores')
                        scores=cache['scores']
                    else:
                        scores={}
                        for name,d in detectors.items():
                            result=d.detect_watermark(attack['text'])
                            scores[name]={key:result[key] for key in ['z_scores','color_counts','num_tokens','sufficient_evidence','partition_id']}
                        atomic_json(path,{'text_sha256':text_sha,'partitions':partitions,'scores':scores,
                                         'source_attack_run_id':manifest['run_id']})
                prediction='__insufficient_evidence__' if failed else predict(scores,cfg['fingerprints'][setting],threshold)
                output.append({'id':r['id'],'variant':variant,'setting':setting,'group_id':r['group_id'],
                   'model_id':r['model_id'],'source':r['source'],'condition':kind,'prediction':prediction,
                   'threshold':threshold,'attack_failed':failed,'text_sha256':text_sha})
            atomic_jsonl(root/'evaluated'/setting/(kind+'.jsonl'),output)
            summary[(setting,kind)]=output
            print('SCORED',variant,setting,kind,len(output),flush=True)
    return variant


def paired_bootstrap(arms,labels,repeats=500):
    groups=sorted({r['group_id'] for r in arms['fixed']['clean']});rng=np.random.default_rng(2026)
    indices={v:{c:{g:[r for r in rows if r['group_id']==g] for g in groups} for c,rows in cs.items()} for v,cs in arms.items()}
    values={c:[] for c in ['clean','substitution','paraphrase']}
    for _ in range(repeats):
        selected=[groups[i] for i in rng.integers(0,len(groups),len(groups))]
        for condition in values:
            scores={}
            for arm in arms:
                rows=[r for g in selected for r in indices[arm][condition][g]]
                scores[arm]=classification_metrics([r['model_id'] for r in rows],[r['prediction'] for r in rows],labels)['macro_f1']
            other=next(v for v in scores if v!='fixed');values[condition].append(scores[other]-scores['fixed'])
    return {c:{'prefix_minus_fixed_macro_f1_ci95':np.quantile(v,[.025,.975]).tolist(),
               'unit':'paired prompt group','replicates':repeats} for c,v in values.items()}


def main():
    from concurrent.futures import ProcessPoolExecutor
    variants=['fixed','prefix_onebit','prefix_half']
    for v in variants:
        p=adapter.STATUS/(v+'_attacks.json')
        if not p.exists() or json.loads(p.read_text())['phase']!='complete':raise ValueError('Attack generation incomplete')
    for v in ['prefix_onebit','prefix_half']:
        p=adapter.STATUS/(v+'_clean.json')
        if not p.exists() or json.loads(p.read_text())['phase']!='complete':raise ValueError('Clean validation thresholds not locked')
    # Separate independent CPU detectors, no LLM/API inference at this stage.
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(score_variant,variants))
    report={'protocol':'full-paired-watermarked-test-cohorts','pilot_only':False,'comparisons':{}}
    for other in ['prefix_onebit','prefix_half']:
        report['comparisons'][other]={}
        for setting in ['3','5']:
            sources={v:load_jsonl(BASE/v/'samples.jsonl') for v in ['fixed',other]}
            group_sets={v:{r['group_id'] for r in rows if r['setting']==setting} for v,rows in sources.items()}
            groups=group_sets['fixed']&group_sets[other]
            if not groups:raise ValueError('No complete paired groups')
            cfg=resolve_config(json.loads((source_root(other)/'manifest.json').read_text())['config']);labels=list(cfg['fingerprints'][setting])
            arms={};metrics={}
            for v in ['fixed',other]:
                arms[v]={};metrics[v]={}
                for condition in ['clean','substitution','paraphrase']:
                    rows=[r for r in load_jsonl(BASE/v/'evaluated'/setting/(condition+'.jsonl')) if r['group_id'] in groups]
                    if len(rows)!=len(groups)*len(labels):raise ValueError('Incomplete paired class groups')
                    if len({(r['group_id'],r['model_id']) for r in rows})!=len(rows):raise ValueError('Duplicate paired sample')
                    arms[v][condition]=rows
                    m=classification_metrics([r['model_id'] for r in rows],[r['prediction'] for r in rows],labels)
                    m['attack_failures']=sum(r['attack_failed'] for r in rows)
                    metrics[v][condition]=m
                base=metrics[v]['clean']['macro_f1']
                for condition in ['substitution','paraphrase']:
                    metrics[v][condition]['relative_change_vs_paired_clean_percent']=100*(metrics[v][condition]['macro_f1']/base-1) if base else None
            # Pair identity is group+source-model+prompt, never identical generated text.
            lookup={(r['group_id'],r['model_id']):r for r in sources['fixed'] if r['setting']==setting}
            for r in sources[other]:
                if r['setting']==setting and r['group_id'] in groups:
                    if lookup[(r['group_id'],r['model_id'])]['prompt_sha256']!=r['prompt_sha256']:raise ValueError('Mismatched paired prompts')
            result={'classes':int(setting),'paired_groups':len(groups),'paired_samples_per_condition':len(groups)*len(labels),
              'group_ids':sorted(groups),'excluded_unpaired_groups':{v:sorted(g-groups) for v,g in group_sets.items()},
              'metrics':metrics,'paired_intervals':paired_bootstrap(arms,labels)}
            # Distinguish text-edit failures from detector errors. Keep the full
            # attempted-cohort report above, and also expose genuine attack-time
            # attribution on common groups where every edit in both arms exists.
            valid_only={}
            for condition in ['substitution','paraphrase']:
                bad={r['group_id'] for v in arms for r in arms[v][condition] if r['attack_failed']}
                valid_groups=groups-bad
                entry={'valid_groups':sorted(valid_groups),'excluded_edit_failure_groups':sorted(bad),
                       'n_per_arm':len(valid_groups)*len(labels),'metrics':{}}
                for v in arms:
                    entry['metrics'][v]={}
                    for c in ['clean',condition]:
                        rows=[r for r in arms[v][c] if r['group_id'] in valid_groups]
                        entry['metrics'][v][c]=classification_metrics([r['model_id'] for r in rows],
                            [r['prediction'] for r in rows],labels) if rows else None
                valid_only[condition]=entry
            result['successful_edit_group_comparisons']=valid_only
            report['comparisons'][other][setting]=result
    report['source_attack_manifest_sha256']={v:sha(BASE/v/'manifest.json') for v in variants}
    report['evaluation_code_sha256']=sha(__file__)
    atomic_json(BASE/'summary.json',report)
    atomic_json(BASE/'VALIDATION_REPORT.json',{'full_cohorts_verified':True,'thresholds_from_clean_validation_only':True,
       'pair_group_source_model_prompt_identity_verified':True,'no_attack_outcome_filtering':True,
       'failed_attacks_retained_as_failures':True,'all_metrics_from_saved_predictions':True})


if __name__=='__main__':main()
