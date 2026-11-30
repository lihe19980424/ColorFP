"""Evaluate edits with frozen clean-validation thresholds, retaining failures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
import multiprocessing
from pathlib import Path

import torch

from colorfp_experiments.metrics import classification_metrics, predict
from .common import HERE, RUN, atomic_json, atomic_jsonl, fingerprint, load_jsonl, protocol, sha, status
from .scoring import generation_rows
from .modelio import load_tokenizer, make_watermark
from .report import write_table, mean_std


def attack_rows(root,variant,seed,kind,ratio):
    source = generation_rows(root,variant,4,seed,'test'); result = []
    for row in source:
        path = Path(root)/'attacks'/variant/str(seed)/kind/str(ratio)/(fingerprint(row['sample_id'])+'.json')
        item = json.loads(path.read_text())
        if item['source_text_sha256'] != row['text_sha256'] or fingerprint(item['text']) != item['text_sha256']:
            raise ValueError('Attack checksum changed')
        result.append(item)
    return result


def score_candidate(candidate,root):
    cfg=protocol(); torch.set_num_threads(1);tok=load_tokenizer(cfg['models'][candidate])
    for variant in ['fixed','prefix']:
        detector=make_watermark(candidate,variant,tokenizer=tok)
        for seed in cfg['generation_seeds'][:1]:
            for kind in ['insertion','deletion','substitution']:
                for ratio in cfg['attack_ratios']:
                    rows=attack_rows(root,variant,seed,kind,ratio)
                    path=Path(root)/'attack_scores'/variant/str(seed)/kind/str(ratio)/(candidate+'.jsonl')
                    saved=load_jsonl(path) if path.exists() else [];cache={r['sample_id']:r for r in saved};output=[]
                    for i,row in enumerate(rows):
                        old=cache.get(row['sample_id'])
                        if old and old['text_sha256']==row['text_sha256'] and old.get('partition_id')==detector.utils.partition_id:
                            result=old
                        else:
                            started = time.perf_counter()
                            scores = detector.detect_watermark(row['text'])
                            elapsed = time.perf_counter() - started
                            result={'candidate_detection_seconds':elapsed,'sample_id':row['sample_id'],'text_sha256':row['text_sha256'],
                                    'partition_id':detector.utils.partition_id,
                                    'scores':scores}
                        output.append(result)
                        if (i+1)%100==0:atomic_jsonl(path,output)
                    atomic_jsonl(path,output)
                    status('attack_score_'+candidate,'scoring',variant=variant,seed=seed,kind=kind,ratio=ratio)
    return candidate


def evaluate(root):
    cfg=protocol();books=json.loads((HERE/'data/manifest.json').read_text())['codebooks']['4']
    clean=json.loads((Path(root)/'results/summary.json').read_text());results={};tables=[]
    for variant in ['fixed','prefix']:
        for setting,names in cfg['settings'].items():
            book={n:books[n] for n in names}
            for kind in ['insertion','deletion','substitution']:
                for ratio in cfg['attack_ratios']:
                    runs=[]
                    for seed in cfg['generation_seeds'][:1]:
                        rows=[r for r in attack_rows(root,variant,seed,kind,ratio) if r['model_id'] in book]
                        scores={n:{r['sample_id']:r for r in load_jsonl(Path(root)/'attack_scores'/variant/str(seed)/kind/str(ratio)/(n+'.jsonl'))} for n in names}
                        tau=clean['per_seed'][f'{variant}_h4/{setting}/{seed}']['threshold'];predictions=[]
                        for row in rows:
                            if row['attack_status']!='complete':
                                prediction='__insufficient_evidence__'
                            else:
                                per_model={n:scores[n][row['sample_id']] for n in names}
                                if any(v['text_sha256']!=row['text_sha256'] for v in per_model.values()):raise ValueError('Stale attack score')
                                prediction=predict({n:v['scores'] for n,v in per_model.items()},book,tau)
                            predictions.append({'sample_id':row['sample_id'],'group_id':row['group_id'],
                                'model_id':row['model_id'],'attack_status':row['attack_status'],'prediction':prediction})
                        result=classification_metrics([r['model_id'] for r in rows],[r['prediction'] for r in predictions],names)
                        runs.append({'seed':seed,'threshold':tau,'test':result,'attack_failures':sum(r['attack_status']!='complete' for r in rows)})
                        atomic_jsonl(Path(root)/'results/attacks'/variant/setting/str(seed)/kind/str(ratio)/'predictions.jsonl',predictions)
                    results[f'{variant}/{setting}/{kind}/{ratio}']=runs
                    tables.append(['ColorFP('+variant+')',setting,kind,int(100*ratio),mean_std([r['test']['macro_f1'] for r in runs],100),mean_std([r['test']['accuracy'] for r in runs],100)])
    atomic_json(HERE/'results/attacks.json',{'threshold_policy':'frozen clean validation; no attack calibration','failure_policy':'counted as rejected errors','budget':'whitespace-separated original words','results':results})
    write_table(HERE/'tables/attacks_colorfp.tex','Attribution under text edits with fixed clean thresholds.',
                ['Method','Classes','Edit','Ratio (\\%)','Macro-F1 (\\%)','Accuracy (\\%)'],tables,
                'Generation seed 2026, 120 common test groups. Edit budgets use original whitespace-separated words. Insertion adds same-domain human text from disjoint training groups. Substitution uses contextual MLM replacements. Failed edits remain errors.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run-dir',default=str(RUN));parser.add_argument('--workers',type=int,default=5);args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(score_candidate,n,args.run_dir) for n in protocol()['models']]
        for future in futures:future.result()
    evaluate(args.run_dir);status('attack_evaluation','complete')
