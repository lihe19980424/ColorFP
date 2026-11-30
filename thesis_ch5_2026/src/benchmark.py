"""Measure complete CPU tokenizer/partition/count/matching detection latency."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from colorfp_experiments.metrics import predict
from .common import HERE, RUN, atomic_json, atomic_jsonl, protocol
from .scoring import generation_rows
from .modelio import load_tokenizer, make_watermark
from .report import write_table


def run(root,repeats=1):
    cfg=protocol();torch.set_num_threads(1)
    books=json.loads((HERE/'data/manifest.json').read_text())['codebooks']['4']
    metrics=json.loads((Path(root)/'results/summary.json').read_text())
    tokenizers={n:load_tokenizer(s) for n,s in cfg['models'].items()};summaries=[]
    for variant in ['fixed','prefix']:
        start=time.perf_counter()
        detectors={n:make_watermark(n,variant,tokenizer=t) for n,t in tokenizers.items()}
        initialization=time.perf_counter()-start
        all_rows=generation_rows(root,variant,4,cfg['generation_seeds'][0],'test')
        # One task from each source and each true model: 20 shared task/model
        # combinations. Selection uses source IDs, never predictions or length.
        rows=[]
        for name in cfg['models']:
            for source in cfg['sources']:
                rows.append(next(r for r in all_rows if r['model_id']==name and r['source']==source))
        for setting,names in cfg['settings'].items():
            selected=[r for r in rows if r['model_id'] in names];book={n:books[n] for n in names}
            tau=metrics['per_seed'][f'{variant}_h4/{setting}/{cfg["generation_seeds"][0]}']['threshold']
            for row in selected[:2]:
                predict({n:detectors[n].detect_watermark(row['text']) for n in names},book,tau)
            saved = Path(root)/'results'/f'{variant}_h4'/setting/str(cfg['generation_seeds'][0])/'test_predictions.jsonl'
            expected = {r['sample_id']:r['prediction'] for r in map(json.loads,saved.read_text().splitlines())}
            measurements=[]
            for repeat in range(repeats):
                for row in selected:
                    started=time.perf_counter()
                    scores={n:detectors[n].detect_watermark(row['text']) for n in names}
                    prediction=predict(scores,book,tau)
                    seconds=time.perf_counter()-started
                    if prediction != expected[row["sample_id"]]:
                        raise ValueError("Timed prediction differs from the saved main result")
                    measurements.append({'sample_id':row['sample_id'],'repeat':repeat,'seconds':seconds,
                        'words':len(row['text'].split()),'candidate_token_counts':{n:s['num_tokens'] for n,s in scores.items()},'prediction':prediction})
            values=np.array([r['seconds'] for r in measurements]);key=variant+'/'+setting
            atomic_jsonl(Path(root)/'results/timing'/variant/setting/'measurements.jsonl',measurements)
            summaries.append({'variant':variant,'classes':int(setting),'n_texts':len(selected),'repeats':repeats,
                'mean_ms':float(values.mean()*1000),'median_ms':float(np.median(values)*1000),
                'p95_ms':float(np.quantile(values,.95)*1000),'texts_per_second':float(1/values.mean()),
                'five_detector_initialization_seconds':initialization})
    atomic_json(HERE/'results/detection_timing.json',{'device':'CPU','threads':1,'processor':platform.processor(),
        'machine':platform.machine(),'torch':str(torch.__version__),'includes':['tokenization','partition lookup/construction','counts','Z scores','fingerprint recovery','all candidate matching'],
        'excludes':['disk IO','one-time detector initialization'],'cache_policy':'native bounded partition cache; sequential steady-state workload',
        'complexity':'fixed: O(M*T) time, O(sum(V_m)) persistent memory; prefix: O(sum_m(T_m*V_m)) worst-case time on cache misses for this explicit-permutation implementation; bounded O(cache_size*sum(V_m)) memory',
        'results':summaries})
    write_table(HERE/'tables/detection_timing.tex','Measured CPU attribution latency.',
                ['Method','Classes','Mean (ms)','Median (ms)','P95 (ms)','Texts/s'],
                [['ColorFP('+r['variant']+')',r['classes'],*[f'{r[k]:.2f}' for k in ['mean_ms','median_ms','p95_ms','texts_per_second']]] for r in summaries],
                'Single CPU thread, all candidate tokenizers included, one timed pass per selected text after warmup. Partition construction at initialization is excluded and reported separately. Measurements describe this implementation on this server.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run-dir',default=str(RUN));parser.add_argument('--repeats',type=int,default=1);args=parser.parse_args()
    run(args.run_dir,args.repeats)
