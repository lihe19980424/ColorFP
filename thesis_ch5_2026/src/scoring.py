"""Blind attribution scores for every candidate tokenizer, with resumable caches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import torch

from .common import HERE, RUN, protocol, atomic_jsonl, fingerprint, load_jsonl, status
from .generation import condition, task_groups
from .modelio import make_watermark, load_tokenizer


def generation_rows(root, variant, h, seed, split):
    cfg = protocol()
    expected = {row['group_id'] for row in task_groups(cfg, variant, h, split)}
    result = []
    for name in cfg['models']:
        directory = Path(root)/'generations'/name/condition(variant,h)/str(seed)/split
        rows = [row for path in sorted(directory.glob('batch_*.jsonl')) for row in load_jsonl(path)]
        if {row['group_id'] for row in rows} != expected or len(rows) != len(expected):
            raise ValueError(f'Generation is incomplete: {name} {variant} h={h} seed={seed} {split}')
        identity = json.loads((Path(root)/'model_manifests'/(name+'.json')).read_text())['identity_sha256']
        for row in rows:
            if row['identity_sha256'] != identity or row['text_sha256'] != fingerprint(row['text']):
                raise ValueError('Generation identity or text checksum mismatch')
        result.extend(rows)
    return result


def corpus_rows(root, corpus, h, seed, split):
    if corpus != 'human':
        return generation_rows(root, corpus, h, seed, split)
    return [{'sample_id': 'human:'+row['group_id'], 'group_id': row['group_id'],
             'model_id': 'human', 'source': row['source'], 'domain': row['domain'],
             'text': row['human_reference'], 'text_sha256': fingerprint(row['human_reference'])}
            for row in load_jsonl(HERE/'data/groups'/(split+'.jsonl'))]


def score_path(root, detector, h, corpus, seed, split, candidate):
    return Path(root)/'scores'/condition(detector,h)/corpus/str(seed)/split/(candidate+'.jsonl')


def job_list(include_ablation):
    cfg = protocol()
    jobs = []
    for detector in ['fixed', 'prefix']:
        for seed in cfg['generation_seeds']:
            for split in ['val', 'test']:
                jobs.append((detector, cfg['active_bits'], detector, seed, split))
        for corpus in ['plain', 'human']:
            seeds = cfg['generation_seeds'] if corpus == 'plain' else cfg['generation_seeds'][:1]
            for seed in seeds:
                for split in ['val', 'test']:
                    jobs.append((detector, cfg['active_bits'], corpus, seed, split))
        if include_ablation:
            for h in cfg['ablation_weights']:
                if h == cfg['active_bits']:
                    continue
                for seed in cfg['generation_seeds']:
                    for split in ['val', 'test']:
                        jobs.append((detector, h, detector, seed, split))
    return jobs


def score_candidate(candidate, root, include_ablation, ablation_only=False):
    torch.set_num_threads(1)
    cfg = protocol()
    tokenizer = load_tokenizer(cfg['models'][candidate])
    previous = None
    detector = None
    for variant, h, corpus, seed, split in job_list(include_ablation):
        if ablation_only and (h == cfg['active_bits'] or seed != cfg['generation_seeds'][0]):
            continue
        key = (variant,h)
        if key != previous:
            detector = make_watermark(candidate, variant, h, tokenizer=tokenizer, cfg=cfg)
            previous = key
        source = corpus_rows(root, corpus, h, seed, split)
        destination = score_path(root, variant,h,corpus,seed,split,candidate)
        saved = load_jsonl(destination) if destination.exists() else []
        cache = {row['sample_id']:row for row in saved}
        output = []
        for index,row in enumerate(source):
            old = cache.get(row['sample_id'])
            if old and old['text_sha256'] == row['text_sha256'] and old['scores']['partition_id'] == detector.utils.partition_id:
                scored = old
            else:
                result = detector.detect_watermark(row['text'])
                scored = {field:row[field] for field in ['sample_id','group_id','model_id','source','domain','text_sha256']}
                scored['scores'] = {field:result[field] for field in ['z_scores','color_counts','background_count',
                    'gamma','num_tokens','num_ignored_tokens','sufficient_evidence','partition_id']}
            output.append(scored)
            if (index+1) % 100 == 0:
                atomic_jsonl(destination,output)
                status('score_'+candidate,'scoring',detector=variant,h=h,corpus=corpus,seed=seed,split=split,completed=index+1,total=len(source))
        atomic_jsonl(destination,output)
        print('SCORED',candidate,variant,h,corpus,seed,split,len(output),flush=True)
    return candidate


def merged_scores(root, detector, h, corpus, seed, split):
    cfg = protocol()
    result = {}
    for name in cfg['models']:
        rows = load_jsonl(score_path(root,detector,h,corpus,seed,split,name))
        if len(rows) != len({row['sample_id'] for row in rows}):
            raise ValueError('Repeated source ID in scores')
        keys = set()
        for row in rows:
            key = row['sample_id'];keys.add(key)
            if key not in result:
                result[key] = {k:v for k,v in row.items() if k != 'scores'}
                result[key]['scores'] = {}
            elif any(result[key][field] != row[field] for field in ['group_id','model_id','text_sha256']):
                raise ValueError('Candidate score files disagree on source identities')
            result[key]['scores'][name] = row['scores']
        if keys != set(result):
            raise ValueError('Candidate score file has incomplete sample coverage')
    if any(set(row['scores']) != set(cfg['models']) for row in result.values()):
        raise ValueError('Missing candidate tokenizer scores')
    return list(result.values())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir',default=str(RUN))
    parser.add_argument('--main-only',action='store_true')
    parser.add_argument('--ablation-only',action='store_true')
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    status('scoring','running')
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(score_candidate,name,args.run_dir,not args.main_only,args.ablation_only) for name in protocol()['models']]
        for future in futures:
            future.result()
    status('scoring','main_complete' if args.main_only else 'complete')


if __name__ == '__main__':
    main()
