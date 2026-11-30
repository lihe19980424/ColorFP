"""Resumable generation from authentic tasks and unbiased source-model PPL."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import LogitsProcessorList

from .common import HERE, RUN, protocol, atomic_json, atomic_jsonl, fingerprint, load_jsonl, sha, status
from .modelio import load_model, load_tokenizer, make_watermark, prompt_ids


def tasks(cfg, include_ablation=True):
    for split in ['train', 'val', 'test']:
        seeds = cfg['generation_seeds'][:1] if split == 'train' else cfg['generation_seeds']
        for seed in seeds:
            yield 'plain', cfg['active_bits'], seed, split
            yield 'fixed', cfg['active_bits'], seed, split
    for seed in cfg['generation_seeds']:
        for split in ['val', 'test']:
            yield 'prefix', cfg['active_bits'], seed, split
    if include_ablation:
        for variant in ['fixed', 'prefix']:
            for h in cfg['ablation_weights']:
                if h == cfg['active_bits']:
                    continue
                for seed in cfg['generation_seeds']:
                    for split in ['val', 'test']:
                        yield variant, h, seed, split


def condition(variant, h):
    return 'plain' if variant == 'plain' else f'{variant}_h{h}'


def shard(root, name, variant, h, seed, split, index):
    return Path(root)/'generations'/name/condition(variant, h)/str(seed)/split/f'batch_{index:05d}.jsonl'


def task_groups(cfg, variant, h, split):
    rows = load_jsonl(HERE/'data/groups'/(split+'.jsonl'))
    if h != cfg['active_bits']:
        selected = json.loads((HERE/'data/manifest.json').read_text())['ablation_groups'][split]
        rows = [row for row in rows if row['group_id'] in selected]
    return rows


def trim_generated(ids, eos_ids):
    stop = next((i for i, token in enumerate(ids) if token in eos_ids), None)
    return ids[:stop+1] if stop is not None else ids


@torch.inference_mode()
def source_ppl(model, prompt, generated):
    if not generated:
        return {'nll_sum': 0., 'scored_tokens': 0, 'mean_nll': None, 'ppl': None}
    # Chunk the loss calculation to avoid allocating an FP32 copy of every vocabulary row.
    sequence = torch.tensor([prompt + generated], device=model.device)
    logits = model(input_ids=sequence, attention_mask=torch.ones_like(sequence), use_cache=False).logits
    selected = logits[0, len(prompt)-1:-1]
    targets = sequence[0, len(prompt):]
    total = 0.
    for start in range(0, len(targets), 32):
        total += float(torch.nn.functional.cross_entropy(selected[start:start+32].float(),
                       targets[start:start+32], reduction='sum'))
    import math
    mean = total / len(targets)
    return {'nll_sum': total, 'scored_tokens': len(targets), 'mean_nll': mean,
            'ppl': math.exp(min(mean, 700.))}


def generation_identity(name, cfg, model, batch_size):
    marker = json.loads((Path(cfg['models'][name]['path'])/'COLORFP_DOWNLOAD.json').read_text())
    if marker['status'] != 'complete':
        raise ValueError('Model download is not complete')
    files = [Path(__file__), Path(__file__).with_name('modelio.py'), Path(__file__).with_name('data.py'), Path(__file__).with_name('common.py'),
             HERE/'configs/protocol.json', HERE.parent/'watermark/colorfp/colorfp.py',
             HERE.parent/'watermark/colorfp_prefix/colorfp_prefix.py']
    return {'model': name, 'model_repo': marker['repo'], 'model_revision': marker['revision'],
            'weight_files': marker['verified_files'], 'protocol_sha256': sha(HERE/'configs/protocol.json'),
            'data_manifest_sha256': sha(HERE/'data/manifest.json'),
            'code_sha256': {str(path.relative_to(HERE.parent)): sha(path) for path in files},
            'dtype': str(model.dtype), 'torch': str(torch.__version__), 'transformers': transformers.__version__,
            'device': torch.cuda.get_device_name(0), 'batch_size': batch_size}


def generate(name, root=RUN, smoke=False, main_only=False, batch_size=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = protocol()
    batch_size = batch_size or cfg['batch_size']
    if 'A800' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Use an A800 GPU for this pinned experiment')
    torch.set_num_threads(1)
    with (root/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tokenizer = load_tokenizer(cfg['models'][name])
        status('generate_'+name, 'loading', run=str(root), smoke=smoke)
        model = load_model(cfg['models'][name])
        identity = generation_identity(name, cfg, model, batch_size)
        identity['smoke'] = smoke
        identity_hash = fingerprint(identity)
        destination = root/'model_manifests'/(name+'.json')
        if destination.exists() and json.loads(destination.read_text())['identity_sha256'] != identity_hash:
            raise ValueError('Generation identity differs from the existing run')
        atomic_json(destination, {**identity, 'identity_sha256': identity_hash})
        all_tasks = list(tasks(cfg, include_ablation=not main_only))
        # Finish validation/test first so the training corpus cannot delay the first
        # attribution checks. Each task's batch membership and seed stay fixed.
        all_tasks.sort(key=lambda task: task[3] == 'train')
        if smoke:
            all_tasks = [('plain', 4, 2026, 'val'), ('fixed', 4, 2026, 'val'), ('prefix', 4, 2026, 'val')]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        started_all = time.monotonic()
        for variant, h, seed, split in all_tasks:
            groups = task_groups(cfg, variant, h, split)
            if smoke:
                qa = next(row for row in groups if row['domain'] == 'QA')
                news = max((row for row in groups if row['source'] == 'XSum'),key=lambda row:len(row['prompt']))
                groups = [qa,news]
            watermark = make_watermark(name, 'fixed' if variant == 'plain' else variant,
                                       h, model, tokenizer, 'cuda', cfg)
            partition = watermark.utils.manifest
            atomic_json(root/'partitions'/condition(variant, h)/(name+'.json'), partition)
            processors = LogitsProcessorList([watermark._valid_vocabulary_processor])
            if variant != 'plain':
                processors.append(watermark.logits_processor)
            for index, start in enumerate(range(0, len(groups), batch_size)):
                batch = groups[start:start+batch_size]
                output = shard(root, name, variant, h, seed, split, index)
                if output.exists():
                    saved = load_jsonl(output)
                    if [row['group_id'] for row in saved] != [row['group_id'] for row in batch] or any(row['identity_sha256'] != identity_hash for row in saved):
                        raise ValueError('Existing generation shard is incomplete or belongs to another protocol')
                    continue
                encoded_ids = [prompt_ids(tokenizer, row, cfg) for row in batch]
                encoded = tokenizer.pad([{'input_ids': ids, 'attention_mask': [1]*len(ids)} for ids in encoded_ids],
                                        padding=True, return_tensors='pt').to('cuda')
                random_seed = int(fingerprint([seed, name, split, [row['group_id'] for row in batch]])[:12], 16) % (2**31)
                torch.manual_seed(random_seed)
                torch.cuda.manual_seed_all(random_seed)
                torch.cuda.synchronize()
                started = time.monotonic()
                with torch.inference_mode():
                    tokens = model.generate(**encoded, logits_processor=processors,
                        do_sample=True, temperature=cfg['temperature'], top_k=cfg['top_k'], top_p=cfg['top_p'],
                        max_new_tokens=48 if smoke else cfg['max_new_tokens'], pad_token_id=tokenizer.pad_token_id)
                torch.cuda.synchronize()
                seconds = time.monotonic() - started
                rows = []
                for j, group in enumerate(batch):
                    generated = trim_generated(tokens[j, encoded['input_ids'].shape[1]:].tolist(), eos)
                    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    ppl = source_ppl(model, encoded_ids[j], generated)
                    rows.append({'sample_id': f'{seed}:{group["group_id"]}:{name}',
                        'group_id': group['group_id'], 'source': group['source'], 'domain': group['domain'],
                        'model_id': name, 'split': split, 'variant': variant, 'active_bits': h,
                        'generation_seed': seed, 'sampling_seed': random_seed, 'prompt_sha256': group['prompt_sha256'],
                        'prompt_token_ids': encoded_ids[j], 'generated_token_ids': generated,
                        'text': text, 'text_sha256': fingerprint(text), 'source_ppl': ppl,
                        'batch_generation_seconds': seconds, 'batch_size': len(batch),
                        'identity_sha256': identity_hash, 'partition_id': partition['partition_id'],
                        'hit_max_new_tokens': not bool(generated and generated[-1] in eos),
                        'status': 'complete' if text.strip() else 'empty'})
                atomic_jsonl(output, rows)
                status('generate_'+name, 'generating', run=str(root), variant=variant, h=h,
                       seed=seed, split=split, completed_in_task=start+len(batch), task_size=len(groups),
                       elapsed_seconds=time.monotonic()-started_all)
                print('GENERATED', name, condition(variant,h), seed, split, start+len(batch), '/', len(groups), round(seconds,2), flush=True)
        status('generate_'+name, 'smoke_complete' if smoke else 'complete', run=str(root), elapsed_seconds=time.monotonic()-started_all)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--run-dir', default=str(RUN))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--main-only', action='store_true')
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()
    try:
        generate(args.model, args.run_dir, args.smoke, args.main_only, args.batch_size)
    except Exception as error:
        status('generate_'+args.model, 'failed', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    main()
