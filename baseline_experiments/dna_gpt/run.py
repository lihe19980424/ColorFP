"""python -m baseline_experiments.dna_gpt.run --run-dir ..."""
from __future__ import annotations
from provenance.archive import ensure_writable_run
from provenance.paths import resolve_config
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time

from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint, load_jsonl, LABELS
from .scores import black_scores, white_scores, choose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def log(text):
    print(datetime.now(timezone.utc).isoformat(), text, flush=True)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_hashes():
    files = [*HERE.glob('*.py'), ROOT/'colorfp_experiments/data.py', ROOT/'colorfp_experiments/run.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def samples(cfg, limit_groups=0):
    cfg = resolve_config(cfg)
    rows = load_jsonl(cfg['dataset'])
    if len(rows) % 8:
        raise ValueError('Incomplete dataset group')
    out = []
    for i in range(0, len(rows), 8):
        block = rows[i:i+8]
        if [x['label'] for x in block] != LABELS or len({x['source'] for x in block}) != 1:
            raise ValueError(f'Invalid group {i//8}')
        if limit_groups and i//8 >= limit_groups:
            break
        for j, row in enumerate(block):
            if row['label'] not in cfg['models']:
                continue
            text = row['text']
            cut = int(cfg['truncate_ratio'] * len(text))
            if not text[:cut] or not text[cut:]:
                raise ValueError(f'Empty prefix/suffix at row {i+j}')
            out.append({'id': f'test:{i//8:04d}:{j}', 'row_index':i+j,
                        'label':row['label'], 'source':row['source'], 'text':text,
                        'prefix':text[:cut], 'suffix':text[cut:], 'text_sha256':sha_text(text)})
    return out


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(run, cfg, limit_groups):
    ensure_writable_run(run)
    manifest = {'config':cfg, 'code_sha256':code_hashes(), 'dataset_sha256':sha(cfg['dataset']),
                'limit_groups':limit_groups, 'upstream_sha256':sha(HERE/'upstream/SOURCE_MANIFEST.json'),
                'exact_poger_reproduction':False, 'classes':list(cfg['models']),
                'protocol':'original-unwatermarked-responses/self-prefix-continuation',
                'black_scope':'five-open-model supplement; not POGER Black seven-class'}
    # Include actual downloaded weight identities without copying huge weights.
    manifest['model_manifests'] = {}
    for name, spec in cfg['models'].items():
        p = Path(spec['path'])/'COLORFP_DOWNLOAD.json'
        if p.exists():
            manifest['model_manifests'][name] = json.loads(p.read_text())
        else:
            local_files = sorted(x for x in Path(spec['path']).iterdir() if
                x.suffix in {'.json','.bin','.safetensors','.txt','.model'})
            manifest['model_manifests'][name] = {
                'path':spec['path'], 'local_files_sha256':{x.name:sha(x) for x in local_files}}
    path = run/'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Manifest changed; use a new run directory')
    else:
        atomic_json(path, manifest)
    records = samples(cfg, limit_groups)
    atomic_jsonl(run/'samples.jsonl', records)
    return records


def encode_pair(tokenizer, prefix, suffix):
    """Explicit token boundary: prefix special tokens, suffix without specials.

    Avoids silently masking a token crossing a character split. This choice,
    including SentencePiece boundary whitespace, is recorded in README.
    """
    p = tokenizer.encode(prefix, add_special_tokens=True)
    s = tokenizer.encode(suffix, add_special_tokens=False)
    if not p or not s:
        raise ValueError('Empty tokenized prefix or suffix')
    return p, s


def conditional_ll(model, prefix, suffixes, context, batch_size=2):
    """Raw model log probabilities (not temperature-warped sampling scores).

    All suffix tokens are scored. Long suffixes use successive windows, retaining
    the most recent available context instead of discarding target tokens.
    """
    import torch
    import torch.nn.functional as F
    chunks = []
    totals = [0.0] * len(suffixes)
    counts = [0] * len(suffixes)
    for i, suffix in enumerate(suffixes):
        if not suffix:
            continue
        for start in range(0, len(suffix), min(256, context-1)):
            target = suffix[start:start+min(256, context-1)]
            history = (prefix + suffix[:start])[-(context-len(target)):]
            if not history:
                raise ValueError('Conditional score requires nonempty history')
            chunks.append((i, history+target, len(history)))
    for start in range(0, len(chunks), batch_size):
        part = chunks[start:start+batch_size]
        width = max(len(ids) for _,ids,_ in part)
        x = torch.zeros((len(part),width), dtype=torch.long, device=model.device)
        mask = torch.zeros_like(x)
        for j,(_,ids,_) in enumerate(part):
            x[j,:len(ids)] = torch.tensor(ids,device=model.device)
            mask[j,:len(ids)] = 1
        with torch.inference_mode():
            logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits
            # Compute only suffix logits, excluding right padding and prefix.
            for j,(index,ids,boundary) in enumerate(part):
                selected = logits[j,boundary-1:len(ids)-1].float()
                targets = x[j,boundary:len(ids)]
                value = -F.cross_entropy(selected, targets, reduction='sum').item()
                totals[index] += value
                counts[index] += len(ids)-boundary
    means = [total/n if n else None for total,n in zip(totals,counts)]
    return means, totals, counts


def infer_candidate(run, cfg, records, name):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, GenerationConfig, LogitsProcessorList, SuppressTokensLogitsProcessor
    from colorfp_experiments.run import load_tokenizer
    output = run/'candidates'/name
    pending = [r for r in records if not (output/(r['id'].replace(':','_')+'.json')).exists()]
    if not pending:
        log(f'{name}: complete, skip')
        return
    spec = cfg['models'][name]
    log(f'{name}: loading model; {len(pending)} samples pending')
    tokenizer = load_tokenizer(spec)
    model = AutoModelForCausalLM.from_pretrained(spec['path'], local_files_only=True,
                  torch_dtype=torch.float16, low_cpu_mem_usage=True).to('cuda').eval()
    context = getattr(model.config,'max_position_embeddings',getattr(model.config,'n_positions',2048))
    if cfg['max_new_tokens'] >= context:
        raise ValueError('Generation length exceeds context')
    valid_ids = set(tokenizer.get_vocab().values())
    invalid = sorted(set(range(model.config.vocab_size))-valid_ids)
    processors = LogitsProcessorList()
    if invalid:
        processors.append(SuppressTokensLogitsProcessor(invalid,device='cuda'))
    atomic_json(output/'runtime.json',{'torch':torch.__version__,'transformers':transformers.__version__,
                'gpu':torch.cuda.get_device_name(0), 'context':context,'invalid_output_ids':invalid,
                'generation_config':{'temperature':cfg['temperature'],'top_k':cfg['top_k'],
                'top_p':cfg['top_p'],'max_new_tokens':cfg['max_new_tokens']}})
    eos = model.generation_config.eos_token_id
    generation_cfg = GenerationConfig(do_sample=True, temperature=cfg['temperature'],
        top_k=cfg['top_k'],top_p=cfg['top_p'],max_new_tokens=cfg['max_new_tokens'],
        num_return_sequences=cfg['regenerations'],pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos, bos_token_id=tokenizer.bos_token_id, use_cache=True)
    eos_ids = set(eos if isinstance(eos,list) else [eos]) - {None}
    for number,row in enumerate(pending):
        started = time.monotonic()
        prefix, original = encode_pair(tokenizer,row['prefix'],row['suffix'])
        original_prefix_len = len(prefix)
        prefix = prefix[-(context-cfg['max_new_tokens']):]
        seed = int(fingerprint([cfg['seed'],name,row['id']])[:8],16)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x = torch.tensor([prefix],dtype=torch.long,device=model.device)
        with torch.inference_mode():
            generated = model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                         generation_config=generation_cfg,logits_processor=processors)
        suffixes = []
        for ids in generated[:,len(prefix):].tolist():
            # Include the first sampled EOS, exclude padding after EOS.
            end = next((i+1 for i,t in enumerate(ids) if t in eos_ids),len(ids))
            suffixes.append(ids[:end])
        texts = tokenizer.batch_decode(suffixes,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        means,sums,counts = conditional_ll(model,prefix,[original,*suffixes],context,cfg['score_batch_size'])
        score = {**white_scores(means[0],means[1:],sums[0],sums[1:]),
                 **black_scores(row['suffix'],texts)}
        record = {'id':row['id'],'candidate':name,'text_sha256':row['text_sha256'],
                  'seed':seed,'scores':score,'prefix_ids':prefix,'original_suffix_ids':original,
                  'original_prefix_tokens':original_prefix_len,'prefix_truncated':len(prefix)!=original_prefix_len,
                  'generated_suffix_ids':suffixes,'generated_suffix_texts':texts,
                  'logprob_means':means,'logprob_sums':sums,'scored_token_counts':counts,
                  'seconds':time.monotonic()-started}
        atomic_json(output/(row['id'].replace(':','_')+'.json'),record)
        log(f'{name}: {number+1}/{len(pending)} {row["id"]} scores={score} seconds={record["seconds"]:.1f}')
    del model
    torch.cuda.empty_cache()


def evaluate(run, cfg, records):
    from sklearn.metrics import f1_score, confusion_matrix
    labels = list(cfg['models'])
    predictions = []
    for row in records:
        results = []
        for name in labels:
            p = run/'candidates'/name/(row['id'].replace(':','_')+'.json')
            if not p.exists():
                return None
            result = json.loads(p.read_text())
            if result['text_sha256'] != row['text_sha256'] or result['candidate'] != name:
                raise ValueError('Corrupt/mismatched sample cache')
            results.append(result['scores'])
        out = {k:row[k] for k in ['id','label','source','text_sha256']}
        out['scores'] = {key:[r[key] for r in results] for key in results[0]}
        out['predictions'] = {key:choose(values,labels) for key,values in out['scores'].items()}
        out['ties'] = {key:len([v for v in values if v==max(values)])>1
                       for key,values in out['scores'].items() if all(v is not None for v in values)}
        predictions.append(out)
    atomic_jsonl(run/'predictions.jsonl',predictions)
    metrics = {}
    for subset in ['all','QA','Writing']:
        selected = predictions if subset=='all' else [r for r in predictions if
                       (r['source'] in ['Quora-SAID','ELI5']) == (subset=='QA')]
        if not selected:
            continue
        metrics[subset] = {}
        y = [r['label'] for r in selected]
        for key in selected[0]['predictions']:
            p = [r['predictions'][key] for r in selected]
            metrics[subset][key] = {'n':len(y),'macro_f1':f1_score(y,p,labels=labels,average='macro',zero_division=0),
                'per_class_f1':dict(zip(labels,f1_score(y,p,labels=labels,average=None,zero_division=0).tolist())),
                'confusion_labels':labels+['insufficient_evidence'],
                'confusion_matrix':confusion_matrix(y,p,labels=labels+['insufficient_evidence']).tolist(),
                'insufficient_evidence':p.count('insufficient_evidence'),
                'ties':sum(r['ties'].get(key,False) for r in selected)}
    atomic_json(run/'metrics.json',metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',default=str(HERE/'protocol.json'))
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--limit-groups',type=int,default=0)
    parser.add_argument('--candidate',choices=list(json.loads((HERE/'protocol.json').read_text())['models']))
    parser.add_argument('--evaluate-only',action='store_true')
    args = parser.parse_args()
    run = Path(args.run_dir)
    run.mkdir(parents=True,exist_ok=True)
    with (run/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = resolve_config(json.loads(Path(args.config).read_text()))
        records = prepare(run,cfg,args.limit_groups)
        if not args.evaluate_only:
            for name in [args.candidate] if args.candidate else cfg['models']:
                infer_candidate(run,cfg,records,name)
        metrics = evaluate(run,cfg,records)
        log('COMPLETE '+json.dumps(metrics['all']) if metrics else 'PARTIAL: pending candidate/sample results')


if __name__ == '__main__':
    main()
