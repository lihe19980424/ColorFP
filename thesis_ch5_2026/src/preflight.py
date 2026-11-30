"""Audit every complete task against every native tokenizer before GPU work."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
import transformers

from .common import HERE, protocol, atomic_json, fingerprint, load_jsonl, sha, status
from .modelio import prompt_ids, load_tokenizer, validate_tokenizer


def run(only_model=None, output=None, reference=None):
    cfg = protocol()
    manifest = json.loads((HERE / 'data/manifest.json').read_text())
    keys, human_keys, groups = set(), set(), []
    for split in cfg['source_group_counts']:
        rows = load_jsonl(HERE / 'data/groups' / (split + '.jsonl'))
        if fingerprint(rows) != manifest['groups_sha256'][split]:
            raise ValueError('Dataset checksum mismatch: ' + split)
        if Counter(row['source'] for row in rows) != Counter({s: cfg['source_group_counts'][split] for s in cfg['sources']}):
            raise ValueError('Unexpected source balance: ' + split)
        for row in rows:
            if row['group_key'] in keys or row['human_text_sha256'] in human_keys:
                raise ValueError('Duplicate input or human reference: ' + row['group_id'])
            keys.add(row['group_key']); human_keys.add(row['human_text_sha256'])
            if row['original_input'] not in row['prompt']:
                raise ValueError('Complete original input is missing')
            if fingerprint(row['prompt']) != row['prompt_sha256'] or fingerprint(row['human_reference']) != row['human_text_sha256']:
                raise ValueError('Input/reference checksum mismatch')
            groups.append(row)
    report = {'protocol_sha256': sha(HERE/'configs/protocol.json'),
              'data_manifest_sha256': sha(HERE/'data/manifest.json'),
              'torch': str(torch.__version__), 'transformers': transformers.__version__,
              'groups': len(groups), 'models': {}}
    torch.set_num_threads(1)
    for name, spec in cfg['models'].items():
        if only_model and name != only_model:
            continue
        tokenizer = load_tokenizer(spec)
        lengths, by_source, tokenization = [], {}, []
        for row in groups:
            ids = prompt_ids(tokenizer, row, cfg)
            lengths.append(len(ids))
            by_source[row['source']] = max(by_source.get(row['source'], 0), len(ids))
            tokenization.append([row['group_id'],ids,tokenizer.encode(row['human_reference'],add_special_tokens=False)])
        details = validate_tokenizer(name, cfg)
        details.update(max_prompt_tokens=max(lengths), min_prompt_tokens=min(lengths),
                       max_prompt_tokens_by_source=by_source, checked_groups=len(groups),
                       task_and_reference_tokenization_sha256=fingerprint(tokenization))
        if reference:
            previous=json.loads(Path(reference).read_text())['models'][name]
            if previous['task_and_reference_tokenization_sha256'] != details['task_and_reference_tokenization_sha256']:
                raise ValueError('Runtime versions tokenize the locked corpus differently: '+name)
            if previous['partition']['partition_id'] != details['partition']['partition_id']:
                raise ValueError('Runtime versions construct different partitions: '+name)
        report['models'][name] = details
        print('PREFLIGHT', name, len(groups), 'max tokens', max(lengths), flush=True)
    atomic_json(Path(output) if output else HERE/'results/tokenizer_preflight.json', report)
    status('preflight', 'complete', groups=len(groups), models=list(cfg['models']))
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--model');parser.add_argument('--output');parser.add_argument('--reference')
    args=parser.parse_args()
    run(args.model,args.output,args.reference)
