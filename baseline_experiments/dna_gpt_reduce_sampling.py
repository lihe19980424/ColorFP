"""Create an auditable lower-K run from the first K cached regenerations.

Kept outside dna_gpt/ so the archived run's code identity stays unchanged.
Stop the source runner before invocation; file locks enforce exclusive access.
"""
from provenance.archive import validate_code_identity, ensure_writable_run
from provenance.paths import resolve_config
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from colorfp_experiments.data import atomic_json
from baseline_experiments.dna_gpt.run import code_hashes, prepare, sha
from baseline_experiments.dna_gpt.scores import black_scores, white_scores


def convert(source, target, k):
    source=Path(source).resolve();target=Path(target).resolve()
    if source==target:raise ValueError('Source must be preserved in a distinct directory')
    source_manifest=json.loads((source/'manifest.json').read_text())
    old_cfg=resolve_config(source_manifest['config']);old_k=old_cfg['regenerations']
    if not 1<=k<old_k:raise ValueError('New K must be smaller and positive')
    validate_code_identity(source_manifest['code_sha256'], code_hashes(), source/'manifest.json')
    cfg=resolve_config({**old_cfg,'regenerations':k})
    target.mkdir(parents=True,exist_ok=True)
    with (source/'runner.lock').open('a') as lock, (target/'runner.lock').open('a') as target_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(target_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        records=prepare(target,cfg,source_manifest['limit_groups'])
        new_manifest=json.loads((target/'manifest.json').read_text())
        for field in ['dataset_sha256','model_manifests','code_sha256','classes']:
            if new_manifest[field]!=source_manifest[field]:raise ValueError(f'Changed source identity: {field}')
        rows={r['id']:r for r in records};provenance=[];counts={}
        for name in cfg['models']:
            counts[name]=0
            for path in sorted((source/'candidates'/name).glob('test_*.json')):
                result=json.loads(path.read_text());row=rows[result['id']]
                if result['text_sha256']!=row['text_sha256'] or result['candidate']!=name:
                    raise ValueError('Mismatched cached sample')
                for field in ['generated_suffix_ids','generated_suffix_texts']:
                    if len(result[field])!=old_k:raise ValueError('Incorrect original sample count')
                for field in ['logprob_means','logprob_sums','scored_token_counts']:
                    if len(result[field])!=old_k+1:raise ValueError('Incorrect likelihood count')
                retained={**result}
                for field in ['generated_suffix_ids','generated_suffix_texts']:retained[field]=result[field][:k]
                for field in ['logprob_means','logprob_sums','scored_token_counts']:retained[field]=result[field][:k+1]
                means=retained['logprob_means'];sums=retained['logprob_sums']
                retained['scores']={**white_scores(means[0],means[1:],sums[0],sums[1:]),
                                    **black_scores(row['suffix'],retained['generated_suffix_texts'])}
                retained['seconds']=0.0
                retained['reuse']={'source_path':str(path),'source_sha256':sha(path),
                                  'source_regenerations':old_k,'retained_indices':list(range(k)),
                                  'original_compute_seconds':result['seconds'],
                                  'note':'First K in original order; no score/label-based selection. '
                                         'Sampling batch size changes RNG streams; not byte-identical to a fresh K run.'}
                out=target/'candidates'/name/path.name
                if out.exists():
                    if json.loads(out.read_text())!=retained:raise ValueError('Conflicting destination cache')
                else:atomic_json(out,retained)
                provenance.append({'destination':str(out.relative_to(target)),
                                   'source_sha256':sha(path),'destination_sha256':sha(out)})
                counts[name]+=1
        report={'created_utc':datetime.now(timezone.utc).isoformat(),'source_run':str(source),
                'source_manifest_sha256':sha(source/'manifest.json'),'source_k':old_k,'target_k':k,
                'selection':'first K in stored order, independent of scores and true labels',
                'counts':counts,'records':provenance,'migration_code_sha256':sha(Path(__file__)),
                'archived_k10_run_intact':True}
        atomic_json(target/'REUSE_MANIFEST.json',report)
        atomic_json(target/'config.json',cfg)
        print(json.dumps({'counts':counts,'new_run':str(target),'k':k},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--source',required=True)
    p.add_argument('--target',required=True);p.add_argument('--k',type=int,required=True)
    a=p.parse_args();convert(a.source,a.target,a.k)
