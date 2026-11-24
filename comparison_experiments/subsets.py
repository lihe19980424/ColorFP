"""Retrain 3/5-class heads; never average columns from eight-class predictions."""
from provenance.paths import resolve_config, resource_path, portable_config
import argparse
import importlib
import json
from pathlib import Path
import shutil
import os
from types import SimpleNamespace

from colorfp_experiments.data import atomic_json,atomic_jsonl,fingerprint,load_jsonl

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
LABELS={3:['gpt2-xl','Llama-2-13b-chat-hf','vicuna-13b-v1.5'],
        5:['gpt2-xl','gpt-j-6b','Llama-2-13b-chat-hf','vicuna-13b-v1.5','alpaca-7b']}
OUTPUT=Path(resource_path(os.environ.get('MODEL_PROVENANCE_COMPARISON_DIR', 'comparison_experiments/runs')))
PARENT=Path(resource_path(os.environ.get('MODEL_PROVENANCE_SNIFFER_RUN', 'baseline_experiments/sniffer/runs/poger8_blackbox_seed2026')))


def configuration(method,k):
    base=ROOT/'baseline_experiments'/method/'protocol.json'
    cfg=resolve_config(json.loads(base.read_text()));cfg['labels']=LABELS[k]
    cfg['comparison_adapter_sha256']=fingerprint(Path(__file__).read_text())
    if method=='seqxgpt':cfg['cache_run']=str(OUTPUT/f'sniffer_{k}class')
    path=OUTPUT/f'{method}_{k}class_protocol.json';atomic_json(path,portable_config(cfg))
    return cfg,path


def sniffer_cache(k):
    from baseline_experiments.sniffer import run as s
    cfg,config=configuration('sniffer',k);out=OUTPUT/f'sniffer_{k}class'
    s.prepare(SimpleNamespace(config=str(config),run_dir=str(out)))
    _,parent,parentcfg=s.read_run(PARENT)
    for name in cfg['models']:
        destination=out/'model_manifests'/f'{name}.json';destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PARENT/'model_manifests'/f'{name}.json',destination)
    _,child,_=s.read_run(out)
    for split in ['train','val','test']:
        path=out/'raw'/next(iter(cfg['models']))/split/'batch_00000.jsonl'
        rows=s.load_samples(out,child,split)
        if path.exists():
            s.raw_for(out,cfg,split,rows);continue
        original=s.load_samples(PARENT,parent,split);raw=s.raw_for(PARENT,parentcfg,split,original)
        for j,name in enumerate(cfg['models']):
            atomic_jsonl(out/'raw'/name/split/'batch_00000.jsonl',[raw[r['sample_id']][j] for r in rows])
    atomic_json(out/'CACHE_REUSE.json',{'parent':str(PARENT),'parent_run_id':parent['run_id'],
          'labels':LABELS[k],'selection':'Original text and proxy NLL subset; classifier retrained from scratch.'})
    return out


def run_sniffer(k):
    from baseline_experiments.sniffer import run as s
    out=sniffer_cache(k)
    if not (out/'results/summary.json').exists():s.train(SimpleNamespace(run_dir=str(out)))


def run_seqxgpt(k):
    from baseline_experiments.seqxgpt import run as s
    sniffer_cache(k);_,config=configuration('seqxgpt',k)
    s.run(SimpleNamespace(config=str(config),run_dir=str(OUTPUT/f'seqxgpt_{k}class')))


def run_t5(k):
    from baseline_experiments.t5_sentinel import run as original
    cfg,config=configuration('t5_sentinel',k)
    # The original trainer supports N sentinels; add only row filtering while
    # preserving original eight-row group IDs and original row-based sample IDs.
    source=Path(original.__file__).read_text()
    old='for i,r in enumerate(rows)]'
    if source.count(old)!=1:raise ValueError('T5 source changed: re-review class-filter adapter')
    adapted=source.replace(old,"for i,r in enumerate(rows) if r['label'] in cfg['labels']]")
    out=OUTPUT/f't5_sentinel_{k}class';out.mkdir(parents=True,exist_ok=True)
    (out/'adapted_runner.py').write_text(adapted)
    namespace={'__file__':original.__file__,'__name__':'baseline_experiments.t5_sentinel.subset_adapter',
               '__package__':'baseline_experiments.t5_sentinel'}
    exec(compile(adapted,original.__file__,'exec'),namespace)
    namespace['run'](SimpleNamespace(config=str(config),run_dir=str(out)))


def run_poger(k):
    import torch
    from baseline_experiments.poger import run as p
    from baseline_experiments.poger.data import load_data
    old=Path(resource_path(os.environ.get('MODEL_PROVENANCE_POGER_RUN', 'baseline_experiments/poger/runs/poger8_official_features_seed2026')))
    manifest=json.loads((old/'manifest.json').read_text());cfg=resolve_config(manifest['config'])
    records,scenarios=load_data(cfg)
    identity=json.loads((old/'split_identity.json').read_text())['identity']
    semantic=p.semantic_cache(old,records,cfg,fingerprint([manifest['run_id'],identity]))
    keep=[i for i,r in enumerate(records) if r['label'] in LABELS[k]];mapping={old:new for new,old in enumerate(keep)}
    subset=[{**records[i],'label_int':LABELS[k].index(records[i]['label'])} for i in keep]
    scenarios={name:{split:[mapping[i] for i in ids if i in mapping] for split,ids in subsets.items()} for name,subsets in scenarios.items()}
    cfg=resolve_config({**cfg,'labels':LABELS[k],'comparison_adapter_sha256':fingerprint(Path(__file__).read_text())})
    out=OUTPUT/f'poger_{k}class';out.mkdir(parents=True,exist_ok=True)
    reuse={'config':cfg,'parent_run_id':manifest['run_id'],'labels':LABELS[k],
          'feature_policy':'All seven fixed author-provided channels retained; new 3/5-class head.',
          'semantic_cache':'Frozen parent RoBERTa selected-state cache; no test-time fitting.'}
    reuse['run_id']=fingerprint(reuse)
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=reuse:raise ValueError('Changed subset run')
    atomic_json(path,reuse)
    p.train(out,subset,scenarios,p.probability_tensor(subset,cfg),semantic[keep],cfg,reuse['run_id'])


def run_dna(k):
    from baseline_experiments.dna_gpt import run as d
    parent=Path(resource_path(os.environ.get('MODEL_PROVENANCE_DNA_RUN', 'baseline_experiments/dna_gpt/runs/poger5_k3_seed2026')))
    m=json.loads((parent/'manifest.json').read_text());cfg=resolve_config(m['config'])
    cfg=resolve_config({**cfg,'models':{name:cfg['models'][name] for name in LABELS[k]}})
    out=OUTPUT/f'dna_gpt_{k}class';out.mkdir(parents=True,exist_ok=True)
    if not (out/'candidates').exists():(out/'candidates').symlink_to(os.path.relpath(parent/'candidates',out),target_is_directory=True)
    rows=d.samples(cfg)
    atomic_json(out/'manifest.json',{'config':cfg,'parent':str(parent),'labels':LABELS[k],
                 'protocol':'Recompute argmax over only requested candidate classes; no new generation.'})
    atomic_jsonl(out/'samples.jsonl',rows)
    if d.evaluate(out,cfg,rows) is None:raise ValueError('Incomplete source DNA cache')


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--method',choices=['sniffer','seqxgpt','t5_sentinel','poger','dna_gpt'],required=True)
    parser.add_argument('--classes',type=int,choices=[3,5],required=True);a=parser.parse_args()
    import torch
    torch.set_num_threads(6)
    globals()['run_'+{'t5_sentinel':'t5','dna_gpt':'dna'}.get(a.method,a.method)](a.classes)


if __name__=='__main__':main()
