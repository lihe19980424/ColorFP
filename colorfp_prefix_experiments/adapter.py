"""Process-local adapter reusing the established experiment data/generation API.

No archived fixed source or manifest is modified. Prefix code/config hashes are
added to this run identity. One-bit paper and matched-weight control are distinct.
"""
from provenance.paths import resolve_config, resource_path, portable_config
import argparse
import os
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from colorfp_experiments import run as core
from colorfp_experiments import ood
from colorfp_experiments.data import atomic_json
from utils.transformers_config import TransformersConfig
from watermark.colorfp_prefix import ColorFPPrefix,ColorFPPrefixConfig

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
RUN_TAG=os.environ.get('MODEL_PROVENANCE_RUN_TAG', 'seed2026')
STATUS=HERE/'status'/RUN_TAG
LOGS=HERE/'logs'/RUN_TAG
FIXED=Path(resource_path(os.environ.get('MODEL_PROVENANCE_FIXED_RUN',
    'colorfp_experiments/runs/poger_prefix50_seed2026')))
FIXED_OOD=Path(resource_path(os.environ.get('MODEL_PROVENANCE_FIXED_OOD_RUN',
    'colorfp_experiments/runs/poger_ood_prefix50_seed2026')))

def variant_root(variant):
    return HERE / 'runs' / f'{variant}_{RUN_TAG}'

BASE_HASHES=core.code_hashes
BASE_WRITE_REPORT=ood.write_report


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes():
    return {**BASE_HASHES(),**{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),
        ROOT/'watermark/colorfp_prefix/colorfp_prefix.py',ROOT/'config/ColorFPPrefix.json']}}


def make_watermark(cfg,setting,model_id,tokenizer,model=None,device='cpu'):
    cfg = resolve_config(cfg)
    from transformers import AutoConfig
    spec=cfg['models'][model_id]
    size=model.config.vocab_size if model is not None else AutoConfig.from_pretrained(spec['path'],local_files_only=True).vocab_size
    tc=TransformersConfig(model,tokenizer,vocab_size=size,device=device)
    fp=cfg['fingerprints'][setting][model_id]
    wc=ColorFPPrefixConfig(transformers_config=tc,num_bits=int(setting),effective_bits=cfg['effective_bits'][setting],
           num_models=1,fingerprint=fp,fingerprint_registry={model_id:fp},delta=cfg['delta'],hash_key=cfg['hash_key'],
           z_threshold=4.,min_tokens=cfg['min_detection_tokens'],temperature_inner=cfg['temperature'],
           exclude_special_tokens=True,context_width=1,partition_cache_size=128)
    return ColorFPPrefix(wc)


def install():
    core.code_hashes=hashes;core.make_watermark=make_watermark


def prepare(variant,root,limit=None):
    from provenance.archive import ensure_writable_run
    ensure_writable_run(root)
    old=json.loads((FIXED/'manifest.json').read_text());cfg=resolve_config(dict(old['config']))
    cfg['version']='colorfp-prefix-full-v1';cfg['watermark_variant']=variant
    cfg['context_width']=1;cfg['partition_cache_size']=128
    cfg['effective_bits']={s:1 if variant=='prefix_onebit' else (int(s)+1)//2 for s in cfg['fingerprints']}
    if variant=='prefix_onebit':
        cfg['fingerprints']={s:{name:''.join('1' if i==j else '0' for i in range(int(s)))
                              for j,name in enumerate(book)} for s,book in cfg['fingerprints'].items()}
    config=Path(root)/'protocol.json';atomic_json(config,portable_config(cfg))
    install()
    core.prepare(SimpleNamespace(config=str(config),run_dir=str(root),prompt_mode=None,original_prompts=None,limit_groups=limit))
    _,m,_=core.read_run(root)
    if not limit and m['groups_sha256']!=old['groups_sha256']:raise ValueError('Prefix prompts/splits differ from fixed parent')
    atomic_json(Path(root)/'FIXED_PAIRING.json',{'fixed_run':str(FIXED),'fixed_manifest_sha256':digest(FIXED/'manifest.json'),
      'exact_same_prompt_groups':not bool(limit),'variant':variant,'active_bits':cfg['effective_bits'],
      'interpretation':'Original one-bit prefix versus half-weight fixed changes both code weight and partition; prefix_half versus fixed isolates partition.'})


def evaluate(root):
    install();core.evaluate(SimpleNamespace(run_dir=str(root),settings=['3','5']))
    p=Path(root)/'results/RESULTS.md';s=p.read_text().replace('ColorFP(fixed)','ColorFP(prefix)')
    s=s.replace('Only ColorFP(prefix) is evaluated; no baseline or ColorFP(prefix) result is fabricated.',
           'Only this explicitly configured prefix variant is evaluated; no baseline result is fabricated.')
    cfg=resolve_config(json.loads((Path(root)/'manifest.json').read_text())['config'])
    s+='\nVariant: '+cfg['watermark_variant']+'; active bits: '+json.dumps(cfg['effective_bits'])+'.\n'
    p.write_text(s)
    args=SimpleNamespace(parent_run=str(root),protocol=str(ROOT/'colorfp_experiments/ood_protocol.json'),output=str(Path(root)/'ood'))
    def write(output,report):
        BASE_WRITE_REPORT(output,report)
        p=Path(output)/'RESULTS.md';p.write_text(p.read_text().replace('ColorFP(fixed)',f'ColorFP({cfg["watermark_variant"]})'))
    ood.write_report=write;ood.run(args)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('command',choices=['prepare','generate','score','evaluate'])
    p.add_argument('--run-dir',required=True);p.add_argument('--variant',choices=['prefix_onebit','prefix_half'])
    p.add_argument('--model');p.add_argument('--limit-groups',type=int);a=p.parse_args();install()
    if a.command=='prepare':prepare(a.variant,a.run_dir,a.limit_groups)
    elif a.command=='generate':
        core.generate(SimpleNamespace(run_dir=a.run_dir,model=a.model,dtype='float16',batch_size=8,settings=['3','5'],splits=['val','test']))
    elif a.command=='score':
        import torch
        torch.set_num_threads(1);core.score(SimpleNamespace(run_dir=a.run_dir,settings=['3','5'],splits=['val','test']))
    else:evaluate(a.run_dir)

if __name__=='__main__':main()
