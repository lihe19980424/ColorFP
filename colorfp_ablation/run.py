"""Paired k=8, h=1..7 experiments; source-model PPL and held-out attribution."""
from provenance.archive import validate_code_identity, ensure_writable_run
from provenance.paths import resolve_config, resource_path
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from transformers import AutoConfig,AutoModelForCausalLM,GenerationConfig,LogitsProcessorList,SuppressTokensLogitsProcessor
from colorfp_experiments.data import atomic_json,atomic_jsonl,load_groups,assign_prompts,load_jsonl,fingerprint
from colorfp_experiments.run import load_tokenizer
from utils.transformers_config import TransformersConfig
from watermark.colorfp_prefix import ColorFPPrefix,ColorFPPrefixConfig,ColorFPFlexible,ColorFPFlexibleConfig
from .codebooks import codebooks,quality

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SOURCES=['Quora-SAID','ELI5','IELTS','BBC-News']


def log(message):print(datetime.now(timezone.utc).isoformat(),message,flush=True)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def hashes():
    paths=[*HERE.glob('*.py'),ROOT/'watermark/colorfp_prefix/colorfp_prefix.py',
           ROOT/'watermark/colorfp/colorfp.py',ROOT/'colorfp_experiments/run.py',
           ROOT/'colorfp_experiments/data.py',ROOT/'colorfp_experiments/metrics.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def prepare(config,root):
    ensure_writable_run(root)
    cfg=resolve_config(json.loads(Path(config).read_text()));root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if cfg['num_bits']!=8 or set(cfg['active_bits'])-set(range(1,8)):raise ValueError('Expected k=8, h in 1..7')
    groups=load_groups(cfg['dataset_dir']);groups=assign_prompts(groups,'prefix',cfg['prefix_words'],None)
    selected={}
    for split,key in [('val','validation_groups_per_source'),('test','test_groups_per_source')]:
        selected[split]=[]
        for source in SOURCES:
            available=[g for g in groups[split] if g['source']==source]
            order=sorted(available,key=lambda g:fingerprint([cfg['seed'],split,g['group_id']]))
            if len(order)<cfg[key]:raise ValueError('Insufficient groups for source-balanced sampling')
            selected[split].extend(order[:cfg[key]])
    books=codebooks(8,list(cfg['models']),cfg['seed'])
    parent=ROOT/'baseline_experiments/dna_gpt/runs/poger5_k3_seed2026/manifest.json'
    if parent.exists():
        identities=json.loads(parent.read_text())['model_manifests']
    else:
        identities={}
        for name,spec in cfg['models'].items():
            directory=Path(spec['path']);marker=directory/'COLORFP_DOWNLOAD.json'
            if marker.exists():
                identities[name]=json.loads(marker.read_text())
            else:
                files=[p for p in directory.iterdir() if p.suffix in {'.bin','.safetensors','.json','.model'}]
                if not files:raise ValueError(f'Model files unavailable: {directory}')
                identities[name]={'repo':spec['repo'],'local_files_sha256':{p.name:digest(p) for p in sorted(files)}}
    manifest={'config':cfg,'code_sha256':hashes(),'selected_groups_sha256':fingerprint(selected),
       'data_sha256':{split:digest(Path(cfg['dataset_dir'])/(split+'.jsonl')) for split in ['val','test']},
       'codebooks':books,'codebook_quality':{h:list(quality(list(b.values()))) for h,b in books.items()},
       'model_identities':{m:identities[m] for m in cfg['models']},
       'protocol':'source-balanced human-50-word continuation; new watermarked generation; full gamma=actual color size / eligible vocab',
       'ppl_protocol':'Unbiased source-model teacher forcing, conditioned on exact prompt IDs; generated tokens including sampled EOS only.',
       'exact_paper_reproduction':False,
       'differences':['Original Figure 4 seeds, raw values and hyperparameter protocol not published.',
          'Continuation protocol uses 50-word human prefixes because original questions are absent.',
          'Prefix extends preliminary one-bit method to arbitrary constant weight for controlled comparison.',
          'Five existing local model identities, including the documented Alpaca and Llama-2 mirrors.',
          'Fixed production ColorFP unchanged; explicit constant-weight config used only for ablation.',
          'No monotonic trend or optimal half-weight result is imposed.']}
    manifest['run_id']=fingerprint(manifest)
    path=root/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Run identity changed; choose a new run directory')
    atomic_json(path,manifest)
    for split,gs in selected.items():atomic_jsonl(root/'groups'/(split+'.jsonl'),gs)
    atomic_json(root/'STATUS.json',{'phase':'prepared','run_id':manifest['run_id'],'models':list(cfg['models']),
          'val_groups':len(selected['val']),'test_groups':len(selected['test'])})
    log(f'Prepared {root}: {len(selected["val"])} val + {len(selected["test"])} test groups, {len(cfg["models"])} models')


def read(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text())
    validate_code_identity(m['code_sha256'], hashes(), root/'manifest.json')
    for split in ['val','test']:
        if digest(Path(resource_path(m['config']['dataset_dir']))/(split+'.jsonl'))!=m['data_sha256'][split]:raise ValueError('Changed original data')
    return root,m,resolve_config(m['config'])


def watermark(cfg,books,method,h,name,tokenizer,model=None):
    cfg = resolve_config(cfg)
    spec=cfg['models'][name]
    size=model.config.vocab_size if model is not None else AutoConfig.from_pretrained(spec['path'],local_files_only=True).vocab_size
    tc=TransformersConfig(model,tokenizer,vocab_size=size,device='cuda' if model is not None else 'cpu')
    cls,config_cls=(ColorFPPrefix,ColorFPPrefixConfig) if method=='prefix' else (ColorFPFlexible,ColorFPFlexibleConfig)
    config=config_cls(transformers_config=tc,num_bits=8,effective_bits=h,num_models=len(cfg['models']),
        fingerprint=books[str(h)][name],fingerprint_registry=books[str(h)],delta=cfg['delta'],hash_key=cfg['hash_key'],
        min_tokens=cfg['min_detection_tokens'],temperature_inner=cfg['temperature'],context_width=cfg['context_width'],
        partition_cache_size=cfg['partition_cache_size'])
    return cls(config)


def generation_path(root,model,method,h,split,index):
    return root/'generations'/model/f'{method}_h{h}'/split/f'batch_{index:04d}.jsonl'


def score_source_ppl(model,outputs,prompt_mask,prompt_width,lengths):
    """Match generation positions under left padding; never score prompt/padding."""
    mask=torch.cat([prompt_mask,torch.zeros_like(outputs[:,prompt_width:])],dim=1)
    for i,n in enumerate(lengths):mask[i,prompt_width:prompt_width+n]=1
    positions=(mask.cumsum(-1)-1).clamp_min(0)
    with torch.inference_mode():
        logits=model(input_ids=outputs,attention_mask=mask,position_ids=positions,use_cache=False).logits
        result=[]
        for i,n in enumerate(lengths):
            targets=outputs[i,prompt_width:prompt_width+n]
            sums=torch.nn.functional.cross_entropy(logits[i,prompt_width-1:prompt_width+n-1].float(),targets,reduction='sum').item()
            mean=sums/n if n else None
            result.append({'nll_sum':sums,'scored_tokens':n,'mean_nll':mean,'ppl':math.exp(mean) if mean is not None else None})
    return result


def generate(root,name):
    ensure_writable_run(root)
    root,m,cfg=read(root);torch.set_num_threads(6)
    if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    with (root/f'{name}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=cfg['models'][name];tokenizer=load_tokenizer(spec)
        model=AutoModelForCausalLM.from_pretrained(spec['path'],local_files_only=True,
              torch_dtype=torch.float16,low_cpu_mem_usage=True).cuda().eval()
        identity={'run_id':m['run_id'],'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
                  'dtype':'float16 weights, float32 CE','config':model.config.to_dict()}
        atomic_json(root/'model_runtime'/(name+'.json'),identity)
        invalid=sorted(set(range(model.config.vocab_size))-set(tokenizer.get_vocab().values()))
        conditions=[('unwatermarked',0)]+[(method,h) for h in cfg['active_bits'] for method in ['fixed','prefix']]
        eos=model.generation_config.eos_token_id
        eos_ids=set(eos if isinstance(eos,list) else [eos])-{None}
        generation_cfg=GenerationConfig(do_sample=True,temperature=cfg['temperature'],top_k=cfg['top_k'],
                 top_p=cfg['top_p'],max_new_tokens=cfg['max_new_tokens'],pad_token_id=tokenizer.pad_token_id,
                 eos_token_id=eos,bos_token_id=tokenizer.bos_token_id,use_cache=True)
        for method,h in conditions:
            wm=watermark(cfg,m['codebooks'],method,h,name,tokenizer,model) if h else None
            if wm:atomic_json(root/'partitions'/name/f'{method}_h{h}.json',wm.utils.manifest)
            processors=LogitsProcessorList()
            if invalid:processors.append(SuppressTokensLogitsProcessor(invalid,device='cuda'))
            if wm:processors.append(wm.logits_processor)
            for split in ['val','test']:
                groups=load_jsonl(root/'groups'/(split+'.jsonl'))
                for index,start in enumerate(range(0,len(groups),cfg['batch_size'])):
                    batch=groups[start:start+cfg['batch_size']];path=generation_path(root,name,method,h,split,index)
                    if path.exists():
                        old=load_jsonl(path)
                        if [r['group_id'] for r in old]!=[g['group_id'] for g in batch] or any(r['run_id']!=m['run_id'] for r in old):raise ValueError('Stale generation shard')
                        continue
                    encoded=tokenizer([g['prompt'] for g in batch],padding=True,return_tensors='pt').to('cuda')
                    width=encoded.input_ids.shape[1]
                    if width>cfg['max_prompt_tokens']:raise ValueError('Prompt exceeds stated budget')
                    seed=int(fingerprint([cfg['seed'],name,split,[g['group_id'] for g in batch]])[:8],16)
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);started=time.monotonic()
                    with torch.inference_mode():outputs=model.generate(**encoded,generation_config=generation_cfg,logits_processor=processors)
                    suffixes=[]
                    for ids in outputs[:,width:].tolist():
                        end=next((i+1 for i,value in enumerate(ids) if value in eos_ids),len(ids));suffixes.append(ids[:end])
                    ll=score_source_ppl(model,outputs,encoded.attention_mask,width,list(map(len,suffixes)))
                    texts=tokenizer.batch_decode(suffixes,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    rows=[]
                    for i,(g,ids,text,ppl) in enumerate(zip(batch,suffixes,texts,ll)):
                        rows.append({'run_id':m['run_id'],'group_id':g['group_id'],'source':g['source'],'model_id':name,
                           'split':split,'method':method,'active_bits':h,'fingerprint':m['codebooks'][str(h)][name] if h else None,
                           'seed':seed,'text':text,'prompt_sha256':fingerprint(g['prompt']),
                           'prompt_ids':encoded.input_ids[i][encoded.attention_mask[i].bool()].tolist(),
                           'generated_ids':ids,'ppl':ppl,'batch_seconds':time.monotonic()-started})
                    atomic_jsonl(path,rows)
                    atomic_json(root/'model_status'/(name+'.json'),{'phase':'generating','method':method,'active_bits':h,
                       'split':split,'completed_groups':start+len(batch),'total_groups':len(groups),'updated_utc':datetime.now(timezone.utc).isoformat()})
                    log(f'{name} {method} h={h} {split}: {start+len(batch)}/{len(groups)}')
        atomic_json(root/'model_status'/(name+'.json'),{'phase':'complete','updated_utc':datetime.now(timezone.utc).isoformat()})


def collect(root,m,cfg,method,h,split):
    rows=[]
    for name in cfg['models']:
        groups=load_jsonl(root/'groups'/(split+'.jsonl'))
        for index,start in enumerate(range(0,len(groups),cfg['batch_size'])):
            p=generation_path(root,name,method,h,split,index)
            if not p.exists():raise ValueError(f'Pending generation: {p}')
            saved=load_jsonl(p)
            if [r['group_id'] for r in saved]!=[g['group_id'] for g in groups[start:start+cfg['batch_size']]]:raise ValueError('Group mismatch')
            for r in saved:
                if r['run_id']!=m['run_id'] or r['model_id']!=name or r['method']!=method or r['active_bits']!=h:raise ValueError('Mixed run data')
            rows.extend(saved)
    return rows


def evaluate(root):
    ensure_writable_run(root)
    from colorfp_experiments.metrics import calibrate,evaluate_records
    root,m,cfg=read(root);torch.set_num_threads(1)
    # Scores depend on k, partition scheme and tokenizer, not h/target identity.
    tokenizers={name:load_tokenizer(spec) for name,spec in cfg['models'].items()}
    detectors={method:{name:watermark(cfg,m['codebooks'],method,4,name,tok) for name,tok in tokenizers.items()} for method in ['fixed','prefix']}
    summary={'run_id':m['run_id'],'num_bits':8,'config':cfg,'conditions':{},'baseline':{}}
    for split in ['val','test']:summary['baseline'][split]=ppl_summary(collect(root,m,cfg,'unwatermarked',0,split),cfg)
    for h in cfg['active_bits']:
        for method in ['fixed','prefix']:
            scored={}
            for split in ['val','test']:
                output=root/'scores'/f'{method}_h{h}'/(split+'.jsonl')
                if output.exists():
                    records=load_jsonl(output)
                    if any(r['run_id']!=m['run_id'] for r in records):raise ValueError('Stale detector scores')
                else:
                    records=[]
                    for r in collect(root,m,cfg,method,h,split):
                        scores={}
                        for name,detector in detectors[method].items():
                            result=detector.detect_watermark(r['text'])
                            scores[name]={key:result[key] for key in ['z_scores','color_counts','num_tokens','sufficient_evidence','partition_id']}
                        records.append({**r,'scores':scores})
                    atomic_jsonl(output,records)
                scored[split]=records
            threshold,curve=calibrate(scored['val'],m['codebooks'][str(h)],cfg['threshold_grid'])
            test,predicted=evaluate_records(scored['test'],m['codebooks'][str(h)],threshold)
            output=root/'results'/f'{method}_h{h}'
            atomic_json(output/'calibration.json',{'selection_split':'val','threshold':threshold,'curve':curve})
            atomic_jsonl(output/'test_predictions.jsonl',[{'group_id':r['group_id'],'source':r['source'],'model_id':r['model_id'],
                    'prediction':p,'ppl':r['ppl']} for r,p in zip(scored['test'],predicted)])
            report={'method':method,'active_bits':h,'threshold':threshold,'test':test,
                'ppl':ppl_summary(scored['test'],cfg),'codebook':m['codebooks'][str(h)]}
            atomic_json(output/'metrics.json',report);summary['conditions'][f'{method}_h{h}']=report
            atomic_json(root/'summary.partial.json',summary)
            atomic_json(root/'STATUS.json',{'phase':'scoring','method':method,'active_bits':h,'updated_utc':datetime.now(timezone.utc).isoformat()})
            log(f'EVALUATED {method} h={h}: F1={100*test["macro_f1"]:.2f}, source PPL={report["ppl"]["macro_geometric_ppl"]:.3f}')
    atomic_json(root/'summary.json',summary)
    atomic_json(root/'STATUS.json',{'phase':'scored','updated_utc':datetime.now(timezone.utc).isoformat()})


def ppl_summary(rows,cfg):
    per_model={}
    for name in cfg['models']:
        selected=[r for r in rows if r['model_id']==name]
        n=sum(r['ppl']['scored_tokens'] for r in selected);loss=sum(r['ppl']['nll_sum'] for r in selected)
        per_model[name]={'nll_sum':loss,'tokens':n,'mean_nll':loss/n,'ppl':math.exp(loss/n),'texts':len(selected),
                         'mean_generated_tokens':n/len(selected)}
    return {'macro_geometric_ppl':math.exp(sum(m['mean_nll'] for m in per_model.values())/len(per_model)),
            'per_model':per_model,'definition':'exp(mean over models of each model token-weighted test NLL)'}


def main():
    p=argparse.ArgumentParser(__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--config',default=str(HERE/'protocol.json'));prep.add_argument('--run-dir',required=True)
    gen=sub.add_parser('generate');gen.add_argument('--run-dir',required=True);gen.add_argument('--model',required=True)
    ev=sub.add_parser('evaluate');ev.add_argument('--run-dir',required=True)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.config,a.run_dir)
    elif a.command=='generate':generate(a.run_dir,a.model)
    else:evaluate(a.run_dir)

if __name__=='__main__':main()
