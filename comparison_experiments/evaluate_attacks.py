"""Recompute attack-time features; report source attribution accuracy and F1.

POGER is explicitly unavailable for attacked texts when only the author's
clean seven-channel feature file is available. Never reuse clean probabilities.
"""
from provenance.paths import resolve_config
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,LlamaTokenizer,T5ForConditionalGeneration,T5TokenizerFast
from colorfp_experiments.data import atomic_json,atomic_jsonl,fingerprint,load_jsonl
from baseline_experiments.sniffer.features import align,aligned_arrays,extract_features
from baseline_experiments.sniffer.run import classification
from .subsets import LABELS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PILOT=HERE/'runs/attack_pilot'
ORIGINAL=ROOT/'baseline_experiments'
PARENTS={'sniffer':ORIGINAL/'sniffer/runs/poger8_blackbox_seed2026',
 't5_sentinel':ORIGINAL/'t5_sentinel/runs/poger8_seed2026',
 'seqxgpt':ORIGINAL/'seqxgpt/runs/poger8_blackbox_seed2026'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variants():
    records=[]
    source_rows=load_jsonl(PILOT/'samples.jsonl')
    ready=[kind for kind in ['substitution','paraphrase'] if all((PILOT/kind/(fingerprint(r['id'])+'.json')).exists() for r in source_rows)]
    for row in source_rows:
        records.append({**row,'variant':'clean','sample_id':'clean:'+row['id']})
        for kind in ready:
            path=PILOT/kind/(fingerprint(row['id'])+'.json')
            attacked=json.loads(path.read_text())
            assert attacked['source_text_sha256']==hashlib.sha256(row['text'].encode()).hexdigest()
            records.append({**attacked,'variant':kind,'sample_id':kind+':'+row['id']})
    return records


def proxy_features(rows):
    cfg=resolve_config(json.loads((ORIGINAL/'sniffer/protocol.json').read_text()));columns=[]
    for name,spec in cfg['models'].items():
        output=PILOT/'proxy_features'/f'{name}_{fingerprint([(r["sample_id"],r["text"]) for r in rows])[:12]}.jsonl'
        if output.exists():
            saved=load_jsonl(output)
            if [r['sample_id'] for r in saved]!=[r['sample_id'] for r in rows]:raise ValueError('Changed attack feature samples')
            if any(r['text_sha256']!=hashlib.sha256(s['text'].encode()).hexdigest() for r,s in zip(saved,rows)):raise ValueError('Stale attack features')
            columns.append({r['sample_id']:r for r in saved});continue
        tokenizer=(LlamaTokenizer if spec['tokenizer']=='llama' else AutoTokenizer).from_pretrained(spec['path'],local_files_only=True)
        tokenizer.padding_side='right'
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        model=AutoModelForCausalLM.from_pretrained(spec['path'],local_files_only=True,torch_dtype=torch.float16,
              low_cpu_mem_usage=True,attn_implementation='eager').cuda().eval();saved=[]
        for offset in range(0,len(rows),4):
            batch=rows[offset:offset+4]
            encoded=tokenizer([r['text'] for r in batch],padding=True,truncation=True,max_length=cfg['max_tokens'],return_tensors='pt').to('cuda')
            lengths=encoded.attention_mask.sum(1).tolist()
            with torch.inference_mode():
                logits=model(**encoded,use_cache=False).logits
                losses=torch.nn.functional.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),encoded.input_ids[:,1:].reshape(-1),reduction='none').reshape(len(batch),-1).cpu()
            ids=encoded.input_ids.cpu()
            for i,row in enumerate(batch):
                n=lengths[i]
                if n<2:raise ValueError('Attack output has insufficient proxy tokens')
                saved.append({'sample_id':row['sample_id'],'text_sha256':hashlib.sha256(row['text'].encode()).hexdigest(),
                         **align(row['text'],ids[i,:n].tolist(),losses[i,:n-1].tolist(),tokenizer,spec['tokenizer'])})
            del logits,losses,encoded
        atomic_jsonl(output,saved);columns.append({r['sample_id']:r for r in saved})
        del model;gc.collect();torch.cuda.empty_cache()
    return {r['sample_id']:[c[r['sample_id']] for c in columns] for r in rows}


def store(method,k,rows,predicted,checkpoint):
    out=PILOT/'results'/f'{method}_{k}class';out.mkdir(parents=True,exist_ok=True)
    reports={};labels=LABELS[k] if k in LABELS else json.loads((ORIGINAL/'sniffer/protocol.json').read_text())['labels']
    for kind in ['clean','substitution','paraphrase']:
        selected=[(r,p) for r,p in zip(rows,predicted) if r['variant']==kind]
        if not selected:continue
        truth=[r['label'] for r,p in selected];pred=[p for r,p in selected]
        m=classification(truth,pred,labels);reports[kind]=m
    atomic_jsonl(out/'predictions.jsonl',[{'sample_id':r['sample_id'],'true_label':r['label'],
                   'predicted_label':p,'variant':r['variant'],'source':r['source']} for r,p in zip(rows,predicted)])
    atomic_json(out/'metrics.json',{'method':method,'classes':k,'checkpoint':str(checkpoint),
               'checkpoint_sha256':sha(checkpoint),'pilot_only':True,'metrics':reports})
    print('PILOT',method,k,{s:{'accuracy':m['accuracy'],'macro_f1':m['macro_f1']} for s,m in reports.items()},flush=True)


def baseline_predictions(method,k,all_rows,raw):
    root=PARENTS[method] if k==8 else HERE/f'runs/{method}_{k}class'
    scenario=root/'results/in_distribution'
    weights=scenario/('classifier.pt' if method=='sniffer' else 'best.pt')
    if not weights.exists() or not (scenario/'metrics.json').exists():return
    old=PILOT/'results'/f'{method}_{k}class/metrics.json'
    if old.exists():
        saved=json.loads(old.read_text())
        expected={r['variant'] for r in all_rows}
        if saved['checkpoint_sha256']==sha(weights) and expected<=set(saved['metrics']):return
    cfg=resolve_config(json.loads((root/'manifest.json').read_text())['config']);labels=cfg['labels']
    rows=[r for r in all_rows if r['corpus']=='original_unwatermarked' and r['label'] in labels]
    with torch.inference_mode():
        if method=='sniffer':
            norm=json.loads((scenario/'normalizer.json').read_text())['training_means']
            x=torch.tensor(np.stack([extract_features(raw[r['sample_id']],norm) for r in rows]),device='cuda')
            model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],300),torch.nn.Dropout(cfg['dropout']),torch.nn.ReLU(),
                torch.nn.Linear(300,300),torch.nn.Dropout(cfg['dropout']),torch.nn.ReLU(),torch.nn.Linear(300,k)).cuda().eval()
            model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
            predicted=[labels[i] for i in model(x).argmax(1).tolist()]
        elif method=='seqxgpt':
            from baseline_experiments.seqxgpt.model import SeqXGPT,decode,majority
            from baseline_experiments.seqxgpt.run import collate
            model=SeqXGPT(2,k,cfg['max_length']).cuda().eval()
            model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
            features={r['sample_id']:aligned_arrays(raw[r['sample_id']]).T.astype(np.float32) for r in rows}
            predicted=[]
            for offset in range(0,len(rows),cfg['batch_size']):
                x,y,lengths=collate(rows[offset:offset+cfg['batch_size']],features,cfg)
                logits=model(x,lengths);paths=decode(logits[:,:int(lengths.max())],lengths)
                predicted.extend(labels[majority(path)] for path in paths)
        else:
            from baseline_experiments.t5_sentinel.run import sentinel_ids,evaluate
            path=cfg['models']['t5-small']['path'];tokenizer=T5TokenizerFast.from_pretrained(path,local_files_only=True)
            model=T5ForConditionalGeneration.from_pretrained(path,local_files_only=True).cuda().eval()
            model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
            tokenized={r['sample_id']:tokenizer(r['text'],truncation=True,max_length=cfg['max_length']) for r in rows}
            _,predicted,_=evaluate(model,rows,tokenized,tokenizer,sentinel_ids(tokenizer,k),cfg)
    store(method,k,rows,predicted,weights)
    del model;gc.collect();torch.cuda.empty_cache()


def colorfp(rows):
    from colorfp_experiments.run import load_tokenizer,make_watermark
    from colorfp_experiments.metrics import predict,classification_metrics
    cfg=resolve_config(json.loads((ROOT/'colorfp_experiments/protocol.json').read_text()))
    parent=ROOT/'colorfp_experiments/runs/poger_prefix50_seed2026/results/summary.json'
    thresholds=json.loads(parent.read_text())
    for setting in ['3','5']:
        subset=[r for r in rows if r['corpus']==f'colorfp_watermarked_{setting}class']
        detectors={name:make_watermark(cfg,setting,name,load_tokenizer(cfg['models'][name])) for name in cfg['fingerprints'][setting]}
        predictions=[]
        for r in subset:
            scores={name:d.detect_watermark(r['text']) for name,d in detectors.items()}
            predictions.append(predict(scores,cfg['fingerprints'][setting],thresholds[setting]['threshold']))
        reports={}
        for variant in ['clean','substitution','paraphrase']:
            selected=[(r,p) for r,p in zip(subset,predictions) if r['variant']==variant]
            if not selected:continue
            reports[variant]=classification_metrics([r['label'] for r,p in selected],[p for r,p in selected],list(detectors))
        out=PILOT/'results'/f'colorfp_{setting}class'
        atomic_json(out/'metrics.json',{'method':'ColorFP(fixed)','classes':int(setting),'pilot_only':True,
                      'corpus':'watermarked continuation; differs from baseline original responses','metrics':reports})
        atomic_jsonl(out/'predictions.jsonl',[{'sample_id':r['sample_id'],'variant':r['variant'],'true_label':r['label'],'predicted_label':p} for r,p in zip(subset,predictions)])
        print('PILOT ColorFP',setting,{v:m['accuracy'] for v,m in reports.items()},flush=True)


def dna(rows):
    from baseline_experiments.dna_gpt.run import infer_candidate
    from baseline_experiments.dna_gpt.scores import choose
    cfg=resolve_config(json.loads((ORIGINAL/'dna_gpt/protocol_k3.json').read_text()));root=PILOT/'dna_resampling'
    records=[]
    for r in rows:
        if r['corpus']!='original_unwatermarked' or r['label'] not in LABELS[5]:continue
        cut=len(r['text'])//2
        records.append({**r,'id':fingerprint(r['sample_id']),'prefix':r['text'][:cut],'suffix':r['text'][cut:],
                        'text_sha256':hashlib.sha256(r['text'].encode()).hexdigest()})
    atomic_json(root/'manifest.json',{'config':cfg,'sample_text_hashes':{r['id']:r['text_sha256'] for r in records},'pilot_only':True})
    for name in cfg['models']:infer_candidate(root,cfg,records,name)
    for k in [3,5]:
        subset=[r for r in records if r['label'] in LABELS[k]]
        for score in ['wscore','bscore']:
            predicted=[]
            for r in subset:
                values=[json.loads((root/'candidates'/name/(r['id']+'.json')).read_text())['scores'][score] for name in LABELS[k]]
                predicted.append(choose(values,LABELS[k]))
            store('dna_'+score,k,subset,predicted,root/'manifest.json')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--skip-dna',action='store_true');args=parser.parse_args()
    torch.set_num_threads(6);rows=variants()
    colorfp(rows)
    raw=proxy_features([r for r in rows if r['corpus']=='original_unwatermarked'])
    for method in ['sniffer','t5_sentinel','seqxgpt']:
        for k in [8,3,5]:baseline_predictions(method,k,rows,raw)
    atomic_json(PILOT/'results/poger_unavailable.json',{'status':'not_evaluated',
        'reason':'Author clean-text probabilities cannot be reused on attacked text. Full seven-provider resampling requires unavailable GPT-3.5/GPT-4 model access and verified channel identities; no API calls made.'})
    if not args.skip_dna:dna(rows)
    atomic_json(PILOT/'EVALUATION_STATUS.json',{'phase':'complete_for_current_checkpoints','pilot_only':True,
        'unavailable':['Original POGER attacked-text seven-model probability features','Original DNA-GPT human class','Original ColorFP GPT-3.5/GPT-4 watermarks']})

if __name__=='__main__':main()
