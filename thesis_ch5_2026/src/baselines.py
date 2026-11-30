"""Fresh supervised attribution heads on the shared modern-model corpus."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import T5ForConditionalGeneration,T5TokenizerFast,get_linear_schedule_with_warmup

from baseline_experiments.sniffer.features import fit_normalizer,extract_features,aligned_arrays
from baseline_experiments.seqxgpt.model import SeqXGPT,bmes_targets,decode,majority
from baseline_experiments.t5_sentinel.run import sentinel_ids,accumulation_groups
from colorfp_experiments.metrics import classification_metrics
from .common import HERE,RUN,protocol,atomic_json,atomic_jsonl,load_jsonl,fingerprint,sha,status
from .features import corpus,raw_features
from provenance.paths import resource_root

SCENARIOS=['in_distribution','QA_ID','Writing_ID','QA2W','W2QA']


def select(rows,labels,scenario,split):
    selected=[row for row in rows if row['model_id'] in labels]
    if scenario!='in_distribution':
        directions={'QA_ID':('QA','QA'),'Writing_ID':('Writing','Writing'),
                    'QA2W':('QA','Writing'),'W2QA':('Writing','QA')}
        source,target=directions[scenario]
        domain=source if split!='test' else target
        selected=[row for row in selected if row['domain']==domain]
    return selected


def frozen_rows(root,variant,seed,labels,scenario):
    return {split:select(corpus(root,variant,seed,split),labels,scenario,split)
            for split in ['train','val','test']}


def save_state(path,state):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pt.tmp');torch.save(state,temporary);temporary.replace(path)


def score_predictions(rows,predictions,labels):
    return classification_metrics([row['model_id'] for row in rows],predictions,labels)


def save_report(out,rows,predictions,labels,metadata):
    result=score_predictions(rows,predictions,labels)
    atomic_jsonl(out/'test_predictions.jsonl',[{k:row[k] for k in ['sample_id','group_id','model_id','source','domain']}|{'prediction':prediction}
                for row,prediction in zip(rows,predictions)])
    domains={domain:classification_metrics([r['model_id'] for r in rows if r['domain']==domain],
            [p for r,p in zip(rows,predictions) if r['domain']==domain],labels)
            for domain in sorted({r['domain'] for r in rows})}
    report={**metadata,'test':result,'test_by_domain':domains}
    atomic_json(out/'metrics.json',report)
    return report


def word_features(root,variant,seed,samples):
    cfg=protocol();output={};raw={}
    for split,rows in samples.items():
        actual=cfg['generation_seeds'][0] if split=='train' else seed
        files=raw_features(root,variant,actual,split)
        for row in rows:
            values=[]
            for name in cfg['proxy_models']:
                item=files[name][row['sample_id']]
                if item['text_sha256']!=row['text_sha256']:raise ValueError('Proxy feature text identity changed')
                values.append(item['raw'])
            raw[row['sample_id']]=values
            output[row['sample_id']]=aligned_arrays(values).T.astype(np.float32)
    return raw,output


def fit_sniffer(samples,raw,labels,out,seed):
    cfg=json.loads((HERE.parent/'baseline_experiments/sniffer/protocol.json').read_text())
    normalizer=fit_normalizer([raw[row['sample_id']] for row in samples['train']])
    atomic_json(out/'normalizer.json',{'training_means':normalizer,'training_sample_ids':[row['sample_id'] for row in samples['train']]})
    features={split:torch.tensor(np.stack([extract_features(raw[row['sample_id']],normalizer) for row in rows]),device='cuda') for split,rows in samples.items()}
    targets={split:torch.tensor([labels.index(row['model_id']) for row in rows],device='cuda') for split,rows in samples.items()}
    model=torch.nn.Sequential(torch.nn.Linear(features['train'].shape[1],300),torch.nn.Dropout(.5),torch.nn.ReLU(),
          torch.nn.Linear(300,300),torch.nn.Dropout(.5),torch.nn.ReLU(),torch.nn.Linear(300,len(labels))).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);best=None;curve=[]
    for epoch in range(1,cfg['epochs']+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(features['train']),targets['train']);loss.backward();optimizer.step()
        if not torch.isfinite(loss):raise ValueError('Nonfinite Sniffer loss')
        if epoch%cfg['validation_interval']==0:
            model.eval()
            with torch.inference_mode():
                logits=model(features['val']);val_loss=float(torch.nn.functional.cross_entropy(logits,targets['val']))
                predicted=[labels[i] for i in logits.argmax(-1).tolist()]
            metric=score_predictions(samples['val'],predicted,labels);key=(metric['macro_f1'],-val_loss,-epoch)
            curve.append({'epoch':epoch,'val_macro_f1':key[0],'val_loss':val_loss})
            if best is None or key>best:
                best=key;save_state(out/'best.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
            if epoch%1000==0:status('baseline_sniffer','training',run=str(out),epoch=epoch,best_validation_macro_f1=best[0])
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True));model.eval()
    with torch.inference_mode():predictions=[labels[i] for i in model(features['test']).argmax(-1).tolist()]
    return predictions,{'selection':'validation Macro-F1, then validation loss, then earlier epoch','curve':curve,'seed':seed}


def sequence_batch(rows,features,labels,max_length=1024):
    x=torch.zeros(len(rows),max_length,2);y=torch.full((len(rows),max_length),-1,dtype=torch.long);lengths=[]
    for i,row in enumerate(rows):
        values=features[row['sample_id']][:max_length];n=len(values);lengths.append(n)
        x[i,:n]=torch.from_numpy(values.copy());y[i,:n]=torch.tensor(bmes_targets(n,labels.index(row['model_id'])))
    return x.cuda(),y.cuda(),torch.tensor(lengths,device='cuda')


@torch.inference_mode()
def sequence_eval(model,rows,features,labels,batch_size=32):
    model.eval();predictions=[];total=0.;tokens=0
    for start in range(0,len(rows),batch_size):
        batch=rows[start:start+batch_size];x,y,lengths=sequence_batch(batch,features,labels)
        logits=model(x,lengths)
        total+=float(torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-1,reduction='sum'));tokens+=int(lengths.sum())
        paths=decode(logits[:,:int(lengths.max())],lengths)
        predictions.extend(labels[majority(path)] for path in paths)
    return predictions,total/tokens


def fit_seqxgpt(samples,features,labels,out,seed):
    cfg=json.loads((HERE.parent/'baseline_experiments/seqxgpt/protocol.json').read_text())
    model=SeqXGPT(2,len(labels),cfg['max_length']).cuda()
    groups=[{'params':[p for name,p in model.named_parameters() if not any(term in name for term in ['bias','LayerNorm.weight'])],'weight_decay':cfg['weight_decay']},
            {'params':[p for name,p in model.named_parameters() if any(term in name for term in ['bias','LayerNorm.weight'])],'weight_decay':0.}]
    optimizer=torch.optim.AdamW(groups,lr=cfg['learning_rate'],betas=tuple(cfg['betas']),eps=1e-8)
    steps=math.ceil(len(samples['train'])/cfg['batch_size'])*cfg['epochs']
    scheduler=get_linear_schedule_with_warmup(optimizer,int(cfg['warmup_ratio']*steps),steps)
    best=None;curve=[]
    for epoch in range(1,cfg['epochs']+1):
        model.train();order=np.random.default_rng(seed+epoch).permutation(len(samples['train']))
        for start in range(0,len(order),cfg['batch_size']):
            batch=[samples['train'][i] for i in order[start:start+cfg['batch_size']]]
            x,y,lengths=sequence_batch(batch,features,labels);optimizer.zero_grad(set_to_none=True);logits=model(x,lengths)
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-1)
            if not torch.isfinite(loss):raise ValueError('Nonfinite sequence loss')
            loss.backward();optimizer.step();scheduler.step()
        predicted,val_loss=sequence_eval(model,samples['val'],features,labels)
        metric=score_predictions(samples['val'],predicted,labels);key=(metric['macro_f1'],-val_loss,-epoch)
        if best is None or key>best:best=key;save_state(out/'best.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        curve.append({'epoch':epoch,'val_macro_f1':metric['macro_f1'],'val_loss':val_loss})
        atomic_json(out/'selection.partial.json',{'curve':curve});status('baseline_seqxgpt','training',run=str(out),epoch=epoch,best_validation_macro_f1=best[0])
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
    predictions,_=sequence_eval(model,samples['test'],features,labels)
    return predictions,{'selection':cfg['selection'],'curve':curve,'seed':seed}


def t5_batch(rows,tokenized,tokenizer,class_ids,labels):
    inputs=tokenizer.pad([tokenized[row['sample_id']] for row in rows],padding=True,return_tensors='pt').to('cuda')
    target=torch.tensor([[class_ids[labels.index(row['model_id'])],tokenizer.eos_token_id] for row in rows],device='cuda')
    return inputs,target


@torch.inference_mode()
def t5_eval(model,rows,tokenized,tokenizer,class_ids,labels):
    predictions=[];model.eval()
    for start in range(0,len(rows),16):
        batch=rows[start:start+16];inputs,_=t5_batch(batch,tokenized,tokenizer,class_ids,labels)
        decoder=torch.full((len(batch),1),model.config.decoder_start_token_id,device='cuda',dtype=torch.long)
        logits=model(**inputs,decoder_input_ids=decoder,use_cache=False).logits[:,0,class_ids]
        predictions.extend(labels[i] for i in logits.argmax(-1).tolist())
    return predictions


def fit_t5(samples,labels,out,seed):
    cfg=json.loads((HERE.parent/'baseline_experiments/t5_sentinel/protocol.json').read_text())
    path=resource_root('models')/'t5-small';tokenizer=T5TokenizerFast.from_pretrained(path,local_files_only=True)
    class_ids=sentinel_ids(tokenizer,len(labels));model=T5ForConditionalGeneration.from_pretrained(path,local_files_only=True).cuda()
    tokenized={row['sample_id']:tokenizer(row['text'],max_length=cfg['max_length'],truncation=True) for rows in samples.values() for row in rows}
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    best=None;curve=[]
    for epoch in range(1,cfg['epochs']+1):
        model.train();order=np.random.default_rng(seed+epoch).permutation(len(samples['train']))
        for window in accumulation_groups(order,cfg['micro_batch_size'],cfg['effective_batch_size']):
            optimizer.zero_grad(set_to_none=True);count=sum(len(indices) for indices in window)
            for indices in window:
                rows=[samples['train'][i] for i in indices];inputs,target=t5_batch(rows,tokenized,tokenizer,class_ids,labels)
                loss=model(**inputs,labels=target,use_cache=False).loss
                if not torch.isfinite(loss):raise ValueError('Nonfinite T5 loss')
                (loss*len(indices)/count).backward()
            optimizer.step()
        predicted=t5_eval(model,samples['val'],tokenized,tokenizer,class_ids,labels);metric=score_predictions(samples['val'],predicted,labels)
        key=(metric['accuracy'],-epoch)
        if best is None or key>best:best=key;save_state(out/'best.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        curve.append({'epoch':epoch,'val_accuracy':metric['accuracy'],'val_macro_f1':metric['macro_f1']})
        atomic_json(out/'selection.partial.json',{'curve':curve});status('baseline_t5','training',run=str(out),epoch=epoch,best_validation_accuracy=best[0])
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
    predictions=t5_eval(model,samples['test'],tokenized,tokenizer,class_ids,labels)
    return predictions,{'selection':cfg['selection'],'curve':curve,'seed':seed}


def run(method,root=RUN,variants=None):
    cfg=protocol();torch.set_num_threads(4)
    if 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    for variant in variants or ['fixed','plain']:
        for setting,labels in cfg['settings'].items():
            for seed in cfg['generation_seeds']:
                for scenario in SCENARIOS:
                    out=Path(root)/'baselines'/method/variant/setting/str(seed)/scenario
                    out.mkdir(parents=True,exist_ok=True)
                    rows=frozen_rows(root,variant,seed,labels,scenario)
                    identity={'method':method,'variant':variant,'classes':setting,'seed':seed,'scenario':scenario,
                        'code_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'configs/protocol.json'),
                        'baseline_protocol_sha256':sha(HERE.parent/'baseline_experiments'/method/'protocol.json'),
                        'text_sha256':{split:fingerprint([(row['sample_id'],row['text_sha256']) for row in samples]) for split,samples in rows.items()}}
                    file=out/'manifest.json'
                    if file.exists() and json.loads(file.read_text())!=identity:raise ValueError('Baseline run identity changed')
                    atomic_json(file,identity)
                    if (out/'metrics.json').exists():continue
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
                    started=time.monotonic()
                    if method=='t5_sentinel':predicted,selection=fit_t5(rows,labels,out,seed)
                    else:
                        raw,features=word_features(root,variant,seed,rows)
                        if method=='sniffer':predicted,selection=fit_sniffer(rows,raw,labels,out,seed)
                        elif method=='seqxgpt':predicted,selection=fit_seqxgpt(rows,features,labels,out,seed)
                        else:raise ValueError('Unknown supervised method')
                    atomic_json(out/'selection.json',selection)
                    report=save_report(out,rows['test'],predicted,labels,{'identity':identity,'training_seconds':time.monotonic()-started,
                        'train_n':len(rows['train']),'val_n':len(rows['val']),'selection':selection})
                    print('BASELINE',method,variant,setting,seed,scenario,report['test']['macro_f1'],flush=True)
                    torch.cuda.empty_cache()
    status('baseline_'+method,'complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--method',choices=['sniffer','seqxgpt','t5_sentinel'],required=True)
    parser.add_argument('--run-dir',default=str(RUN));parser.add_argument('--variants',nargs='+',choices=['fixed','plain']);args=parser.parse_args()
    run(args.method,args.run_dir,args.variants)
