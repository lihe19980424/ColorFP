"""Train POGER from author-provided seven-model features, without paid APIs."""
from provenance.paths import resolve_config
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import RobertaModel, RobertaTokenizer

from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint
from .data import load_data
from .model import Model

HERE=Path(__file__).resolve().parent


def log(message):print(datetime.now(timezone.utc).isoformat(),message,flush=True)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save_pt(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pt.tmp');torch.save(value,temporary);temporary.replace(path)


def status(root,phase,**values):
    atomic_json(root/'STATUS.json',{'phase':phase,'updated_at':datetime.now(timezone.utc).isoformat(),**values})


def manifest_for(cfg):
    paths=[*HERE.glob('*.py'),HERE.parents[1]/'colorfp_experiments/data.py']
    data=[Path(cfg['dataset_dir'])/(s+'.jsonl') for s in ['train','test']]
    data += [Path(cfg['feature_dir'])/(s+'_poger_feature.jsonl') for s in ['train','test']]
    data += [Path(cfg['ood_dir'])/n/(s+'.jsonl') for n in cfg['scenarios'] if n!='in_distribution' for s in ['train','test']]
    model=Path(cfg['roberta_path'])
    result={'config':cfg,'code_sha256':{str(p):digest(p) for p in paths},
        'data_sha256':{str(p):digest(p) for p in data},
        'roberta_sha256':{p.name:digest(p) for p in [model/n for n in ['config.json','model.safetensors','vocab.json','merges.txt','tokenizer_config.json']]},
        'upstream':json.loads((HERE/'upstream/SOURCE_MANIFEST.json').read_text()),
        'feature_sources':json.loads((Path(cfg['feature_dir'])/'SOURCE_MANIFEST.json').read_text()),
        'torch':str(torch.__version__),'cuda':torch.version.cuda,
        'device':torch.cuda.get_device_name(0),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'exact_paper_reproduction':False,
        'differences':['Author-provided precomputed features; historical resampling settings not fully verifiable.',
            'Frozen RoBERTa eval-mode semantic cache; public trainer leaves encoder dropout enabled.',
            'Predeclared final-epoch checkpoint; no test monitoring or checkpoint tuning.',
            'Seed 2026 rather than public default 2024; public architectural attention ordering retained.']}
    result['run_id']=fingerprint(result)
    return result


def semantic_cache(root,records,cfg,run_id):
    """Cache selected frozen RoBERTa states, identical to gathering full states."""
    chunks=root/'semantic_cache';chunks.mkdir(exist_ok=True)
    encoder=None;tokenizer=None;parts=[];chunk_size=128
    for start in range(0,len(records),chunk_size):
        end=min(start+chunk_size,len(records));path=chunks/f'{start:06d}_{end:06d}.pt'
        ids=[r['sample_id'] for r in records[start:end]]
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['run_id']!=run_id or saved['sample_ids']!=ids:raise ValueError('Stale semantic cache')
            parts.append(saved['semantic']);continue
        if encoder is None:
            tokenizer=RobertaTokenizer.from_pretrained(cfg['roberta_path'],local_files_only=True)
            encoder=RobertaModel.from_pretrained(cfg['roberta_path'],local_files_only=True).cuda().eval()
            encoder.requires_grad_(False)
        values=[]
        for offset in range(start,end,cfg['semantic_batch_size']):
            batch=records[offset:min(offset+cfg['semantic_batch_size'],end)]
            inputs=tokenizer([r['text'] for r in batch],padding='max_length',truncation=True,
                   max_length=cfg['max_length'],return_tensors='pt').to('cuda')
            # Zero representative slots use CLS exactly as the official Dataset.
            indices=torch.zeros(len(batch),cfg['k'],dtype=torch.long,device='cuda')
            for j,row in enumerate(batch):
                positions=row['target_roberta_idx']
                if any(i>=int(inputs['attention_mask'][j].sum()) for i in positions):
                    raise ValueError('Feature representative points into padding/truncated text')
                indices[j,:len(positions)]=torch.tensor(positions,device='cuda')
            with torch.inference_mode():
                hidden=encoder(**inputs).last_hidden_state
                selected=hidden.gather(1,indices.unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
            values.append(selected.cpu().clone())
        tensor=torch.cat(values)
        save_pt(path,{'run_id':run_id,'sample_ids':ids,'semantic':tensor})
        parts.append(tensor)
        status(root,'semantic_cache',completed=end,total=len(records))
        log(f'RoBERTa semantic cache: {end}/{len(records)}')
    del encoder
    torch.cuda.empty_cache()
    return torch.cat(parts)


def probability_tensor(records,cfg):
    result=torch.zeros(len(records),cfg['k'],cfg['nfeat'])
    for i,r in enumerate(records):
        matrix=torch.tensor(r['est_prob_list'],dtype=torch.float32).T
        result[i,:len(matrix)]=matrix
    return result


def collate(ids,prob,semantic,cfg):
    # Semantic cache already gathers the representative slots; use identity gather.
    return (prob[ids].cuda(),semantic[ids].cuda(),
            torch.arange(cfg['k'],device='cuda').expand(len(ids),-1))


@torch.inference_mode()
def evaluate(model,ids,records,prob,semantic,cfg):
    model.eval();predictions=[];scores=[]
    for start in range(0,len(ids),cfg['batch_size']):
        batch=ids[start:start+cfg['batch_size']]
        logits=model(*collate(batch,prob,semantic,cfg));scores.extend(logits.softmax(-1).cpu().tolist())
        predictions.extend(logits.argmax(-1).cpu().tolist())
    truth=[records[i]['label_int'] for i in ids]
    p,r,f,s=precision_recall_fscore_support(truth,predictions,labels=list(range(len(cfg['labels']))),zero_division=0)
    metrics={'num_samples':len(ids),'accuracy':accuracy_score(truth,predictions),'macro_f1':float(f.mean()),
             'classes':{name:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,name in enumerate(cfg['labels'])},
             'confusion_labels':cfg['labels'],'confusion_matrix':confusion_matrix(truth,predictions,labels=list(range(len(cfg['labels'])))).tolist()}
    output=[{'sample_id':records[i]['sample_id'],'group_id':records[i]['group_id'],'source':records[i]['source'],
             'text_sha256':hashlib.sha256(records[i]['text'].encode()).hexdigest(),
             'true_label':records[i]['label'],'predicted_label':cfg['labels'][pred],
             'class_probabilities':score} for i,pred,score in zip(ids,predictions,scores)]
    return metrics,output


def train(root,records,scenarios,prob,semantic,cfg,run_id):
    reports={}
    for scenario,subsets in scenarios.items():
        out=root/'results'/scenario;out.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():reports[scenario]=json.loads((out/'metrics.json').read_text());continue
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        model=Model(cfg['nfeat'],len(cfg['labels']),cfg['dropout'],cfg['k']).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        last=out/'last.pt';curve=[];first=1
        if last.exists():
            checkpoint=torch.load(last,map_location='cpu',weights_only=False)
            if checkpoint['run_id']!=run_id:raise ValueError('Stale checkpoint')
            model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
            first=checkpoint['epoch']+1;curve=checkpoint['curve']
            torch.set_rng_state(checkpoint['rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        training=subsets['train']
        atomic_json(out/'split_ids.json',{s:[records[i]['sample_id'] for i in ids] for s,ids in subsets.items()})
        for epoch in range(first,cfg['epochs']+1):
            status(root,'training',scenario=scenario,epoch=epoch,total_epochs=cfg['epochs'])
            model.train();order=np.random.default_rng(cfg['seed']+epoch).permutation(training).tolist()
            total=0.;started=time.monotonic()
            for start in range(0,len(order),cfg['batch_size']):
                batch=order[start:start+cfg['batch_size']]
                target=torch.tensor([records[i]['label_int'] for i in batch],device='cuda')
                optimizer.zero_grad(set_to_none=True)
                logits=model(*collate(batch,prob,semantic,cfg))
                loss=torch.nn.functional.cross_entropy(logits,target)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(batch)
            curve.append({'epoch':epoch,'training_loss':total/len(training),'seconds':time.monotonic()-started})
            save_pt(last,{'run_id':run_id,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                    'epoch':epoch,'curve':curve,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()})
            atomic_json(out/'training_curve.json',curve)
            log(f'{scenario} epoch={epoch}/{cfg["epochs"]} train_loss={curve[-1]["training_loss"]:.6f} seconds={curve[-1]["seconds"]:.1f}')
        save_pt(out/'final_model.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        metrics,predictions=evaluate(model,subsets['test'],records,prob,semantic,cfg)
        report={'run_id':run_id,'scenario':scenario,'train_n':len(training),'validation_n':0,
                'checkpoint_epoch':cfg['epochs'],'checkpoint_selection':cfg['checkpoint_selection'],'test':metrics}
        atomic_jsonl(out/'test_predictions.jsonl',predictions)
        atomic_json(out/'metrics.json',report);reports[scenario]=report
        log(f'EVALUATED {scenario} Macro-F1={metrics["macro_f1"]:.6f}')
        del model,optimizer
        torch.cuda.empty_cache()
    atomic_json(root/'results/summary.json',reports)
    lines=['# POGER — 作者公开特征八分类复现','','| 场景 | Macro-F1 (%) | 论文对照 (%) | Test N |','|---|---:|---:|---:|']
    paper={'in_distribution':91.67,'QA2W':89.00,'W2QA':84.19}
    for name,r in reports.items():lines.append(f'| {name} | {100*r["test"]["macro_f1"]:.2f} | {paper[name]:.2f} | {r["test"]["num_samples"]} |')
    lines+=['','作者公开的七模型概率特征；冻结 RoBERTa 使用 eval 模式；固定最后一轮模型。',
            '公开特征的历史采样配置不可完全核实，不声称完整端到端精确复现。详见 README.md。','']
    (root/'results/RESULTS.md').write_text('\n'.join(lines))
    status(root,'complete',metrics_available=True);log('COMPLETE')


def run(args):
    cfg=resolve_config(json.loads(Path(args.config).read_text()));root=Path(args.run_dir).resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select an A800 GPU')
        torch.set_num_threads(6)
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        total=torch.cuda.get_device_properties(0).total_memory
        free,_=torch.cuda.mem_get_info()
        budget=int(cfg['gpu_memory_limit_gib']*1024**3)
        if free<budget+1024**3:raise RuntimeError('Insufficient free GPU memory for independent run')
        torch.cuda.set_per_process_memory_fraction(budget/total,0)
        manifest=manifest_for(cfg)
        p=root/'manifest.json'
        if p.exists() and json.loads(p.read_text())['run_id']!=manifest['run_id']:raise ValueError('Code/config/data changed: use a new run')
        atomic_json(p,manifest)
        records,scenarios=load_data(cfg)
        if args.limit_groups:
            for subsets in scenarios.values():
                for split,ids in subsets.items():subsets[split]=ids[:args.limit_groups*8]
            needed=sorted({i for subsets in scenarios.values() for ids in subsets.values() for i in ids})
            mapping={old:new for new,old in enumerate(needed)};records=[records[i] for i in needed]
            scenarios={n:{s:[mapping[i] for i in ids] for s,ids in v.items()} for n,v in scenarios.items()}
        split_identity=fingerprint({'sample_ids':[r['sample_id'] for r in records],'scenarios':scenarios,'limit_groups':args.limit_groups})
        split_path=root/'split_identity.json'
        if split_path.exists() and json.loads(split_path.read_text())['identity']!=split_identity:raise ValueError('Changed data limit or splits')
        atomic_json(split_path,{'identity':split_identity,'limit_groups':args.limit_groups,'scenarios':{n:{s:len(ids) for s,ids in v.items()} for n,v in scenarios.items()}})
        log(f'Verified {len(records)} feature/text pairs; scenarios: {json.loads(split_path.read_text())["scenarios"]}')
        cache_id=fingerprint([manifest['run_id'],split_identity])
        semantic=semantic_cache(root,records,cfg,cache_id);prob=probability_tensor(records,cfg)
        train(root,records,scenarios,prob,semantic,cfg,manifest['run_id'])


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--config',default=str(HERE/'protocol.json'))
    p.add_argument('--run-dir',required=True);p.add_argument('--limit-groups',type=int,default=0)
    run(p.parse_args())
