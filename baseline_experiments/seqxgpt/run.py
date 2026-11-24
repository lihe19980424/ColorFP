"""SeqXGPT training on verified raw proxy NLL caches from the Sniffer run."""
from provenance.archive import ensure_writable_run
from provenance.paths import resolve_config
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from colorfp_experiments.data import atomic_json,atomic_jsonl,fingerprint
from baseline_experiments.sniffer.run import read_run,load_samples,raw_for,scenario_rows,classification
from baseline_experiments.sniffer.features import aligned_arrays
from .model import SeqXGPT,bmes_targets,decode,majority

HERE=Path(__file__).resolve().parent


def log(message):print(datetime.now(timezone.utc).isoformat(),message,flush=True)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collate(rows,features,cfg):
    length=[min(len(features[r['sample_id']]),cfg['max_length']) for r in rows]
    # Match official fixed 1024-position padding and convolution boundary behavior.
    x=torch.zeros(len(rows),cfg['max_length'],cfg['proxy_count'])
    y=torch.full((len(rows),cfg['max_length']),-1,dtype=torch.long)
    for i,(row,n) in enumerate(zip(rows,length)):
        x[i,:n]=torch.from_numpy(features[row['sample_id']][:n].copy())
        y[i,:n]=torch.tensor(bmes_targets(n,cfg['labels'].index(row['label'])))
    return x.cuda(),y.cuda(),torch.tensor(length,device='cuda')


@torch.inference_mode()
def evaluate(model,rows,features,cfg):
    model.eval();predicted=[];paths=[];loss_sum=0.;tokens=0
    for offset in range(0,len(rows),cfg['batch_size']):
        batch=rows[offset:offset+cfg['batch_size']]
        x,y,lengths=collate(batch,features,cfg);logits=model(x,lengths)
        loss_sum+=float(torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-1,reduction='sum'))
        tokens+=int(lengths.sum())
        # Padding emissions are not needed for Viterbi and can be removed.
        batch_paths=decode(logits[:,:int(lengths.max())],lengths)
        predicted.extend(cfg['labels'][majority(p)] for p in batch_paths);paths.extend(batch_paths)
    return classification([r['label'] for r in rows],predicted,cfg['labels']),predicted,paths,loss_sum/tokens


def run(args):
    ensure_writable_run(args.run_dir)
    cfg=resolve_config(json.loads(Path(args.config).read_text()));root=Path(args.run_dir).resolve()
    if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    torch.set_num_threads(6)
    cache,parent,parent_cfg=read_run(cfg['cache_run'])
    if len(parent_cfg['models'])!=cfg['proxy_count'] or cfg['labels']!=parent_cfg['labels']:raise ValueError('Cache proxy/class mismatch')
    manifest={'config':cfg,'cache_run_id':parent['run_id'],'parent_manifest_sha256':digest(cache/'manifest.json'),
              'code_sha256':{str(p):digest(p) for p in [Path(__file__),HERE/'model.py',HERE.parent/'sniffer/run.py',HERE.parent/'sniffer/features.py']},
              'upstream':json.loads((HERE/'upstream/SOURCE_MANIFEST.json').read_text()),
              'proxy_manifests':{name:json.loads((cache/'model_manifests'/f'{name}.json').read_text()) for name in parent_cfg['models']},
              'torch':str(torch.__version__),'device':torch.cuda.get_device_name(0),'exact_poger_reproduction':False}
    manifest['run_id']=fingerprint(manifest)
    if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text())['run_id']!=manifest['run_id']:raise ValueError('Run configuration changed')
    atomic_json(root/'manifest.json',manifest)
    samples={s:load_samples(cache,parent,s) for s in ('train','val')};features={}
    for split,rows in samples.items():
        raw=raw_for(cache,parent_cfg,split,rows)
        for row in rows:features[row['sample_id']]=aligned_arrays(raw[row['sample_id']]).T.astype(np.float32)
    reports={}
    for scenario in cfg['scenarios']:
        out=root/'results'/scenario;out.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():reports[scenario]=json.loads((out/'metrics.json').read_text());continue
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
        training=scenario_rows(samples['train'],scenario,'train');validation=scenario_rows(samples['val'],scenario,'val')
        model=SeqXGPT(cfg['proxy_count'],len(cfg['labels']),cfg['max_length']).cuda()
        no_decay=['bias','LayerNorm.weight']
        groups=[{'params':[p for n,p in model.named_parameters() if not any(v in n for v in no_decay)],'weight_decay':cfg['weight_decay']},
                {'params':[p for n,p in model.named_parameters() if any(v in n for v in no_decay)],'weight_decay':0.}]
        optimizer=torch.optim.AdamW(groups,lr=cfg['learning_rate'],betas=tuple(cfg['betas']),eps=1e-8)
        steps=math.ceil(len(training)/cfg['batch_size'])*cfg['epochs']
        scheduler=get_linear_schedule_with_warmup(optimizer,cfg['warmup_ratio']*steps,steps)
        best_key=None;best_epoch=None;curve=[];first=1;last=out/'last.pt'
        if last.exists():
            state=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
            first=state['epoch']+1;curve=state['curve'];best_key=tuple(state['best_key']);best_epoch=state['best_epoch']
            torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        for epoch in range(first,cfg['epochs']+1):
            atomic_json(root/'STATUS.json',{'phase':'training','scenario':scenario,'epoch':epoch,'total_epochs':cfg['epochs'],'updated_at':datetime.now(timezone.utc).isoformat(),'metrics_available':False})
            model.train();order=np.random.default_rng(cfg['seed']+epoch).permutation(len(training));total=0.;start=time.monotonic()
            for offset in range(0,len(order),cfg['batch_size']):
                batch=[training[i] for i in order[offset:offset+cfg['batch_size']]]
                x,y,lengths=collate(batch,features,cfg);optimizer.zero_grad(set_to_none=True);logits=model(x,lengths)
                loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-1)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();optimizer.step();scheduler.step();total+=float(loss.detach())
            metrics,_,_,val_loss=evaluate(model,validation,features,cfg)
            key=(metrics['macro_f1'],-val_loss,-epoch)
            if best_key is None or key>best_key:
                best_key=key;best_epoch=epoch;tmp=out/'best.pt.tmp';torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp);tmp.replace(out/'best.pt')
            curve.append({'epoch':epoch,'train_loss':total/math.ceil(len(training)/cfg['batch_size']),'val_macro_f1':metrics['macro_f1'],'val_sequence_loss':val_loss,'seconds':time.monotonic()-start})
            atomic_json(out/'selection.json',{'best_epoch':best_epoch,'criterion':cfg['selection'],'selection_split':'val','curve':curve,
                        'training_sample_ids':[r['sample_id'] for r in training],'validation_sample_ids':[r['sample_id'] for r in validation]})
            state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'curve':curve,'best_key':best_key,'best_epoch':best_epoch,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            tmp=last.with_suffix('.pt.tmp');torch.save(state,tmp);tmp.replace(last)
            log(f'{scenario} epoch={epoch}/{cfg["epochs"]} val_F1={metrics["macro_f1"]:.6f} seconds={curve[-1]["seconds"]:.1f}')
        model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
        if 'test' not in samples:
            samples['test']=load_samples(cache,parent,'test');raw=raw_for(cache,parent_cfg,'test',samples['test'])
            for row in samples['test']:features[row['sample_id']]=aligned_arrays(raw[row['sample_id']]).T.astype(np.float32)
        testing=scenario_rows(samples['test'],scenario,'test');metrics,predicted,paths,_=evaluate(model,testing,features,cfg)
        atomic_jsonl(out/'test_predictions.jsonl',[{'sample_id':r['sample_id'],'group_id':r['group_id'],'source':r['source'],'true_label':r['label'],'predicted_label':p,'bmes_tag_ids':path} for r,p,path in zip(testing,predicted,paths)])
        report={'run_id':manifest['run_id'],'scenario':scenario,'test':metrics,'best_epoch':best_epoch,'train_n':len(training),'val_n':len(validation)}
        atomic_json(out/'metrics.json',report);reports[scenario]=report;log(f'EVALUATED {scenario} test_F1={metrics["macro_f1"]:.6f}')
        del model,optimizer,scheduler,state;torch.cuda.empty_cache()
    atomic_json(root/'results/summary.json',reports)
    base=reports['in_distribution']['test']['macro_f1'];lines=['# SeqXGPT — POGER 八分类黑盒复现','','| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |','|---|---:|---:|---:|']
    for name,r in reports.items():
        f=r['test']['macro_f1'];change=f'{100*(f/base-1):+.2f}%' if base else 'undefined';lines.append(f'| {name} | {100*f:.2f} | {change} | {r["test"]["num_samples"]} |')
    lines+=['','| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |','|---|---:|---:|---:|']
    for label in cfg['labels']:lines.append('| '+label+' | '+' | '.join(f'{100*reports[s]["test"]["classes"][label]["f1"]:.2f}' for s in cfg['scenarios'])+' |')
    lines+=['','以两个代理的原始词级 NLL 训练 CNN+Transformer BMES 序列标注器，受约束解码后多数投票。',
            '每个方向仅源域 train/val 拟合和选 checkpoint；公开四通道结构适配为两个通道，细节与差异见 README.md。','']
    (root/'results/RESULTS.md').write_text('\n'.join(lines));atomic_json(root/'STATUS.json',{'phase':'complete','metrics_available':True,'updated_at':datetime.now(timezone.utc).isoformat()});log('COMPLETE')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',default=str(HERE/'protocol.json'));parser.add_argument('--run-dir',required=True);run(parser.parse_args())
