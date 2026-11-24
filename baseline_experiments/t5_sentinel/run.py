"""Fine-tune T5 to emit one sentinel class token followed by EOS."""
from provenance.archive import ensure_writable_run
from provenance.paths import resolve_config
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast

from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint, load_groups, load_jsonl
from baseline_experiments.sniffer.run import classification, domain_of, scenario_rows

HERE = Path(__file__).resolve().parent


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accumulation_groups(order, micro_batch, effective_batch):
    if effective_batch % micro_batch or effective_batch < micro_batch:
        raise ValueError("Effective batch must be a positive multiple of micro batch")
    for start in range(0, len(order), effective_batch):
        window = order[start:start+effective_batch]
        yield [window[i:i+micro_batch] for i in range(0, len(window), micro_batch)]


def sentinel_ids(tokenizer, count):
    ids = [tokenizer.convert_tokens_to_ids(f"<extra_id_{i}>") for i in range(count)]
    if len(set(ids)) != count or tokenizer.unk_token_id in ids:
        raise ValueError("Invalid sentinel label mapping")
    for i, value in enumerate(ids):
        if tokenizer.encode(f"<extra_id_{i}>", add_special_tokens=False) != [value]:
            raise ValueError("Sentinel is not one token")
    return ids


def collate(rows, tokenized, tokenizer, class_ids, labels, device):
    encoded = tokenizer.pad([tokenized[r['sample_id']] for r in rows], padding=True, return_tensors='pt')
    target = torch.tensor([[class_ids[labels.index(r['label'])], tokenizer.eos_token_id] for r in rows])
    return {k:v.to(device) for k,v in encoded.items()}, target.to(device)


@torch.inference_mode()
def evaluate(model, rows, tokenized, tokenizer, class_ids, cfg):
    model.eval()
    predictions, probabilities = [], []
    for offset in range(0, len(rows), cfg['micro_batch_size']):
        batch = rows[offset:offset+cfg['micro_batch_size']]
        inputs, _ = collate(batch, tokenized, tokenizer, class_ids, cfg['labels'], 'cuda')
        decoder = torch.full((len(batch),1),model.config.decoder_start_token_id,device='cuda',dtype=torch.long)
        # Exactly the first decoder step used by upstream generate(max_length=2),
        # with the attention mask supplied and no unused hidden states allocated.
        logits = model(**inputs, decoder_input_ids=decoder, use_cache=False).logits[:,0,class_ids]
        probs = logits.softmax(dim=-1).cpu().tolist()
        probabilities.extend(probs)
        predictions.extend(cfg['labels'][int(np.argmax(p))] for p in probs)
    metrics = classification([r['label'] for r in rows], predictions, cfg['labels'])
    return metrics, predictions, probabilities


def save_weights(path, model):
    temporary = path.with_suffix('.pt.tmp')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, temporary)
    temporary.replace(path)


def run(args):
    ensure_writable_run(args.run_dir)
    cfg = resolve_config(json.loads(Path(args.config).read_text()))
    root = Path(args.run_dir).resolve()
    spec = cfg['models']['t5-small']
    marker_path = Path(spec['path'])/'COLORFP_DOWNLOAD.json'
    started = time.monotonic()
    while not marker_path.exists() or json.loads(marker_path.read_text())['status'] != 'complete':
        if marker_path.exists() and json.loads(marker_path.read_text())['status']=='failed':
            raise RuntimeError('T5-small download failed; see download log')
        if time.monotonic()-started > 3600:
            raise TimeoutError('Waiting for T5-small weights exceeded one hour')
        atomic_json(root/'STATUS.json',{'phase':'waiting_for_weights','updated_at':datetime.now(timezone.utc).isoformat()})
        time.sleep(5)
    download = json.loads(marker_path.read_text())
    if download['revision'] != spec['revision']:
        raise ValueError('Incorrect backbone revision')
    if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Select an A800 GPU')
    torch.set_num_threads(6)
    tokenizer = T5TokenizerFast.from_pretrained(spec['path'],local_files_only=True,model_max_length=cfg['max_length'])
    ids = sentinel_ids(tokenizer,len(cfg['labels']))
    groups = load_groups(cfg['dataset_dir'])
    for direction in ('QA2W','W2QA'):
        official = load_groups(Path(cfg['ood_dir'])/direction)
        for split, values in official.items():
            domain = 'QA' if (direction=='QA2W')==(split!='test') else 'Writing'
            expected={g['source_rows_sha256'] for g in groups[split] if domain_of(g['source'])==domain}
            if expected!={g['source_rows_sha256'] for g in values}:
                raise ValueError('Official OOD grouping mismatch')
    samples={}
    for split,values in groups.items():
        rows=load_jsonl(Path(cfg['dataset_dir'])/f'{split}.jsonl')
        samples[split]=[{'sample_id':f'{split}:{i:05d}','group_id':values[i//8]['group_id'],
                         'label':r['label'],'source':r['source'],'domain':domain_of(r['source']),'text':r['text']}
                        for i,r in enumerate(rows)]
    manifest={'config':cfg,'code_sha256':{str(Path(__file__)):digest(__file__),
                'shared_sniffer_run':digest(HERE.parent/'sniffer/run.py'),
                'shared_data':digest(HERE.parents[1]/'colorfp_experiments/data.py')},
              'dataset_sha256':{s:digest(Path(cfg['dataset_dir'])/f'{s}.jsonl') for s in samples},
              'upstream':json.loads((HERE/'upstream/SOURCE_MANIFEST.json').read_text()),
              'backbone':download,'class_sentinel_ids':dict(zip(cfg['labels'],ids)),
              'torch':str(torch.__version__),'device':torch.cuda.get_device_name(0),'exact_poger_reproduction':False}
    manifest['run_id']=fingerprint(manifest)
    if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text())['run_id']!=manifest['run_id']:
        raise ValueError('Run directory contains a different configuration')
    atomic_json(root/'manifest.json',manifest)
    tokenized={};truncations={}
    for split,rows in samples.items():
        lengths=tokenizer([r['text'] for r in rows],truncation=False)['input_ids']
        truncations[split]=sum(len(x)>cfg['max_length'] for x in lengths)
        encoded=tokenizer([r['text'] for r in rows],truncation=True,max_length=cfg['max_length'])
        for i,r in enumerate(rows):
            tokenized[r['sample_id']]={k:encoded[k][i] for k in ('input_ids','attention_mask')}
    atomic_json(root/'tokenization_audit.json',{'truncated_examples':truncations,'max_length':cfg['max_length']})
    reports={}
    for scenario in cfg['scenarios']:
        out=root/'results'/scenario
        out.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():
            reports[scenario]=json.loads((out/'metrics.json').read_text());continue
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        train_rows=scenario_rows(samples['train'],scenario,'train')
        validation=scenario_rows(samples['val'],scenario,'val')
        testing=scenario_rows(samples['test'],scenario,'test')
        model=T5ForConditionalGeneration.from_pretrained(spec['path'],local_files_only=True,
                torch_dtype=torch.float32,attn_implementation='eager').to('cuda')
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        best=-1.;best_epoch=None;curve=[];first_epoch=1
        checkpoint=out/'last.pt'
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            best=state['best'];best_epoch=state['best_epoch'];curve=state['curve'];first_epoch=state['epoch']+1
            torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        for epoch in range(first_epoch,cfg['epochs']+1):
            atomic_json(root/'STATUS.json',{'phase':'training','scenario':scenario,'epoch':epoch,
                        'total_epochs':cfg['epochs'],'updated_at':datetime.now(timezone.utc).isoformat(),'metrics_available':False})
            model.train();order=np.random.default_rng(cfg['seed']+epoch).permutation(len(train_rows)).tolist()
            total_loss=0.;start=time.monotonic()
            for batches in accumulation_groups(order,cfg['micro_batch_size'],cfg['effective_batch_size']):
                optimizer.zero_grad(set_to_none=True)
                count=sum(len(b) for b in batches)
                for indices in batches:
                    batch=[train_rows[i] for i in indices]
                    inputs,target=collate(batch,tokenized,tokenizer,ids,cfg['labels'],'cuda')
                    loss=model(**inputs,labels=target,use_cache=False).loss
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    (loss*len(batch)/count).backward()
                    total_loss+=float(loss.detach())*len(batch)
                optimizer.step()
            metrics,_,_=evaluate(model,validation,tokenized,tokenizer,ids,cfg)
            if metrics['accuracy']>best:
                best=metrics['accuracy'];best_epoch=epoch;save_weights(out/'best.pt',model)
            curve.append({'epoch':epoch,'train_loss':total_loss/len(train_rows),'val_accuracy':metrics['accuracy'],
                          'val_macro_f1':metrics['macro_f1'],'seconds':time.monotonic()-start})
            atomic_json(out/'selection.json',{'best_epoch':best_epoch,'selection_split':'val',
                        'criterion':cfg['selection'],'validation_accuracy':best,'curve':curve,
                        'training_sample_ids':[r['sample_id'] for r in train_rows],
                        'validation_sample_ids':[r['sample_id'] for r in validation]})
            state={'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'best':best,
                   'best_epoch':best_epoch,'curve':curve,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            tmp=checkpoint.with_suffix('.pt.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
            log(f'{scenario} epoch={epoch}/{cfg["epochs"]} val_acc={metrics["accuracy"]:.4f} val_F1={metrics["macro_f1"]:.4f} seconds={curve[-1]["seconds"]:.1f}')
        model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
        # Best checkpoint is frozen before computing test predictions.
        test,predicted,probs=evaluate(model,testing,tokenized,tokenizer,ids,cfg)
        atomic_jsonl(out/'test_predictions.jsonl',[{'sample_id':r['sample_id'],'group_id':r['group_id'],'source':r['source'],
                      'true_label':r['label'],'predicted_label':p,'probabilities':v} for r,p,v in zip(testing,predicted,probs)])
        report={'run_id':manifest['run_id'],'scenario':scenario,'test':test,'best_epoch':best_epoch,
                'train_n':len(train_rows),'val_n':len(validation),'selection':'validation accuracy'}
        atomic_json(out/'metrics.json',report);reports[scenario]=report
        del model,optimizer,state;torch.cuda.empty_cache()
        log(f'EVALUATED {scenario} test_F1={test["macro_f1"]:.6f}')
    atomic_json(root/'results/summary.json',reports)
    base=reports['in_distribution']['test']['macro_f1']
    lines=['# T5-Sentinel — POGER 八分类复现','','| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |','|---|---:|---:|---:|']
    for name,r in reports.items():
        f=r['test']['macro_f1'];change=f'{100*(f/base-1):+.2f}%' if base else 'undefined'
        lines.append(f'| {name} | {100*f:.2f} | {change} | {r["test"]["num_samples"]} |')
    lines+=['','| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |','|---|---:|---:|---:|']
    for label in cfg['labels']:
        lines.append('| '+label+' | '+' | '.join(f'{100*reports[s]["test"]["classes"][label]["f1"]:.2f}' for s in cfg['scenarios'])+' |')
    lines+=['','使用官方原始无水印八分类数据；T5-small、15 epochs、lr=1e-4、有效 batch=128。',
            '每个方向仅源域 train 更新权重、源域 val 按 accuracy 选择 checkpoint。',
            '适配差异：八个 sentinel 类别、FP32 训练、正确平均梯度累积、推理提供 attention mask；保留完整 POGER 回答，不套用 SnifferBench 的 LLaMA 专用裁剪。',
            'POGER 未公开其完整 T5-Sentinel 训练配置，本次采用原方法官方参数，不能保证逐数值一致。','']
    (root/'results/RESULTS.md').write_text('\n'.join(lines))
    atomic_json(root/'STATUS.json',{'phase':'complete','updated_at':datetime.now(timezone.utc).isoformat(),'metrics_available':True})
    log(f'COMPLETE {root/"results/RESULTS.md"}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default=str(HERE/'protocol.json'))
    parser.add_argument('--run-dir',required=True)
    run(parser.parse_args())
