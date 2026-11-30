"""POGER-local: frozen RoBERTa and fresh five-channel white-box likelihoods.

The original POGER probability-estimation API protocol is not claimed here.
Selection and the published fusion head are reused; every feature belongs to
the new text, and all candidate models are queried regardless of its label.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import RobertaModel, RobertaTokenizerFast

from baseline_experiments.poger.model import Model
from baseline_experiments.poger.selection import select_positions
from .common import HERE, RUN, atomic_json, fingerprint, protocol, sha, status
from .baselines import SCENARIOS, frozen_rows, save_report, save_state
from .features import raw_features
from .report import write_table, mean_std
from provenance.paths import resource_root


def span_nll(raw,offsets):
    result=[]
    for begin,end in offsets:
        total=count=0.
        for (left,right),value in zip(raw['word_spans'],raw['word_nll']):
            overlap=max(0,min(end,right)-max(begin,left))
            total+=overlap*value;count+=overlap
        result.append(total/count if count else float('nan'))
    return result


def make_features(root,variant,seed,samples):
    cfg=protocol();names=list(cfg['models']);torch.set_num_threads(1)
    folder=resource_root('models')/'roberta-base'
    tok=RobertaTokenizerFast.from_pretrained(folder,local_files_only=True)
    encoder=None;features={}
    for split,rows in samples.items():
        actual_seed=cfg['generation_seeds'][0] if split=='train' else seed
        candidates=raw_features(root,variant,actual_seed,split,candidates=True)
        proxies=raw_features(root,variant,actual_seed,split)
        proxy_name=next(iter(cfg['proxy_models']))
        for i,row in enumerate(rows):
            path=Path(root)/'poger_local/features'/variant/str(actual_seed)/split/(fingerprint(row['sample_id'])+'.pt')
            identity=fingerprint([row['text_sha256'],sha(Path(__file__)),
                [candidates[n][row['sample_id']]['provider_identity_sha256'] for n in names],
                proxies[proxy_name][row['sample_id']]['provider_identity_sha256']])
            if path.exists():
                old=torch.load(path,map_location='cpu',weights_only=True)
                if old['identity_sha256']!=identity:raise ValueError('Stale POGER-local features')
                features[row['sample_id']]=old;continue
            item=tok(row['text'],max_length=512,truncation=True,return_offsets_mapping=True)
            offsets=item.pop('offset_mapping')
            values=span_nll(proxies[proxy_name][row['sample_id']]['raw'],offsets)
            eligible=[j for j,(b,e) in enumerate(offsets) if e>b]
            selected=select_positions(values,eligible=eligible,n=100,delta=1.2,k=10,skip_prefix=20,profile='paper')
            probability=torch.zeros(10,len(names))
            for column,name in enumerate(names):
                feature=candidates[name][row['sample_id']]
                if feature['text_sha256']!=row['text_sha256']:raise ValueError('POGER-local candidate text mismatch')
                aligned=span_nll(feature['raw'],offsets)
                chosen=[aligned[j] for j in selected]
                if not all(np.isfinite(value) for value in chosen):raise ValueError('Candidate feature lacks selected-token coverage')
                probability[:len(selected),column]=torch.tensor(chosen)
            if encoder is None:
                encoder=RobertaModel.from_pretrained(folder,local_files_only=True).cuda().eval()
                encoder.requires_grad_(False)
            inputs={k:torch.tensor([v],device='cuda') for k,v in item.items()}
            with torch.inference_mode():
                hidden=encoder(**inputs).last_hidden_state[0]
                representatives=selected+[0]*(10-len(selected))
                semantic=hidden[representatives].cpu().clone()
            record={'identity_sha256':identity,'probability':probability,'semantic':semantic,
                    'selected_roberta_positions':selected,'selection_proxy':proxy_name,
                    'text_sha256':row['text_sha256']}
            save_state(path,record);features[row['sample_id']]=record
            if i%100==0:status('poger_local_features','extracting',variant=variant,seed=seed,split=split,completed=i+1,total=len(rows))
    del encoder;torch.cuda.empty_cache()
    return features


def batch(rows,features,labels):
    prob=torch.stack([features[r['sample_id']]['probability'] for r in rows]).cuda()
    semantic=torch.stack([features[r['sample_id']]['semantic'] for r in rows]).cuda()
    target=torch.tensor([labels.index(r['model_id']) for r in rows],device='cuda')
    return prob,semantic,torch.arange(10,device='cuda').expand(len(rows),-1),target


@torch.inference_mode()
def infer(model,rows,features,labels):
    model.eval();predicted=[]
    for start in range(0,len(rows),64):
        prob,semantic,indices,target=batch(rows[start:start+64],features,labels)
        predicted.extend(labels[i] for i in model(prob,semantic,indices).argmax(-1).tolist())
    return predicted


def run(root):
    cfg=protocol();torch.set_num_threads(4)
    if 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    original=json.loads((HERE.parent/'baseline_experiments/poger/protocol.json').read_text())
    reports={};table=[]
    for variant in ['plain','fixed']:
        for seed in cfg['generation_seeds']:
            complete=frozen_rows(root,variant,seed,list(cfg['models']),'in_distribution')
            features=make_features(root,variant,seed,complete)
            for setting,labels in cfg['settings'].items():
                for scenario in SCENARIOS:
                    rows=frozen_rows(root,variant,seed,labels,scenario)
                    out=Path(root)/'baselines/poger_local'/variant/setting/str(seed)/scenario
                    out.mkdir(parents=True,exist_ok=True)
                    identity={'variant':variant,'setting':setting,'seed':seed,'scenario':scenario,
                        'code_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'configs/protocol.json'),
                        'feature_identity':fingerprint([(r['sample_id'],features[r['sample_id']]['identity_sha256']) for values in rows.values() for r in values]),
                        'method':'POGER-local white-box adaptation; five native likelihood channels; frozen RoBERTa; published fusion head',
                        'selection':'fixed final epoch, no test/validation checkpoint selection','epochs':original['epochs']}
                    manifest=out/'manifest.json'
                    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('POGER-local identity changed')
                    atomic_json(manifest,identity)
                    key='/'.join([variant,setting,str(seed),scenario])
                    if (out/'metrics.json').exists():reports[key]=json.loads((out/'metrics.json').read_text());continue
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    model=Model(len(cfg['models']),len(labels),original['dropout'],10).cuda()
                    optimizer=torch.optim.Adam(model.parameters(),lr=original['learning_rate'],weight_decay=original['weight_decay'])
                    started=time.monotonic();curve=[]
                    for epoch in range(1,original['epochs']+1):
                        model.train();order=np.random.default_rng(seed+epoch).permutation(len(rows['train']))
                        for start in range(0,len(order),64):
                            subset=[rows['train'][i] for i in order[start:start+64]]
                            prob,semantic,indices,target=batch(subset,features,labels)
                            optimizer.zero_grad(set_to_none=True)
                            loss=torch.nn.functional.cross_entropy(model(prob,semantic,indices),target)
                            if not torch.isfinite(loss):raise ValueError('Nonfinite POGER-local loss')
                            loss.backward();optimizer.step()
                        curve.append({'epoch':epoch,'last_batch_loss':float(loss.detach())})
                        status('poger_local','training',run=str(out),epoch=epoch)
                    save_state(out/'final.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
                    predicted=infer(model,rows['test'],features,labels)
                    report=save_report(out,rows['test'],predicted,labels,{'identity':identity,'curve':curve,
                        'training_seconds':time.monotonic()-started,'zero_representative_test_samples':sum(not features[r['sample_id']]['selected_roberta_positions'] for r in rows['test'])})
                    reports[key]=report;del model,optimizer;torch.cuda.empty_cache()
    for variant in ['plain','fixed']:
        for setting in cfg['settings']:
            for scenario in SCENARIOS:
                values=[reports['/'.join([variant,setting,str(seed),scenario])]['test']['macro_f1'] for seed in cfg['generation_seeds']]
                table.append(['POGER-local',variant,setting,scenario.replace('_',r'\_'),mean_std(values,100)])
    atomic_json(HERE/'results/poger_local.json',reports)
    write_table(HERE/'tables/poger_local.tex','POGER-local with fresh features on modern-model texts.',
                ['Method','Corpus','Classes','Scenario','Macro-F1 (\\%)'],table,
                'This is an explicit white-box adaptation: native local likelihoods replace API resampling estimates. It is reported separately from the historical POGER reproduction.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run-dir',default=str(RUN));args=parser.parse_args();run(args.run_dir)
