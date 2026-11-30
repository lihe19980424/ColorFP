"""Local DNA-GPT supplement with K=3 on the new held-out modern-model texts."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from transformers import LogitsProcessorList

from baseline_experiments.dna_gpt.scores import black_scores, white_scores, choose
from colorfp_experiments.metrics import classification_metrics
from .common import HERE, RUN, atomic_json, atomic_jsonl, fingerprint, protocol, sha, status
from .generation import trim_generated
from .scoring import generation_rows
from .modelio import load_model, load_tokenizer, make_watermark
from .report import mean_std, write_table

MASKED_TARGET_LOGPROB = math.log(1e-12)
LEGACY_CODE_SHA256 = 'de84d4b9c048cfef5c875a4c080961f64e3470fef263e73703f9854f8c4137e4'


@torch.inference_mode()
def logprob(model,prefix,suffix,processors):
    if not suffix:
        return None,None,0
    ids=torch.tensor([prefix+suffix],device=model.device)
    logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
    total=0.
    for start in range(0,len(suffix),16):
        offset=len(prefix)+start
        values=logits[:,offset-1:offset-1+min(16,len(suffix)-start)].float()
        # Fixed fingerprints have a context-independent bias. Apply exactly
        # the same valid-vocabulary and watermark distributions as resampling.
        for processor in processors:
            values=processor(ids[:,:offset],values.squeeze(0)).unsqueeze(0)
        targets=ids[0,offset:offset+values.shape[1]]
        values=values.squeeze(0)
        masked=torch.isneginf(values.gather(1,targets[:,None]).squeeze(1))
        if masked.any():
            total+=int(masked.sum())*MASKED_TARGET_LOGPROB
            values,targets=values[~masked],targets[~masked]
        if targets.numel():
            loss=torch.nn.functional.cross_entropy(values,targets,reduction='sum')
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite DNA-GPT likelihood on an unmasked target')
            total-=float(loss)
    return total/len(suffix),total,len(suffix)


def infer(candidate,root):
    cfg=protocol();torch.set_num_threads(1)
    if 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    spec=cfg['models'][candidate];tok=load_tokenizer(spec);model=load_model(spec)
    identity={'candidate':candidate,'revision':spec['revision'],'k':3,'truncate_ratio':.5,
              'max_new_tokens':cfg['max_new_tokens'],'temperature':cfg['temperature'],
              'code_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'configs/protocol.json'),
              'conditioning':'plain self-prefix continuation without task/chat wrapper',
              'fixed_distribution':'candidate-specific fixed fingerprint bias plus valid vocabulary mask',
              'masked_target_logprob':MASKED_TARGET_LOGPROB}
    identity_hash=fingerprint(identity)
    # Legacy records serialized successfully only when all scores were finite.
    legacy_identity={key:value for key,value in identity.items() if key!='masked_target_logprob'}
    legacy_identity['code_sha256']=LEGACY_CODE_SHA256
    accepted_hashes={identity_hash,fingerprint(legacy_identity)}
    directory=Path(root)/'dna_gpt/candidates'/candidate;directory.mkdir(parents=True,exist_ok=True)
    with (directory/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(directory/'manifest.json',identity)
        eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos] if eos is not None else [])
        for variant in ['plain','fixed']:
            wm=make_watermark(candidate,'fixed',model=model,tokenizer=tok,device='cuda')
            processors=LogitsProcessorList([wm._valid_vocabulary_processor])
            if variant=='fixed':processors.append(wm.logits_processor)
            for seed in cfg['generation_seeds']:
                rows=generation_rows(root,variant,4,seed,'test')
                for i,row in enumerate(rows):
                    path=directory/variant/str(seed)/(fingerprint(row['sample_id'])+'.json')
                    if path.exists():
                        old=json.loads(path.read_text())
                        if old['identity_sha256'] not in accepted_hashes or old['text_sha256']!=row['text_sha256']:raise ValueError('Stale DNA-GPT cache')
                        continue
                    started=time.monotonic();text=row['text'];boundary=int(.5*len(text))
                    prefix=tok.encode(text[:boundary],add_special_tokens=True)
                    suffix=tok.encode(text[boundary:],add_special_tokens=False)
                    sampling_seed=int(fingerprint([seed,candidate,row['sample_id'],'dna-k3'])[:8],16)
                    torch.manual_seed(sampling_seed);torch.cuda.manual_seed_all(sampling_seed)
                    if not prefix or not suffix:
                        samples=[];means=[None];totals=[None];counts=[0];score={**black_scores(text[boundary:],[]),**white_scores(None,[],None,[])}
                    else:
                        x=torch.tensor([prefix],device='cuda')
                        with torch.inference_mode():
                            generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                                logits_processor=processors,do_sample=True,num_return_sequences=3,
                                temperature=cfg['temperature'],top_k=0,top_p=1.,
                                max_new_tokens=cfg['max_new_tokens'],pad_token_id=tok.pad_token_id)
                        samples=[trim_generated(ids,eos) for ids in generated[:,len(prefix):].tolist()]
                        values=[logprob(model,prefix,s,processors) for s in [suffix,*samples]]
                        means,totals,counts=map(list,zip(*values))
                        regenerated=tok.batch_decode(samples,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                        score={**black_scores(text[boundary:],regenerated),**white_scores(means[0],means[1:],totals[0],totals[1:])}
                    atomic_json(path,{'sample_id':row['sample_id'],'text_sha256':row['text_sha256'],
                        'identity_sha256':identity_hash,'sampling_seed':sampling_seed,'scores':score,
                        'prefix_ids':prefix,'original_suffix_ids':suffix,'regenerated_ids':samples,
                        'logprob_means':means,'logprob_sums':totals,'scored_token_counts':counts,
                        'seconds':time.monotonic()-started})
                    if i%20==0:status('dna_'+candidate,'resampling',variant=variant,seed=seed,completed=i+1,total=len(rows))
        status('dna_'+candidate,'complete')


def evaluate(root):
    cfg=protocol();results={};table=[]
    for variant in ['plain','fixed']:
        for setting,names in cfg['settings'].items():
            for score_name in ['bscore','wscore']:
                runs=[]
                for seed in cfg['generation_seeds']:
                    rows=[r for r in generation_rows(root,variant,4,seed,'test') if r['model_id'] in names];predictions=[]
                    for row in rows:
                        values=[]
                        for name in names:
                            path=Path(root)/'dna_gpt/candidates'/name/variant/str(seed)/(fingerprint(row['sample_id'])+'.json')
                            record=json.loads(path.read_text())
                            if record['text_sha256']!=row['text_sha256']:raise ValueError('DNA-GPT source text changed')
                            values.append(record['scores'][score_name])
                        predicted=choose(values,names)
                        if predicted=='insufficient_evidence':predicted='__insufficient_evidence__'
                        predictions.append({k:row[k] for k in ['sample_id','group_id','model_id','source','domain']}|
                                           {'prediction':predicted,'candidate_scores':values,
                                            'tied':all(v is not None for v in values) and values.count(max(values))>1})
                    metrics=classification_metrics([r['model_id'] for r in predictions],[r['prediction'] for r in predictions],names)
                    runs.append({'seed':seed,'test':metrics,'ties':sum(r['tied'] for r in predictions)})
                    atomic_jsonl(Path(root)/'results/dna_gpt'/variant/setting/score_name/str(seed)/'predictions.jsonl',predictions)
                results[f'{variant}/{setting}/{score_name}']=runs
                table.append(['DNA-GPT '+('Black' if score_name=='bscore' else 'White'),variant,setting,mean_std([r['test']['macro_f1'] for r in runs],100)])
    atomic_json(HERE/'results/dna_gpt.json',{'protocol':'five local candidates, self-prefix continuation, K=3; supplement, not exact historical POGER experiment',
        'tie_policy':'predeclared class order; tie counts retained',
        'masked_target_probability_floor':1e-12,'results':results})
    write_table(HERE/'tables/dna_gpt.tex','Local DNA-GPT on the new modern-model corpus.',
                ['Method','Corpus','Classes','Macro-F1 (\\%)'],table,
                '$K=3$ local regenerations per candidate. Fixed-corpus candidates use their registered fingerprints. Targets masked by the vocabulary use a likelihood floor of $10^{-12}$.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--candidate');parser.add_argument('--run-dir',default=str(RUN));args=parser.parse_args()
    infer(args.candidate,args.run_dir) if args.candidate else evaluate(args.run_dir)
