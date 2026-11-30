"""Fresh, text-specific causal likelihoods aligned to common word/space spans."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from .common import HERE,RUN,protocol,atomic_json,atomic_jsonl,fingerprint,load_jsonl,status,sha
from .modelio import load_model,load_tokenizer,make_watermark
from .scoring import generation_rows


MASKED_TARGET_NLL = -math.log(1e-12)


def corpus(root,variant,seed,split):
    cfg=protocol()
    actual_seed=cfg['generation_seeds'][0] if split=='train' else seed
    return generation_rows(root,variant,cfg['active_bits'],actual_seed,split)


def feature_path(root,variant,seed,split,provider):
    return Path(root)/'features'/variant/str(seed)/split/(provider+'.jsonl')


def align_offsets(text,offsets,losses):
    """Mean token NLL over overlapping character spans, including each whitespace."""
    sums=np.zeros(len(text),dtype=np.float64);coverage=np.zeros(len(text),dtype=np.int64)
    for (start,end),loss in zip(offsets,losses):
        start=max(0,start);end=min(len(text),end)
        if end>start:
            sums[start:end]+=loss;coverage[start:end]+=1
    values=np.divide(sums,coverage,out=np.zeros_like(sums),where=coverage>0)
    spans=list(re.finditer(r'\S+|\s',text));word_nll=[]
    for span in spans:
        word_nll.append(float(values[span.start():span.end()].mean()))
    if len(word_nll)<2:word_nll=[0.,0.]
    return {'mean_nll':float(np.mean(losses)) if losses else 0.,'begin_word':0,
            'word_nll':word_nll,'num_tokens':len(losses),
            'word_spans':[[span.start(),span.end()] for span in spans],
            'alignment':'HF character offsets -> mean NLL per word/individual whitespace'}


class Provider:
    def __init__(self,name,source_model=False):
        self.cfg=protocol();self.name=name;self.source_model=source_model
        spec=(self.cfg['models'] if source_model else self.cfg['proxy_models'])[name]
        self.spec=spec;self.tokenizer=load_tokenizer(spec);self.model=load_model(spec)
        self.offset_tokenizer=self.tokenizer
        import transformers
        directory=Path(spec['path']);marker=directory/'COLORFP_DOWNLOAD.json'
        weights=json.loads(marker.read_text()) if marker.exists() else {
            'files':{path.name:{'bytes':path.stat().st_size,'sha256':sha(path)} for path in sorted(directory.glob('*.safetensors'))}}
        self.identity={'provider':name,'source_model':source_model,'weight_identity':weights,
                       'torch':str(torch.__version__),'transformers':transformers.__version__,
                       'code_sha256':{path.name:sha(path) for path in [Path(__file__),Path(__file__).with_name('modelio.py')]},
                       'protocol_sha256':sha(HERE/'configs/protocol.json')}
        self.identity_hash=fingerprint(self.identity)
        self.watermark=make_watermark(name,'fixed',model=self.model,tokenizer=self.tokenizer,device='cuda') if source_model else None
        if source_model:
            self.invalid=self.watermark.utils.invalid_output_ids.to('cuda')
        else:
            vocab=set(self.tokenizer.get_vocab().values());size=self.model.get_output_embeddings().weight.shape[0]
            self.invalid=torch.tensor(sorted(set(range(size))-vocab),dtype=torch.long,device='cuda')

    def encode(self,text):
        try:
            encoded=self.offset_tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        except (NotImplementedError,ValueError,TypeError):
            path=Path(self.spec['path'])/'tokenizer.json'
            self.offset_tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(path))
            encoded=self.offset_tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        native=self.tokenizer.encode(text,add_special_tokens=False)
        if encoded['input_ids']!=native:raise ValueError('Offset bridge changed native token IDs')
        ids=native[:1024];offsets=encoded['offset_mapping'][:1024]
        initial=self.tokenizer.bos_token_id
        if initial is None:initial=self.tokenizer.eos_token_id
        if initial is None:raise ValueError('Likelihood provider has no BOS/EOS context token')
        return [initial]+ids,offsets

    @torch.inference_mode()
    def batch(self,rows,watermarked=False):
        encoded=[self.encode(row['text']) for row in rows]
        inputs=self.tokenizer.pad([{'input_ids':ids,'attention_mask':[1]*len(ids)} for ids,_ in encoded],padding=True,return_tensors='pt').to('cuda')
        torch.cuda.synchronize();started=time.monotonic()
        logits=self.model(**inputs,use_cache=False).logits
        output=[]
        bias=self.watermark.utils.bias.to('cuda',dtype=logits.dtype) if watermarked and self.watermark is not None else None
        for j,((ids,offsets),row) in enumerate(zip(encoded,rows)):
            begin=inputs['input_ids'].shape[1]-len(ids);scores=logits[j,begin:begin+len(ids)-1]
            target=torch.tensor(ids[1:],device='cuda');losses=[]
            for start in range(0,len(target),32):
                values=scores[start:start+32].float()
                if bias is not None:values=values+bias.float()
                if self.invalid.numel():values[:,self.invalid]=-float('inf')
                targets=target[start:start+32]
                loss=torch.nn.functional.cross_entropy(values,targets,reduction='none')
                masked=torch.isin(targets,self.invalid)
                loss=loss.masked_fill(masked,MASKED_TARGET_NLL)
                if not torch.isfinite(loss).all():
                    raise ValueError(f'Nonfinite likelihood for {self.name}, sample {row["sample_id"]}')
                losses.extend(loss.cpu().tolist())
            raw=align_offsets(row['text'],offsets,losses)
            raw['masked_target_count']=int(torch.isin(target,self.invalid).sum())
            output.append({'sample_id':row['sample_id'],'text_sha256':row['text_sha256'],'raw':raw,'provider_identity_sha256':self.identity_hash})
        torch.cuda.synchronize();seconds=time.monotonic()-started
        for record in output:record['amortized_forward_seconds']=seconds/len(rows)
        return output


def extract(name,root=RUN,source_model=False):
    cfg=protocol();provider=Provider(name,source_model);torch.set_num_threads(2)
    atomic_json(Path(root)/'feature_provider_manifests'/(name+'.json'),provider.identity)
    directory='candidate_features' if source_model else 'features'
    for variant in ['plain','fixed']:
        for split in ['train','val','test']:
            seeds=cfg['generation_seeds'][:1] if split=='train' else cfg['generation_seeds']
            for seed in seeds:
                rows=corpus(root,variant,seed,split)
                path=Path(root)/directory/variant/str(seed)/split/(name+'.jsonl')
                saved=load_jsonl(path) if path.exists() else [];cache={row['sample_id']:row for row in saved};output=[]
                for start in range(0,len(rows),4):
                    batch=rows[start:start+4]
                    reusable=all(row['sample_id'] in cache and cache[row['sample_id']]['text_sha256']==row['text_sha256'] and cache[row['sample_id']].get('provider_identity_sha256')==provider.identity_hash for row in batch)
                    records=[cache[row['sample_id']] for row in batch] if reusable else provider.batch(batch,watermarked=source_model and variant=='fixed')
                    output.extend(records)
                    if start%100==0:
                        atomic_jsonl(path,output);status('features_'+name,'extracting',variant=variant,seed=seed,split=split,completed=start+len(batch),total=len(rows),source_model=source_model)
                atomic_jsonl(path,output)
                print('FEATURES',name,variant,seed,split,len(output),flush=True)
    status('features_'+name,'complete',source_model=source_model)


def raw_features(root,variant,seed,split,candidates=False):
    cfg=protocol();models=cfg['models'] if candidates else cfg['proxy_models'];directory='candidate_features' if candidates else 'features';result={}
    for name in models:
        path=Path(root)/directory/variant/str(seed)/split/(name+'.jsonl')
        result[name]={row['sample_id']:row for row in load_jsonl(path)}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--provider',required=True);parser.add_argument('--run-dir',default=str(RUN));parser.add_argument('--source-model',action='store_true');args=parser.parse_args()
    extract(args.provider,args.run_dir,args.source_model)
