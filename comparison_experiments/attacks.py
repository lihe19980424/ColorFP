"""Local, detector-independent token substitution and DIPPER paraphrasing.

Substitution budget is floor(0.30 * original RoBERTa BPE token count), not a
fraction of whitespace words. Attacks never receive the source label/prediction.
"""
from provenance.paths import resource_path
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from transformers import AutoTokenizer,AutoModelForMaskedLM,T5Tokenizer,T5ForConditionalGeneration
from colorfp_experiments.data import atomic_json,atomic_jsonl,load_jsonl,fingerprint

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def seed_for(text,kind):return int(hashlib.sha256((kind+'2026'+text).encode()).hexdigest()[:8],16)


def replacement_budget(token_count,ratio=.3):
    if not 0<=ratio<=1:raise ValueError('Invalid ratio')
    return math.floor(token_count*ratio)


class Substitution:
    def __init__(self):
        path=resource_path('${MODEL_ROOT}/roberta-base')
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        self.model=AutoModelForMaskedLM.from_pretrained(path,local_files_only=True).cuda().eval()

    def edit(self,text):
        t=self.tokenizer;ids=t.encode(text,add_special_tokens=False)
        eligible=[i for i,value in enumerate(ids) if re.fullmatch(r'Ġ?[A-Za-z]+',t.convert_ids_to_tokens(value))]
        required=replacement_budget(len(ids));rng=random.Random(seed_for(text,'substitution'))
        if len(eligible)<required:raise ValueError('Insufficient lexical positions for exact 30% original-token budget')
        positions=sorted(rng.sample(eligible,required));changed=list(ids);audit=[]
        for start in range(0,len(positions),16):
            group=positions[start:start+16];windows=[];offsets=[]
            for position in group:
                left=max(0,min(position-255,len(ids)-510));window=ids[left:left+510]
                index=position-left+1;window=[t.bos_token_id,*window,t.eos_token_id]
                window[index]=t.mask_token_id;windows.append(window);offsets.append(index)
            width=max(map(len,windows));x=torch.full((len(windows),width),t.pad_token_id,device='cuda',dtype=torch.long)
            mask=torch.zeros_like(x)
            for j,window in enumerate(windows):x[j,:len(window)]=torch.tensor(window,device='cuda');mask[j,:len(window)]=1
            with torch.inference_mode():logits=self.model(x,attention_mask=mask).logits
            for j,position in enumerate(group):
                original=t.convert_ids_to_tokens(ids[position]);candidates=logits[j,offsets[j]].topk(500).indices.tolist()
                valid=[v for v in candidates if v!=ids[position] and
                       re.fullmatch(r'Ġ?[A-Za-z]+',t.convert_ids_to_tokens(v)) and
                       t.convert_ids_to_tokens(v).startswith('Ġ')==original.startswith('Ġ')]
                if not valid:raise ValueError('MLM found no boundary-compatible nonidentity substitution')
                changed[position]=valid[0];audit.append({'position':position,'before_id':ids[position],'after_id':valid[0]})
        assert sum(a!=b for a,b in zip(ids,changed))==required
        output=t.decode(changed,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        return output,{'kind':'substitution','reference_tokenizer':'roberta-base BPE',
            'original_tokens':len(ids),'requested_ratio':.3,'changed_original_positions':required,
            'realized_position_ratio':required/len(ids) if ids else 0,'edits':audit,
            'retokenized_tokens':len(t.encode(output,add_special_tokens=False)),
            'policy':'Top MLM nonidentity lexical token, same word-boundary type; each mask scored in clean context.'}


class Paraphrase:
    def __init__(self):
        self.tokenizer=T5Tokenizer.from_pretrained(resource_path('${MODEL_ROOT}/t5-v1_1-xxl'),local_files_only=True)
        self.model=T5ForConditionalGeneration.from_pretrained(resource_path('${MODEL_ROOT}/dipper-paraphraser-xxl'),
                    local_files_only=True,torch_dtype=torch.float16,low_cpu_mem_usage=True).cuda().eval()

    def edit(self,text):
        # Full document, without silently truncating to the first 512 tokens.
        sentences=re.split(r'(?<=[.!?])\s+', ' '.join(text.split()))
        chunks=[];current=[]
        for sentence in sentences:
            # Split exceptionally long sentences into <=120-word windows.
            words=sentence.split()
            for i in range(0,len(words),120):
                part=' '.join(words[i:i+120])
                if current and len(' '.join(current).split())+len(part.split())>120:
                    chunks.append(' '.join(current));current=[]
                current.append(part)
        if current:chunks.append(' '.join(current))
        prefix='';outputs=[];details=[];torch.manual_seed(seed_for(text,'paraphrase'))
        for chunk in chunks:
            prefix_ids=self.tokenizer.encode(prefix,add_special_tokens=False)[-128:]
            context=self.tokenizer.decode(prefix_ids,skip_special_tokens=True)
            prompt=f'lexical = 40, order = 100 {context} <sent> {chunk} </sent>'
            inputs=self.tokenizer(prompt,return_tensors='pt').to('cuda')
            if inputs.input_ids.shape[1]>512:raise ValueError('Paraphrase window too long; no silent truncation')
            with torch.inference_mode():
                ids=self.model.generate(**inputs,do_sample=True,top_p=.75,top_k=0,temperature=1.,max_new_tokens=256)
            out=self.tokenizer.decode(ids[0],skip_special_tokens=True).strip()
            if not out:raise ValueError('Empty paraphrase')
            outputs.append(out);prefix+=' '+out
            details.append({'source':chunk,'paraphrase':out,'tokens':len(ids[0]),'hit_length_cap':len(ids[0])>=257})
        result=' '.join(outputs)
        return result,{'kind':'paraphrase','model':'local dipper-paraphraser-xxl',
                 'tokenizer':'local google/t5-v1_1-xxl','lexical_diversity':60,'order_diversity':0,
                 'top_p':.75,'max_new_tokens_per_window':256,'windows':details,
                 'whole_text_rewritten':True,'word_length_ratio':len(result.split())/max(len(text.split()),1)}


def pilot_samples():
    raw=load_jsonl(resource_path('${DATA_ROOT}/POGER/data/multiclass/test.jsonl'))
    starts=[]
    for domain in [{'Quora-SAID','ELI5'},{'IELTS','BBC-News'}]:
        starts.append(next(i for i in range(0,len(raw),8) if raw[i]['source'] in domain))
    rows=[]
    for start in starts:
        for i in range(start,start+8):
            r=raw[i];rows.append({'id':f'raw:test:{i:05d}','sample_id':f'test:{i:05d}',
                'text':r['text'],'label':r['label'],'source':r['source'],'corpus':'original_unwatermarked'})
    groups={f'test:{i//8:04d}' for i in starts}
    parent=ROOT/'colorfp_experiments/runs/poger_prefix50_seed2026/generations'
    for setting in ['3','5']:
        for model in sorted((parent/setting).iterdir()):
            for path in sorted((model/'test').glob('batch_*.jsonl')):
                for r in load_jsonl(path):
                    if r['group_id'] in groups:
                        rows.append({'id':f'color{setting}:{model.name}:{r["group_id"]}',
                            'text':r['text'],'label':model.name,'source':r['source'],
                            'corpus':f'colorfp_watermarked_{setting}class','setting':setting,'group_id':r['group_id']})
    return rows


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',default=str(HERE/'runs/attack_pilot'))
    p.add_argument('--kind',choices=['substitution','paraphrase'],required=True);args=p.parse_args()
    root=Path(args.out);rows=pilot_samples();atomic_jsonl(root/'samples.jsonl',rows)
    torch.set_num_threads(6);attacker=None
    for number,row in enumerate(rows):
        path=root/args.kind/(fingerprint(row['id'])+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if old['source_text_sha256']!=hashlib.sha256(row['text'].encode()).hexdigest():raise ValueError('Changed attack input')
            continue
        if attacker is None:attacker=Substitution() if args.kind=='substitution' else Paraphrase()
        started=time.monotonic();output,audit=attacker.edit(row['text'])
        atomic_json(path,{**row,'text':output,'original_text':row['text'],
           'source_text_sha256':hashlib.sha256(row['text'].encode()).hexdigest(),
           'attacked_text_sha256':hashlib.sha256(output.encode()).hexdigest(),'attack':audit,
           'seconds':time.monotonic()-started,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        print(args.kind,number+1,'/',len(rows),row['id'],flush=True)
    atomic_json(root/(args.kind+'_STATUS.json'),{'phase':'complete','samples':len(rows),
        'pilot_only':True,'seed':2026,'source_groups':'First QA and first Writing test groups, before inspecting detector outcomes.'})

if __name__=='__main__':main()
