"""Predeclared, fingerprint-blind word insertion, deletion and MLM substitution."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import time

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from provenance.paths import resource_root
from .common import HERE,RUN,protocol,atomic_json,load_jsonl,fingerprint,status
from .scoring import generation_rows


def words(text):
    return list(re.finditer(r'\S+',text))


def edit_seed(text,kind):
    return int(fingerprint([protocol()['attack_seed'],kind,text])[:12],16)


def delete(text,ratio):
    spans=words(text);required=int(ratio*len(spans));rng=random.Random(edit_seed(text,'deletion'))
    selected=set(rng.sample(range(len(spans)),required))
    pieces=[];position=0
    for i,span in enumerate(spans):
        pieces.append(text[position:span.start()])
        if i not in selected:pieces.append(span.group())
        position=span.end()
    pieces.append(text[position:])
    return ''.join(pieces),{'kind':'deletion','ratio':ratio,'original_words':len(spans),
        'edited_words':required,'positions':sorted(selected),'budget_unit':'original whitespace-separated words'}


def insert(text,ratio,donors,domain):
    spans=words(text);required=int(ratio*len(spans));rng=random.Random(edit_seed(text,'insertion'))
    eligible=[row for row in donors if row['domain']==domain and len(words(row['human_reference']))>=required]
    if not eligible:raise ValueError('No independent training donor is long enough')
    donor=rng.choice(eligible);donor_words=words(donor['human_reference'])
    begin=rng.randrange(len(donor_words)-required+1) if required else 0
    snippet=donor['human_reference'][donor_words[begin].start():donor_words[begin+required-1].end()] if required else ''
    boundaries=[0]+[span.end() for span in spans if span.group().endswith(('.','!','?'))]
    position=rng.choice(boundaries)
    output=text[:position]+' '+snippet+' '+text[position:]
    return output,{'kind':'insertion','ratio':ratio,'original_words':len(spans),'edited_words':required,
        'donor_group_id':donor['group_id'],'donor_text_sha256':fingerprint(donor['human_reference']),
        'insert_character_position':position,'budget_unit':'inserted words / original words',
        'source':'same-domain training human continuation; donor contains no watermark'}


class Substitution:
    def __init__(self):
        path=resource_root('models')/'roberta-base'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        self.model=AutoModelForMaskedLM.from_pretrained(path,local_files_only=True).to('cuda').eval()

    @torch.inference_mode()
    def edit(self,text,ratio):
        spans=words(text);required=int(ratio*len(spans))
        pattern=re.compile(r"([^A-Za-z]*)([A-Za-z]+(?:['’][A-Za-z]+)?)([^A-Za-z]*)")
        eligible=[i for i,span in enumerate(spans) if pattern.fullmatch(span.group())]
        if len(eligible)<required:raise ValueError('Not enough lexical words for the requested ratio')
        rng=random.Random(edit_seed(text,'substitution'));positions=rng.sample(eligible,required)
        requests=[]
        for position in positions:
            span=spans[position];parts=pattern.fullmatch(span.group())
            masked=text[:span.start()]+parts[1]+self.tokenizer.mask_token+parts[3]+text[span.end():]
            encoded=self.tokenizer(masked,add_special_tokens=True)['input_ids'];mask=encoded.index(self.tokenizer.mask_token_id)
            # Keep the selected mask inside a centered context window.
            begin=max(0,min(mask-255,len(encoded)-512));window=encoded[begin:begin+512]
            requests.append((position,parts,window,mask-begin))
        edits=[]
        for start in range(0,len(requests),16):
            batch=requests[start:start+16]
            encoded=self.tokenizer.pad([{'input_ids':item[2]} for item in batch],padding=True,return_tensors='pt').to('cuda')
            logits=self.model(**encoded).logits
            for i,(position,parts,_,mask) in enumerate(batch):
                replacement=None
                for token in logits[i,mask].topk(100).indices.tolist():
                    candidate=self.tokenizer.decode([token]).strip()
                    if re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?",candidate) and candidate.lower()!=parts[2].lower():
                        replacement=candidate;break
                if replacement is None:raise ValueError('MLM has no nonidentity lexical replacement')
                if parts[2].isupper():replacement=replacement.upper()
                elif parts[2][0].isupper():replacement=replacement[0].upper()+replacement[1:]
                edits.append({'position':position,'before':spans[position].group(),'after':parts[1]+replacement+parts[3]})
        output=text
        for edit in sorted(edits,key=lambda item:item['position'],reverse=True):
            span=spans[edit['position']];output=output[:span.start()]+edit['after']+output[span.end():]
        if len(edits)!=required:raise ValueError('Attack did not reach its predeclared edit budget')
        return output,{'kind':'substitution','ratio':ratio,'original_words':len(spans),'edited_words':len(edits),
            'edits':edits,'budget_unit':'original whitespace-separated words',
            'semantic_claim':'Contextual MLM lexical substitution; synonym preservation is not guaranteed.'}


def run(root=RUN):
    cfg=protocol();donors=load_jsonl(HERE/'data/groups/train.jsonl');attacker=None
    for variant in ['fixed','prefix']:
        for seed in cfg['generation_seeds'][:1]:
            rows=generation_rows(root,variant,cfg['active_bits'],seed,'test')
            for kind in ['insertion','deletion','substitution']:
                for ratio in cfg['attack_ratios']:
                    for index,row in enumerate(rows):
                        path=Path(root)/'attacks'/variant/str(seed)/kind/str(ratio)/(fingerprint(row['sample_id'])+'.json')
                        if path.exists():
                            old=json.loads(path.read_text())
                            if old['source_text_sha256']!=row['text_sha256']:raise ValueError('Attack source text changed')
                            continue
                        started=time.monotonic();error=None
                        try:
                            if kind=='deletion':output,audit=delete(row['text'],ratio)
                            elif kind=='insertion':output,audit=insert(row['text'],ratio,donors,row['domain'])
                            else:
                                if attacker is None:attacker=Substitution()
                                output,audit=attacker.edit(row['text'],ratio)
                            attack_status='complete'
                        except ValueError as failure:
                            output='';audit={};error=str(failure);attack_status='failed'
                        atomic_json(path,{**{k:row[k] for k in ['sample_id','group_id','source','domain','model_id','generation_seed']},
                            'source_text_sha256':row['text_sha256'],'text':output,'text_sha256':fingerprint(output),
                            'kind':kind,'ratio':ratio,'attack_status':attack_status,'error':error,'audit':audit,
                            'seconds':time.monotonic()-started})
                        if index%50==0:status('attacks','editing',variant=variant,seed=seed,kind=kind,ratio=ratio,completed=index+1,total=len(rows))
    status('attacks','edits_complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run-dir',default=str(RUN));args=parser.parse_args()
    run(args.run_dir)
