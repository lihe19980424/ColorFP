"""Full-cohort attacks for fixed, paper prefix, and matched-weight prefix.

No attack receives a detector output or fingerprint. Failed text edits remain
in the denominator and are explicitly reported, never replaced with clean text.
"""
from provenance.archive import validate_code_identity, ensure_writable_run
from provenance.paths import resolve_config, resource_path
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import T5Tokenizer,T5ForConditionalGeneration
from colorfp_experiments.data import atomic_json,atomic_jsonl,fingerprint,load_jsonl
from colorfp_experiments import run as core
from comparison_experiments.attacks import Substitution
from . import adapter

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=HERE / 'runs' / f'paired_attacks_{adapter.RUN_TAG}'
PARAMS={'version':'full-paired-batched-dipper-v1','substitution_ratio':.3,'reference_tokenizer':'roberta-base BPE',
        'lexical_diversity':60,'order_diversity':0,'top_p':.75,'top_k':0,'temperature':1.,
        'max_new_tokens_per_window':256,'context_tokens':128,'window_words':120,
        'paraphrase_batch_size':4,'paraphrase_dtype':'bfloat16','seed':2026,
        'failure_policy':'Keep failed rows; force insufficient evidence, not clean-text substitution.'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def state(variant,**data):
    atomic_json(adapter.STATUS/(variant+'_attacks.json'),{'updated_utc':datetime.now(timezone.utc).isoformat(),**data})


def source_root(variant):return adapter.FIXED if variant=='fixed' else adapter.variant_root(variant)


def source_rows(variant):
    root=source_root(variant);m=json.loads((root/'manifest.json').read_text());cfg=resolve_config(m['config'])
    expected=adapter.BASE_HASHES() if variant=='fixed' else adapter.hashes()
    validate_code_identity(m['code_sha256'], expected, root/'manifest.json')
    rows=[];audits={}
    for setting in ['3','5']:
        accepted,audit=core.collect_records(root,cfg,setting,'test');audits[setting]=audit
        for r in accepted:
            rows.append({'id':fingerprint([setting,r['group_id'],r['model_id']]),'variant':variant,
              'setting':setting,'group_id':r['group_id'],'source':r['source'],'model_id':r['model_id'],
              'text':r['text'],'text_sha256':hashlib.sha256(r['text'].encode()).hexdigest(),
              'prompt_sha256':r['prompt_sha256']})
    return rows,audits,m


def wait_generation(variant):
    if variant=='fixed':return
    path=adapter.STATUS/(variant+'_generation.json');deadline=time.monotonic()+24*3600
    while time.monotonic()<deadline:
        if path.exists() and json.loads(path.read_text())['phase']=='complete':return
        failures=list((adapter.STATUS).glob('*failed.json'))
        if failures:raise RuntimeError('Generation worker failed; inspect status')
        state(variant,phase='waiting_for_generation');time.sleep(30)
    raise TimeoutError('Prefix generation timeout')


def model_identity():
    BASE.mkdir(parents=True,exist_ok=True);path=BASE/'attack_model_identities.json'
    with (BASE/'identity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():return json.loads(path.read_text())
        roots={'roberta-base':Path(resource_path('${MODEL_ROOT}/roberta-base')),
               'dipper-paraphraser-xxl':Path(resource_path('${MODEL_ROOT}/dipper-paraphraser-xxl')),
               't5-tokenizer':Path(resource_path('${MODEL_ROOT}/t5-v1_1-xxl'))}
        data={}
        for name,root in roots.items():
            files=[p for p in root.iterdir() if p.suffix in ['.json','.model','.txt']]
            if name!='t5-tokenizer':files+=list(root.glob('*.safetensors'))
            data[name]={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(set(files))}
        atomic_json(path,data);return data


class BatchedParaphrase:
    def __init__(self):
        self.tokenizer=T5Tokenizer.from_pretrained(resource_path('${MODEL_ROOT}/t5-v1_1-xxl'),local_files_only=True)
        self.model=T5ForConditionalGeneration.from_pretrained(resource_path('${MODEL_ROOT}/dipper-paraphraser-xxl'),
             local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True).cuda().eval()

    @staticmethod
    def chunks(text):
        # Same <=120-word windows as the pilot; every original word is covered.
        import re
        chunks=[];current=[]
        for sentence in re.split(r'(?<=[.!?])\s+',' '.join(text.split())):
            words=sentence.split()
            for i in range(0,len(words),120):
                part=' '.join(words[i:i+120])
                if current and len(' '.join(current).split())+len(part.split())>120:
                    chunks.append(' '.join(current));current=[]
                current.append(part)
        if current:chunks.append(' '.join(current))
        assert ' '.join(chunks)==' '.join(text.split())
        return chunks

    def edit_batch(self,texts,batch_key):
        chunks=[self.chunks(t) for t in texts];prefix=['']*len(texts);outputs=[[] for _ in texts]
        details=[[] for _ in texts];errors=[None]*len(texts);seeds=[]
        for step in range(max(map(len,chunks),default=0)):
            active=[i for i,c in enumerate(chunks) if step<len(c) and errors[i] is None]
            prompts=[];valid=[]
            for i in active:
                previous=self.tokenizer.encode(prefix[i],add_special_tokens=False)[-128:]
                context=self.tokenizer.decode(previous,skip_special_tokens=True)
                prompt=f'lexical = 40, order = 100 {context} <sent> {chunks[i][step]} </sent>'
                if len(self.tokenizer.encode(prompt))>512:errors[i]='Paraphrase window exceeds 512 tokens; no silent truncation';continue
                prompts.append(prompt);valid.append(i)
            if not valid:continue
            seed=int(fingerprint([PARAMS['seed'],batch_key,step])[:8],16);seeds.append(seed)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            inputs=self.tokenizer(prompts,padding=True,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                ids=self.model.generate(**inputs,do_sample=True,top_p=.75,top_k=0,temperature=1.,max_new_tokens=256)
            for j,i in enumerate(valid):
                token_ids=ids[j].tolist()
                eos=self.model.config.eos_token_id
                if eos in token_ids[1:]:token_ids=token_ids[:token_ids.index(eos,1)+1]
                out=self.tokenizer.decode(token_ids,skip_special_tokens=True).strip()
                if not out:errors[i]='Empty paraphrase';continue
                outputs[i].append(out);prefix[i]+=' '+out
                details[i].append({'source':chunks[i][step],'paraphrase':out,'generated_tokens':len(token_ids)-1,
                                   'hit_length_cap':len(token_ids)-1>=256,'seed':seed})
        results=[]
        for i,text in enumerate(texts):
            result=' '.join(outputs[i]) if errors[i] is None else ''
            audit={'kind':'paraphrase','parameters':PARAMS,'windows':details[i],'batch_seeds':seeds,
                   'whole_source_windows_covered':errors[i] is None and len(details[i])==len(chunks[i]),
                   'word_length_ratio':len(result.split())/max(len(text.split()),1)}
            results.append((result,audit,errors[i]))
        return results


def write_edit(path,row,output,audit,error,seconds,run_id):
    atomic_json(path,{'run_id':run_id,'id':row['id'],'variant':row['variant'],'setting':row['setting'],
       'model_id':row['model_id'],'group_id':row['group_id'],'source':row['source'],
       'source_text_sha256':row['text_sha256'],'text':output,
       'attacked_text_sha256':hashlib.sha256(output.encode()).hexdigest(),
       'attack_status':'failed' if error else 'complete','attack_error':error,'attack':audit,'seconds':seconds})


def run(variant):
    ensure_writable_run(BASE / variant)
    wait_generation(variant);torch.set_num_threads(6)
    if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select A800')
    # GPU0 is shared with an existing job: enforce <=32 GiB for this process.
    free,total=torch.cuda.mem_get_info();budget=min(32*1024**3,int(total*.5))
    if free<budget+1024**3:raise RuntimeError('Need 33 GiB free before loading full attack models')
    torch.cuda.set_per_process_memory_fraction(budget/total,0)
    root=BASE/variant;root.mkdir(parents=True,exist_ok=True)
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,audits,parent=source_rows(variant)
        manifest={'variant':variant,'parameters':PARAMS,'source_run':str(source_root(variant)),
          'source_run_id':parent['run_id'],'source_samples_sha256':fingerprint(rows),'filter_audits':audits,
          'code_sha256':sha(__file__),'pilot_attack_code_sha256':sha(ROOT/'comparison_experiments/attacks.py'),
          'models':model_identity(),'torch':str(torch.__version__)}
        manifest['run_id']=fingerprint(manifest)
        if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text())!=manifest:raise ValueError('Changed attack protocol or inputs; use a new run')
        atomic_json(root/'manifest.json',manifest);atomic_jsonl(root/'samples.jsonl',rows)
        for kind in ['substitution','paraphrase']:
            pending=[]
            for row in rows:
                path=root/kind/(row['id']+'.json')
                if path.exists():
                    old=json.loads(path.read_text())
                    if old['run_id']!=manifest['run_id'] or old['source_text_sha256']!=row['text_sha256']:raise ValueError('Stale attack output')
                else:pending.append(row)
            if not pending:continue
            attacker=Substitution() if kind=='substitution' else BatchedParaphrase()
            batch_size=1 if kind=='substitution' else PARAMS['paraphrase_batch_size']
            for start in range(0,len(pending),batch_size):
                batch=pending[start:start+batch_size];started=time.monotonic()
                if kind=='substitution':
                    try:
                        output,audit=attacker.edit(batch[0]['text']);edits=[(output,audit,None)]
                    except ValueError as exc:edits=[('',{'kind':kind,'requested_ratio':.3},str(exc))]
                else:edits=attacker.edit_batch([r['text'] for r in batch],[r['id'] for r in batch])
                for row,(output,audit,error) in zip(batch,edits):
                    write_edit(root/kind/(row['id']+'.json'),row,output,audit,error,(time.monotonic()-started)/len(batch),manifest['run_id'])
                state(variant,phase='attacking',kind=kind,completed_new=start+len(batch),pending_at_start=len(pending),total_samples=len(rows))
                print(variant,kind,start+len(batch),'/',len(pending),flush=True)
            del attacker;torch.cuda.empty_cache()
        state(variant,phase='complete',samples=len(rows),run_id=manifest['run_id'])


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--variant',choices=['fixed','prefix_onebit','prefix_half'],required=True)
    a=p.parse_args()
    try:run(a.variant)
    except Exception as exc:
        atomic_json(adapter.STATUS/(a.variant+'_attacks_failed.json'),{'phase':'failed','error':str(exc)});raise
