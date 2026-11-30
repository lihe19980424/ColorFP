"""Authentic questions, student essay prompts, and explicit news-writing inputs."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata

from colorfp_ablation.codebooks import codebooks,quality
from .common import HERE,protocol,atomic_json,atomic_jsonl,fingerprint,sha

DOMAIN={'ELI5':'QA','Quora':'QA','IELTS':'Writing','XSum':'Writing'}
VISUAL=re.compile(r'\b(graph|chart|diagram|map|table|picture|image|shown below)\b',re.I)


def normalize(text):
    text=unicodedata.normalize('NFKC',text).strip()
    return ' '.join(text.split())


def canonical_question(text):
    text=re.sub(r'^\s*ELI5\s*[:\-]?\s*','',text,flags=re.I)
    text=re.split(r'Give reasons for your answer|Write at least \d+ words',text,flags=re.I)[0]
    return ' '.join(re.findall(r'\w+',normalize(text).lower()))


def valid_answer(text,minimum=80,maximum=400):
    return isinstance(text,str) and minimum<=len(text.split())<=maximum


def candidate(source,uid,question,answer,native_split=None):
    if not isinstance(question,str) or len(question.split())<5:
        return None
    question=question.strip();answer=answer.strip()
    key=canonical_question(question) if source!='XSum' else normalize(question).lower()
    if source in ['ELI5','Quora']:
        prompt='Answer the following question.\n\n'+question
    elif source=='IELTS':
        prompt='Write an essay responding to the following IELTS writing question.\n\n'+question
    else:
        prompt='Write a news brief summarizing the following complete news article.\n\n'+question
    return {'source':source,'domain':DOMAIN[source],'source_id':str(uid),'native_split':native_split,
            'prompt':prompt,'original_input':question,'human_reference':answer,
            'human_reference_words':len(answer.split()),'group_key':fingerprint(key),
            'prompt_sha256':fingerprint(prompt),'human_text_sha256':fingerprint(answer)}


def candidates(cfg):
    pools=defaultdict(list);counts=Counter();identities={}
    for source in ['ELI5','Quora']:
        path=Path(cfg['sources'][source]['path']);identities[source]={'path':str(path),'sha256':sha(path),**cfg['sources'][source]}
        for index,line in enumerate(path.open()):
            row=json.loads(line);counts[source+':raw']+=1
            answers=row['human_answers'] if source=='ELI5' else [row['answer']]
            choices=[answer for answer in answers if valid_answer(answer)]
            if not choices:continue
            answer=max(choices,key=lambda value:(len(value.split()),value))
            record=candidate(source,row.get('index',index),row['question'],answer)
            if record:pools[source].append(record)
    source='IELTS';path=Path(cfg['sources'][source]['path']);identities[source]={'sha256':sha(path),**cfg['sources'][source]}
    for index,row in enumerate(csv.DictReader(path.open())):
        counts[source+':raw']+=1
        if not valid_answer(row['essay']) or VISUAL.search(row['prompt']):
            continue
        record=candidate(source,index,row['prompt'],row['essay'])
        if record:pools[source].append(record)
    import pyarrow.parquet as pq
    source='XSum';directory=Path(cfg['sources'][source]['path']);identities[source]={**cfg['sources'][source],'files':{}}
    # Read all native split IDs, keeping a bounded deterministic candidate sample.
    for split,native in [('train','train'),('val','validation'),('test','test')]:
        paths=sorted(directory.glob(native+'-*.parquet'))
        if not paths:raise ValueError('Missing native XSum split')
        for path in paths:
            identities[source]['files'][path.name]=sha(path)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=['document','summary','id']):
                for row in batch.to_pylist():
                    counts[source+':raw:'+split]+=1
                    # Complete articles only: no hidden per-model input truncation.
                    if not 150<=len(row['document'].split())<=650 or not valid_answer(row['summary'],10,120):
                        continue
                    score=int(fingerprint([cfg['codebook_seed'],row['id']])[:8],16)/2**32
                    if score>.12:continue
                    record=candidate(source,row['id'],row['document'],row['summary'],split)
                    if record:pools[source].append(record)
    return pools,counts,identities


def prepare():
    cfg=protocol();pools,counts,identities=candidates(cfg);seen=set();records={split:[] for split in ['train','val','test']}
    audit_duplicates=[];available={}
    for source in DOMAIN:
        unique={}
        for row in pools[source]:
            key=row['group_key']
            if key not in unique or (len(row['human_reference']),row['source_id'])>(len(unique[key]['human_reference']),unique[key]['source_id']):
                unique[key]=row
        available[source]=len(unique)
        ordered=sorted(unique.values(),key=lambda row:fingerprint([cfg['codebook_seed'],source,row['group_key']]))
        offset=0
        for split,needed in cfg['source_group_counts'].items():
            selected=[]
            eligible=[row for row in ordered if source!='XSum' or row['native_split']==split]
            if source!='XSum':eligible=eligible[offset:]
            for row in eligible:
                if row['group_key'] in seen:
                    audit_duplicates.append({'source':source,'source_id':row['source_id'],'reason':'normalized question/article already selected'})
                    continue
                seen.add(row['group_key']);selected.append(row)
                if len(selected)==needed:break
            if len(selected)!=needed:raise ValueError(f'Insufficient distinct {source} {split} pairs')
            if source!='XSum':offset+=eligible.index(selected[-1])+1
            for index,row in enumerate(selected):
                records[split].append({**row,'group_id':f'{source}:{split}:{index:04d}','split':split})
    books=codebooks(cfg['num_bits'],list(cfg['models']),cfg['codebook_seed']);ablation={}
    for split,count in [('val',cfg['ablation_val_groups_per_source']),('test',cfg['ablation_test_groups_per_source'])]:
        selected=[]
        for source in DOMAIN:
            rows=[row for row in records[split] if row['source']==source]
            rows.sort(key=lambda row:fingerprint([cfg['codebook_seed'],split,row['group_id']]))
            selected.extend(row['group_id'] for row in rows[:count])
        ablation[split]=selected
    all_rows=[row for rows in records.values() for row in rows]
    if len(all_rows)!=len({row['group_key'] for row in all_rows}):raise ValueError('Prompt leakage across splits')
    audit={'protocol':cfg['prompt_protocol'],'original_input':True,'human_prefix_used':False,
        'source_identities':identities,'raw_counts':dict(counts),'eligible_unique_candidates':available,
        'selection_seed':cfg['codebook_seed'],'duplicate_policy':'Canonical question/article groups are disjoint across every split and source.',
        'skipped_duplicate_candidates':audit_duplicates,
        'human_selection':'Longest source-labeled human answer within 80-400 words for QA/IELTS; source journalist summary for XSum. No ChatGPT answer or chosen/rejected feedback is used.',
        'input_policy':'Authentic question or full 150-650-word news article. Task instructions are explicitly constructed and preserved.',
        'source_limitations':['IELTS source provides essay/prompt columns and human-feedback metadata. Student authorship follows source labels, not a new independent authorship determination.',
                              'XSum summaries are shorter than many QA/IELTS references. Negative-control lengths and insufficient evidence are reported explicitly.',
                              'This is a newly constructed thesis benchmark, not the POGER published 1326-group sample.'],
        'retained':{split:{'groups':len(rows),'sources':dict(Counter(row['source'] for row in rows)),
                           'domains':dict(Counter(row['domain'] for row in rows)),
                           'human_reference_word_range':[min(row['human_reference_words'] for row in rows),max(row['human_reference_words'] for row in rows)]}
                    for split,rows in records.items()},
        'groups_sha256':{split:fingerprint(rows) for split,rows in records.items()},
        'codebooks':books,'codebook_quality':{h:list(quality(list(book.values()))) for h,book in books.items()},'ablation_groups':ablation}
    target=HERE/'data/manifest.json'
    if target.exists() and json.loads(target.read_text())!=audit:raise ValueError('Locked authentic-prompt dataset changed')
    for split,rows in records.items():atomic_jsonl(HERE/'data/groups'/(split+'.jsonl'),rows)
    atomic_json(target,audit);atomic_json(HERE/'results/DATASET_AUDIT.json',audit)
    lines=['# 真实问题与明确任务输入的新语料','','每个来源300组，共1200组，每组包含真实问题／完整原文与原数据源标注的人类参考文本。',
           'ELI5和Quora组成问答域；IELTS纯文字作文题和XSum新闻简报任务组成写作域。',
           '生成输入不含人类答案前缀。所有模型共享同一任务输入，仅其官方聊天封装不同。','',
           '| split | 每来源组数 | 总组数 | 五分类文本/条件/种子 | 三分类文本/条件/种子 |',
           '|---|---:|---:|---:|---:|']
    for split,rows in records.items():lines.append(f'| {split} | {cfg["source_group_counts"][split]} | {len(rows)} | {len(rows)*5} | {len(rows)*3} |')
    lines+=['','XSum保留原生train/validation/test边界。其余来源以规范化问题分组，按预定哈希排序划分。',
            'IELTS chosen/rejected是反馈字段，不作为人类文本；HC3的chatgpt_answers完全不用。',
            'XSum人类摘要较短，拒识统计同时报告长度与证据不足数量。',
            '这是一套新的毕业论文基准，使用新的模型输出，全部来源、版本、过滤与分组规则均保存。','']
    (HERE/'results/DATASET_PROTOCOL.md').write_text('\n'.join(lines))
    print(json.dumps(audit['retained'],ensure_ascii=False,indent=2))


if __name__=='__main__':prepare()
