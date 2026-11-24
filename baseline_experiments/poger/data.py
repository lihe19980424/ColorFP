from provenance.paths import resolve_config
"""Validate feature/text identities and preserve official grouped OOD splits."""
import math
from pathlib import Path
from colorfp_experiments.data import load_jsonl, fingerprint, LABELS


def validate_feature(feature, raw, cfg):
    if feature['text']!=raw['text'] or feature['label']!=raw['label']:
        raise ValueError('Feature/text mismatch')
    if feature['label_int']!=cfg['labels'].index(raw['label']):
        raise ValueError('Feature label id mismatch')
    indices=feature['target_roberta_idx']
    values=feature['est_prob_list']
    if not 0<len(indices)<=cfg['k'] or len(values)!=cfg['nfeat']:
        raise ValueError('Invalid feature dimensions')
    if any(len(channel)!=len(indices) or any(not math.isfinite(v) for v in channel) for channel in values):
        raise ValueError('Invalid probability feature')
    if any(not isinstance(i,int) or i<0 or i>=cfg['max_length'] for i in indices):
        raise ValueError('Representative position outside token budget')


def check_groups(rows):
    if len(rows)%8: raise ValueError('Partial group')
    for i in range(0,len(rows),8):
        block=rows[i:i+8]
        if [x['label'] for x in block]!=LABELS or len({x['source'] for x in block})!=1:
            raise ValueError('Invalid contiguous POGER group')


def load_data(cfg):
    cfg = resolve_config(cfg)
    records=[];splits={};group_ids={}
    for split in ['train','test']:
        raw=load_jsonl(Path(cfg['dataset_dir'])/(split+'.jsonl'));check_groups(raw)
        features=load_jsonl(Path(cfg['feature_dir'])/(split+'_poger_feature.jsonl'))
        if len(raw)!=len(features): raise ValueError('Row count mismatch')
        splits[split]=[];lookup={}
        for start in range(0,len(raw),8):
            key=fingerprint(raw[start:start+8])
            if key in lookup: raise ValueError('Duplicate complete group')
            lookup[key]=list(range(len(records),len(records)+8))
            for j in range(8):
                a,b=raw[start+j],features[start+j];validate_feature(b,a,cfg)
                index=len(records)
                records.append({**b,'source':a['source'],'sample_id':f'{split}:{start//8:04d}:{j}',
                                'group_id':f'{split}:{start//8:04d}','split':split})
                splits[split].append(index)
        group_ids[split]=lookup
    scenarios={'in_distribution':splits}
    for name in cfg['scenarios']:
        if name=='in_distribution':continue
        scenarios[name]={}
        for split in ['train','test']:
            rows=load_jsonl(Path(cfg['ood_dir'])/name/(split+'.jsonl'));check_groups(rows)
            selected=[]
            for start in range(0,len(rows),8):
                key=fingerprint(rows[start:start+8])
                if key not in group_ids[split]: raise ValueError('OOD group missing from corresponding original split')
                selected.extend(group_ids[split][key])
            if len(set(selected))!=len(selected):raise ValueError('Repeated OOD groups')
            scenarios[name][split]=selected
    return records,scenarios
