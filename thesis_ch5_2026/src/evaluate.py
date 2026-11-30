"""Validation-only thresholds, target-matched OOD, rejection and seed uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from colorfp_experiments.metrics import predict, calibrate, classification_metrics
from .common import HERE,RUN,protocol,atomic_json,atomic_jsonl,load_jsonl
from .scoring import merged_scores


def metrics(rows,book,threshold):
    selected = [row for row in rows if row['model_id'] in book]
    predictions = [predict(row['scores'],book,threshold) for row in selected]
    result = classification_metrics([row['model_id'] for row in selected],predictions,list(book))
    records = [{**{k:row[k] for k in ['sample_id','group_id','model_id','source','domain']},
                'prediction':prediction,'threshold':threshold} for row,prediction in zip(selected,predictions)]
    return result,records


def bootstrap(records,labels,repeats=1000):
    groups = sorted({row['group_id'] for rows in records for row in rows})
    columns = labels+['__unattributed__','__ambiguous__','__insufficient_evidence__']
    counts = np.zeros((len(groups),len(records),len(labels),len(columns)),dtype=np.int64)
    group_index = {group:i for i,group in enumerate(groups)}
    for seed,rows in enumerate(records):
        for row in rows:
            counts[group_index[row['group_id']],seed,labels.index(row['model_id']),columns.index(row['prediction'])] += 1
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=repeats)
    confusion = np.einsum('bg,gscd->bscd',weights,counts)
    tp = np.diagonal(confusion[:,:,:,:len(labels)],axis1=2,axis2=3)
    denominator = confusion.sum(axis=3)+confusion.sum(axis=2)[:,:,:len(labels)]
    f1 = np.divide(2*tp,denominator,out=np.zeros_like(tp,dtype=float),where=denominator>0)
    values = f1.mean(axis=2).mean(axis=1)
    return {'macro_f1_mean_ci95':np.quantile(values,[.025,.975]).tolist(),
            'replicates':repeats,'unit':'common prompt group, shared resampling across generation seeds'}


def negative_rates(rows,book,threshold):
    predictions = [predict(row['scores'],book,threshold) for row in rows]
    counts = sum(p in book for p in predictions)
    n = len(rows);rate = counts/n;z = 1.96
    center = (rate+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
    lengths=[min(r['scores'][name]['num_tokens'] for name in book) for r in rows]
    return {'num_samples':len(rows),'false_attributions':counts,
            'false_attribution_rate_ci95':[float(max(0,center-radius)),float(min(1,center+radius))],
            'false_attribution_rate':sum(p in book for p in predictions)/len(rows),
            'ambiguous':predictions.count('__ambiguous__'),
            'insufficient_evidence':predictions.count('__insufficient_evidence__'),
            'min_candidate_token_count':{'min':min(lengths),'mean':float(np.mean(lengths)),'max':max(lengths)},
            'by_source':{source:{'n':sum(r['source']==source for r in rows),
                'false_attributions':sum(r['source']==source and p in book for r,p in zip(rows,predictions)),
                'insufficient_evidence':sum(r['source']==source and p=='__insufficient_evidence__' for r,p in zip(rows,predictions))}
                for source in sorted({r['source'] for r in rows})}}


def domain_transfer(validation,testing,book,grid):
    result={};predictions={}
    for source,target,direction in [('QA','Writing','QA2W'),('Writing','QA','W2QA')]:
        source_val=[row for row in validation if row['domain']==source]
        target_val=[row for row in validation if row['domain']==target]
        tau,curve=calibrate(source_val,book,grid)
        target_tau,target_curve=calibrate(target_val,book,grid)
        target_test=[row for row in testing if row['domain']==target]
        transferred,predictions[direction]=metrics(target_test,book,tau)
        reference,_=metrics(target_test,book,target_tau)
        relative=(transferred['macro_f1']/reference['macro_f1']-1)*100 if reference['macro_f1'] else None
        result[direction]={'threshold':tau,'source_validation_n':len(source_val),
            'calibration_curve':curve,'target_test':transferred,'target_matched_id':reference,
            'target_id_threshold':target_tau,'target_id_calibration_curve':target_curve,
            'target_validation_n':len(target_val),'relative_f1_change_percent':relative}
    return result,predictions


def evaluate(root=RUN,include_ablation=True):
    cfg = protocol()
    audit = json.loads((HERE/'data/manifest.json').read_text())
    results = {}
    prediction_sets = defaultdict(list)
    for variant in ['fixed','prefix']:
        weights = cfg['ablation_weights'] if include_ablation else [cfg['active_bits']]
        for h in weights:
            book_all = audit['codebooks'][str(h)]
            for seed in cfg['generation_seeds']:
                validation = merged_scores(root,variant,h,variant,seed,'val')
                testing = merged_scores(root,variant,h,variant,seed,'test')
                if h != cfg['active_bits']:
                    validation = [row for row in validation if row['group_id'] in audit['ablation_groups']['val']]
                    testing = [row for row in testing if row['group_id'] in audit['ablation_groups']['test']]
                for setting in (['3','5'] if h == cfg['active_bits'] else ['5']):
                    book = {name:book_all[name] for name in cfg['settings'][setting]}
                    val = [row for row in validation if row['model_id'] in book]
                    threshold,curve = calibrate(val,book,cfg['threshold_grid'])
                    result,predictions = metrics(testing,book,threshold)
                    key = f'{variant}_h{h}/{setting}/{seed}'
                    out = Path(root)/'results'/key
                    atomic_jsonl(out/'test_predictions.jsonl',predictions)
                    entry = {'variant':variant,'active_bits':h,'classes':int(setting),'seed':seed,
                             'threshold':threshold,'calibration_curve':curve,'test':result}
                    prediction_sets[f'{variant}_h{h}/{setting}'].append(predictions)
                    if h == cfg['active_bits']:
                        entry['ood'],ood_records=domain_transfer(val,testing,book,cfg['threshold_grid'])
                        for direction,ood_predictions in ood_records.items():
                            atomic_jsonl(out/(direction+'_predictions.jsonl'),ood_predictions)
                        negative_val = []
                        negative_test = []
                        first = cfg['generation_seeds'][0]
                        for corpus in ['plain','human']:
                            v = merged_scores(root,variant,h,corpus,seed if corpus=='plain' else first,'val')
                            t = merged_scores(root,variant,h,corpus,seed if corpus=='plain' else first,'test')
                            negative_val.extend(v);negative_test.extend(t)
                            entry.setdefault('closed_set_threshold_negative_controls',{})[corpus] = negative_rates(t,book,threshold)
                        candidates = []
                        for point in curve:
                            rate = negative_rates(negative_val,book,point['threshold'])
                            subsets = [[row for row in negative_val if row['model_id']=='human'],[row for row in negative_val if row['model_id']!='human']]
                            if all(negative_rates(subset,book,point['threshold'])['false_attribution_rate'] <= cfg['rejection_fpr_target'] for subset in subsets):
                                candidates.append(point)
                        if candidates:
                            selected = max(candidates,key=lambda p:(p['macro_f1'],p['coverage'],-abs(p['threshold']-4),-p['threshold']))
                            tau = selected['threshold']
                            constrained,_ = metrics(testing,book,tau)
                            entry['fpr_constrained'] = {'threshold':tau,'validation_fpr_target':cfg['rejection_fpr_target'],
                                'validation_negative':negative_rates(negative_val,book,tau),
                                'test_negative':negative_rates(negative_test,book,tau),'positive_test':constrained}
                        else:
                            entry['fpr_constrained'] = {'status':'no threshold on the predeclared grid meets validation FPR target'}
                    atomic_json(out/'metrics.json',entry)
                    results[key] = entry
                    print('EVALUATED',key,result['macro_f1'],flush=True)
    aggregate = {}
    for key,sets in prediction_sets.items():
        labels = list(cfg['settings'][key.split('/')[-1]])
        values = [classification_metrics([r['model_id'] for r in rows],[r['prediction'] for r in rows],labels) for rows in sets]
        aggregate[key] = {'macro_f1_mean':float(np.mean([m['macro_f1'] for m in values])),
            'macro_f1_std':float(np.std([m['macro_f1'] for m in values],ddof=1)),
            'accuracy_mean':float(np.mean([m['accuracy'] for m in values])),
            'coverage_mean':float(np.mean([m['coverage'] for m in values])),
            'seeds':cfg['generation_seeds'],**bootstrap(sets,labels,cfg['bootstrap_replicates'])}
    summary = {'protocol':'authentic questions and explicit tasks; new text only; disjoint prompt groups',
               'per_seed':results,'aggregate':aggregate,'complete_ablation':include_ablation}
    atomic_json(Path(root)/'results/summary.json',summary)
    atomic_json(HERE/'results/colorfp_summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir',default=str(RUN))
    parser.add_argument('--main-only',action='store_true')
    args=parser.parse_args()
    evaluate(args.run_dir,not args.main_only)


if __name__=='__main__':
    main()
