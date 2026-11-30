"""Summarize fresh supervised baselines, retaining matched OOD references."""
import argparse
import json
from pathlib import Path

from .common import HERE, RUN, atomic_json, protocol
from .report import write_table, mean_std


def run(root):
    cfg=protocol();summary={};main=[];ood=[]
    for method,label in [('sniffer','Sniffer'),('t5_sentinel','T5-Sentinel'),('seqxgpt','SeqXGPT'),('poger_local','POGER-local')]:
        for variant in ['plain','fixed']:
            for setting in cfg['settings']:
                for scenario in ['in_distribution','QA_ID','Writing_ID','QA2W','W2QA']:
                    runs=[json.loads((Path(root)/'baselines'/method/variant/setting/str(seed)/scenario/'metrics.json').read_text()) for seed in cfg['generation_seeds']]
                    summary['/'.join([method,variant,setting,scenario])]=runs
                key='/'.join([method,variant,setting])
                main.append([label,variant,setting,mean_std([r['test']['macro_f1'] for r in summary[key+'/in_distribution']],100)])
                for direction,target_id in [('QA2W','Writing_ID'),('W2QA','QA_ID')]:
                    transferred=summary[key+'/'+direction];reference=summary[key+'/'+target_id]
                    changes=[100*(a['test']['macro_f1']/b['test']['macro_f1']-1) if b['test']['macro_f1'] else None for a,b in zip(transferred,reference)]
                    ood.append([label,variant,setting,direction,
                        mean_std([r['test']['macro_f1'] for r in reference],100),
                        mean_std([r['test']['macro_f1'] for r in transferred],100),
                        mean_std(changes) if all(v is not None for v in changes) else '--'])
    atomic_json(HERE/'results/supervised_baselines.json',summary)
    write_table(HERE/'tables/main_baselines.tex','Supervised attribution baselines on the new corpus.',
                ['Method','Corpus','Classes','Macro-F1 (\\%)'],main,
                'Each classifier is trained afresh on disjoint training prompt groups. Plain and fixed corpora are reported separately. POGER-local is a declared white-box adaptation.')
    write_table(HERE/'tables/ood_baselines.tex','Supervised domain transfer on matched target-domain test texts.',
                ['Method','Corpus','Classes','Direction','Target ID','OOD','Relative change (\\%)'],ood,
                'Target ID trains and selects within the target domain. OOD trains and selects only in the source domain. Test texts are identical for each pair.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run-dir',default=str(RUN));args=parser.parse_args();run(args.run_dir)
