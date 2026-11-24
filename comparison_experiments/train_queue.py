"""Sequential resumable subset jobs on one specified GPU, preserving old runs."""
import argparse,subprocess,sys
from pathlib import Path
from colorfp_experiments.data import atomic_json
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--lane',choices=['fast','train'],required=True);a=p.parse_args()
    methods=['dna_gpt','poger','sniffer'] if a.lane=='fast' else ['t5_sentinel','seqxgpt']
    for method in methods:
        for k in [3,5]:
            atomic_json(HERE/f'{a.lane}_STATUS.json',{'phase':'running','method':method,'classes':k,'updated_utc':datetime.now(timezone.utc).isoformat()})
            print('START',method,k,flush=True)
            with (HERE/f'logs/{method}_{k}class.log').open('a') as log:
                result=subprocess.run([sys.executable,'-u','-m','comparison_experiments.subsets','--method',method,'--classes',str(k)],cwd=HERE.parent,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                atomic_json(HERE/f'{a.lane}_STATUS.json',{'phase':'failed','method':method,'classes':k,'returncode':result.returncode});raise RuntimeError(f'{method} {k} failed')
            print('DONE',method,k,flush=True)
    atomic_json(HERE/f'{a.lane}_STATUS.json',{'phase':'complete','updated_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':main()
