"""Resumable full generation, independent calibration, and paired attacks."""
from provenance.paths import resolve_config
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from colorfp_experiments.data import atomic_json
from . import adapter

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
VARIANTS=['prefix_onebit','prefix_half']


def state(name,**data):atomic_json(adapter.STATUS/(name+'.json'),{'updated_utc':datetime.now(timezone.utc).isoformat(),**data})


def call(module,args,log):
    Path(log).parent.mkdir(parents=True,exist_ok=True)
    with Path(log).open('a') as f:
        subprocess.run([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


def clean(variant):
    root=adapter.variant_root(variant)
    state(variant+'_clean',phase='scoring')
    call('colorfp_prefix_experiments.adapter',['score','--run-dir',str(root)],adapter.LOGS/f'{variant}_score.log')
    call('colorfp_prefix_experiments.adapter',['evaluate','--run-dir',str(root)],adapter.LOGS/f'{variant}_score.log')
    state(variant+'_clean',phase='complete',run=str(root))


def generate():
    processes=[]
    for variant in VARIANTS:
        root=adapter.variant_root(variant);cfg=resolve_config(json.loads((root/'manifest.json').read_text())['config'])
        for model in cfg['models']:
            state('generation',phase='generating',variant=variant,model=model)
            call('colorfp_prefix_experiments.adapter',['generate','--run-dir',str(root),'--model',model],adapter.LOGS/f'{variant}_generate.log')
        state(variant+'_generation',phase='complete')
        adapter.LOGS.mkdir(parents=True,exist_ok=True)
        with (adapter.LOGS/f'{variant}_clean_worker.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-u','-m','colorfp_prefix_experiments.orchestrate','clean','--variant',variant],
                 cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(p.pid)
    state('generation',phase='complete',clean_worker_pids=processes)
    # Uses the now-free GPU1. GPU0 handles fixed and the paper one-bit variant.
    call('colorfp_prefix_experiments.attacks',['--variant','prefix_half'],adapter.LOGS/'prefix_half_attacks.log')


def attack0():
    for variant in ['fixed','prefix_onebit']:
        call('colorfp_prefix_experiments.attacks',['--variant',variant],adapter.LOGS/f'{variant}_attacks.log')


def finalize():
    from .report import main as report
    required=['prefix_onebit_clean','prefix_half_clean','fixed_attacks','prefix_onebit_attacks','prefix_half_attacks']
    deadline=time.monotonic()+48*3600
    while time.monotonic()<deadline:
        report()
        states={n:json.loads((adapter.STATUS/(n+'.json')).read_text()) if (adapter.STATUS/(n+'.json')).exists() else {'phase':'pending'} for n in required}
        failures=list((adapter.STATUS).glob('*failed.json'))
        if failures:raise RuntimeError(f'Worker failure: {failures}')
        if all(s['phase']=='complete' for s in states.values()):break
        state('overall',phase='running',workers=states)
        time.sleep(30)
    else:raise TimeoutError('Full prefix experiment timeout; partial files preserved')
    call('colorfp_prefix_experiments.evaluate_attacks',[],adapter.LOGS/'paired_evaluation.log')
    report();state('overall',phase='complete',tables_updated=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('job',choices=['generate','clean','attack0','finalize']);p.add_argument('--variant',choices=VARIANTS)
    a=p.parse_args()
    try:
        if a.job=='generate':generate()
        elif a.job=='clean':clean(a.variant)
        elif a.job=='attack0':attack0()
        else:finalize()
    except Exception as exc:
        state(a.job+('_'+a.variant if a.variant else '')+'_failed',phase='failed',error=str(exc));raise

if __name__=='__main__':main()
