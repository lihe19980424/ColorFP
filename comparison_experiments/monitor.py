"""Refresh TeX outputs, then evaluate newly completed subset checkpoints."""
from pathlib import Path
import json,subprocess,sys,time
from datetime import datetime,timezone
from colorfp_experiments.data import atomic_json
from .report import main as export

HERE=Path(__file__).resolve().parent

def main():
    deadline=time.monotonic()+12*3600
    while time.monotonic()<deadline:
        export();states={}
        for name in ['fast','train','attack']:
            p=HERE/f'{name}_STATUS.json';states[name]=json.loads(p.read_text()) if p.exists() else {'phase':'pending'}
        if any(s['phase']=='failed' for s in states.values()):
            atomic_json(HERE/'STATUS.json',{'phase':'worker_failed','workers':states});return
        atomic_json(HERE/'STATUS.json',{'phase':'running','workers':states,'updated_utc':datetime.now(timezone.utc).isoformat()})
        if all(s['phase']=='complete' for s in states.values()):break
        time.sleep(30)
    else:raise TimeoutError('Comparison monitor timed out; preserved all completed results')
    # At this point all classifiers and attacks are frozen; cached DNA generations
    # are reused and only newly available checkpoints need additional inference.
    with (HERE/'logs/final_attack_evaluation.log').open('a') as log:
        result=subprocess.run([sys.executable,'-u','-m','comparison_experiments.evaluate_attacks'],cwd=HERE.parent,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Final attack evaluation failed')
    export()
    atomic_json(HERE/'STATUS.json',{'phase':'complete_supported_scope','updated_utc':datetime.now(timezone.utc).isoformat(),
        'unavailable_original_tasks':['DNA-GPT original eight classes with human and inaccessible closed models',
            'ColorFP watermark embedding in original GPT-3.5/GPT-4 responses','POGER attacked-text seven-channel resampling without source API access'],
        'note':'These unavailable cells are explicit; no substitute or stale-feature scores are fabricated.'})

if __name__=='__main__':main()
