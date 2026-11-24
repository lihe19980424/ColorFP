"""GPU workers wait for previous comparison jobs, then finish and plot ablation."""
from provenance.paths import resolve_config
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from colorfp_experiments.data import atomic_json

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run-dir',required=True)
    p.add_argument('--models',nargs='+');p.add_argument('--wait-for');p.add_argument('--finalize',action='store_true')
    p.add_argument('--publish-paper-assets',action='store_true');a=p.parse_args();root=Path(a.run_dir).resolve()
    if a.finalize:
        cfg=resolve_config(json.loads((root/'manifest.json').read_text())['config'])
        deadline=time.monotonic()+48*3600
        while time.monotonic()<deadline:
            states={name:json.loads((root/'model_status'/(name+'.json')).read_text()) if (root/'model_status'/(name+'.json')).exists() else {'phase':'pending'} for name in cfg['models']}
            if all(s['phase']=='complete' for s in states.values()):break
            failures=list((root/'worker_status').glob('*failed*.json'))
            if failures:raise RuntimeError(f'Model workers failed: {failures}')
            atomic_json(root/'STATUS.json',{'phase':'generating','models':states,'updated_utc':datetime.now(timezone.utc).isoformat()})
            time.sleep(30)
        else:raise TimeoutError('Ablation generation timeout')
        for cmd in [['colorfp_ablation.run','evaluate','--run-dir',str(root)],
                    ['colorfp_ablation.plot','--run-dir',str(root)]+(['--publish-paper-assets'] if a.publish_paper_assets else [])]:
            subprocess.run([sys.executable,'-u','-m',*cmd],cwd=HERE.parent,check=True)
        atomic_json(root/'STATUS.json',{'phase':'complete','figures_ready':True,'updated_utc':datetime.now(timezone.utc).isoformat()})
        return
    if not a.models:raise ValueError('Specify model worker list')
    worker='_'.join(a.models)
    try:
        if a.wait_for:
            deadline=time.monotonic()+12*3600
            while time.monotonic()<deadline:
                path=Path(a.wait_for)
                state=json.loads(path.read_text()) if path.exists() else {'phase':'pending'}
                if state['phase'] in ['complete','complete_supported_scope']:break
                if state['phase'] in ['failed','worker_failed']:raise RuntimeError('Preceding GPU job failed; inspect before sharing its device')
                atomic_json(root/'worker_status'/(worker+'.json'),{'phase':'waiting_for_prior_job','dependency':str(path),'updated_utc':datetime.now(timezone.utc).isoformat()})
                time.sleep(30)
            else:raise TimeoutError('Previous GPU jobs did not finish')
        for name in a.models:
            subprocess.run([sys.executable,'-u','-m','colorfp_ablation.run','generate','--run-dir',str(root),'--model',name],cwd=HERE.parent,check=True)
        atomic_json(root/'worker_status'/(worker+'.json'),{'phase':'complete','updated_utc':datetime.now(timezone.utc).isoformat()})
    except Exception as exc:
        atomic_json(root/'worker_status'/(worker+'_failed.json'),{'phase':'failed','error':str(exc),'updated_utc':datetime.now(timezone.utc).isoformat()});raise


if __name__=='__main__':main()
