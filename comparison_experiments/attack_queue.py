"""Run attack generation and pilot evaluation locally on an A800."""
import subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from colorfp_experiments.data import atomic_json
HERE=Path(__file__).resolve().parent

def main():
    commands=[['comparison_experiments.attacks','--kind','substitution'],
              ['comparison_experiments.attacks','--kind','paraphrase'],
              ['comparison_experiments.evaluate_attacks']]
    for command in commands:
        atomic_json(HERE/'attack_STATUS.json',{'phase':'running','command':command,'updated_utc':datetime.now(timezone.utc).isoformat()})
        with (HERE/'logs/attack_pilot.log').open('a') as log:
            p=subprocess.run([sys.executable,'-u','-m',*command],cwd=HERE.parent,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            atomic_json(HERE/'attack_STATUS.json',{'phase':'failed','command':command,'returncode':p.returncode});raise RuntimeError('Attack job failed')
    atomic_json(HERE/'attack_STATUS.json',{'phase':'complete','updated_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':main()
