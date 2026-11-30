"""Durable local runner: dependencies, all-model smoke, generation and reports.

No API calls or credentials are used. Logs and stage records survive disconnects.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import HERE, ROOT, RUN, atomic_json, protocol, status


def run_stage(name, module, arguments, python, env):
    status('pipeline', 'running', stage=name)
    log_path = HERE/'logs'/(name+'.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    command = [str(python), '-u', '-m', module, *map(str, arguments)]
    with log_path.open('a') as log:
        log.write('\nCOMMAND ' + json.dumps(command) + '\n'); log.flush()
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            status('pipeline', 'running', stage=name, child_pid=process.pid,
                   log=str(log_path.relative_to(ROOT)), elapsed_seconds=time.monotonic()-started)
            time.sleep(15)
    record = {'command': command, 'returncode': process.returncode,
              'elapsed_seconds': time.monotonic()-started, 'log': str(log_path.relative_to(ROOT))}
    atomic_json(HERE/'status/stages'/(name+'.json'), record)
    if process.returncode:
        raise RuntimeError(f'Stage {name} failed; see {log_path}')


def runtime_env(python, gpu='1', model=None):
    paths = json.loads(subprocess.check_output([str(python), '-c',
        'import site,json;print(json.dumps(site.getsitepackages()))'],text=True))
    libraries = [str(p) for folder in paths for p in sorted(Path(folder).glob('nvidia/*/lib'))]
    previous = os.environ.get('LD_LIBRARY_PATH')
    if previous:
        libraries.append(previous)
    python_paths=[str(ROOT)]
    if model=='minicpm4.1-8b':
        python_paths.insert(0,str(HERE/'.runtime/minicpm'))
    # CUDA's fastest-first numbering can differ from nvidia-smi on this mixed
    # A800/Blackwell host. Resolve the user-visible index to a stable UUID.
    visible=gpu
    if str(gpu).isdigit():
        visible=subprocess.check_output(['nvidia-smi','--id='+str(gpu),
            '--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    return {**os.environ, 'CUDA_DEVICE_ORDER':'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': visible, 'TOKENIZERS_PARALLELISM': 'false',
            'OMP_NUM_THREADS': '1', 'PYTHONPATH': os.pathsep.join(python_paths), 'LD_LIBRARY_PATH': ':'.join(libraries)}


def ready(python, env):
    # The runner may start while the independent environment is being prepared.
    result = subprocess.run([str(python), '-c',
        'import torch, transformers; from transformers import Qwen3_5ForConditionalGeneration, Mistral3ForConditionalGeneration; '
        'assert tuple(map(int,torch.__version__.split("+")[0].split(".")[:2])) >= (2,6)'],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    return result.returncode == 0


def wait_dependencies(python, env):
    cfg = protocol()
    started = time.monotonic()
    while True:
        complete = []
        for name, spec in cfg['models'].items():
            path = Path(spec['path'])/'COLORFP_DOWNLOAD.json'
            if path.exists() and json.loads(path.read_text()).get('status') == 'complete':
                complete.append(name)
        environment_ready = ready(python, env)
        minicpm_env=runtime_env(python,env['CUDA_VISIBLE_DEVICES'],'minicpm4.1-8b')
        compatible=subprocess.run([str(python),'-c',
            'import transformers; assert transformers.__version__=="4.56.1"; import transformers.modeling_attn_mask_utils'],
            env=minicpm_env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=90).returncode==0
        environment_ready = environment_ready and compatible
        if len(complete) == len(cfg['models']) and environment_ready:
            return
        download_status = HERE/'status/download.json'
        if download_status.exists() and json.loads(download_status.read_text()).get('phase') == 'failed':
            raise RuntimeError('Model download exhausted retries; generation was not started')
        status('pipeline', 'waiting_dependencies', complete_models=complete,
               environment_ready=environment_ready, elapsed_seconds=time.monotonic()-started)
        time.sleep(30)


def wait_a800(preferred,stage,minimum_free_mib=45000):
    while True:
        output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free',
                                        '--format=csv,noheader,nounits'],text=True)
        eligible=[]
        for line in output.splitlines():
            index,uuid,name,free=[part.strip() for part in line.split(',')]
            if 'A800' in name and int(free)>=minimum_free_mib:
                eligible.append((index,uuid,int(free)))
        if eligible:
            eligible.sort(key=lambda item:(item[0]==str(preferred) or item[1]==preferred,item[2]),reverse=True)
            return eligible[0][1]
        status('pipeline','waiting_a800',stage=stage,minimum_free_mib=minimum_free_mib)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--run-dir', default=str(RUN))
    parser.add_argument('--main-only', action='store_true')
    parser.add_argument('--resume-after-main',action='store_true')
    parser.add_argument('--resume-t5', action='store_true')
    parser.add_argument('--resume-candidate-features', action='store_true')
    parser.add_argument('--resume-dna', action='store_true')
    args = parser.parse_args()
    env = runtime_env(args.python,args.gpu)
    (HERE/'status').mkdir(exist_ok=True)
    with (HERE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_dependencies(args.python, env)
            main_stages = {'unit_tests','preflight','preflight_minicpm','smoke_audit','main_scores','main_metrics','main_report'}
            main_stages.update('smoke_'+n for n in protocol()['models'])
            main_stages.update('generation_'+n for n in protocol()['models'])
            if args.resume_t5 or args.resume_candidate_features or args.resume_dna:
                args.resume_after_main = True
                main_stages.update({'attack_edits','attack_metrics','detection_timing',
                                    'ablation_scores','ablation_report','baseline_sniffer'})
                main_stages.update('ablation_generation_'+n for n in protocol()['models'])
                main_stages.update('proxy_features_'+n for n in protocol()['proxy_models'])
            if args.resume_candidate_features or args.resume_dna:
                main_stages.update({'baseline_t5_sentinel','baseline_seqxgpt'})
                for name in protocol()['models']:
                    stage_name = 'candidate_features_'+name
                    record = HERE/'status/stages'/(stage_name+'.json')
                    if record.exists() and json.loads(record.read_text())['returncode']==0:
                        main_stages.add(stage_name)
            if args.resume_dna:
                main_stages.update({'baseline_poger_local','baseline_report'})
                for name in protocol()['models']:
                    stage_name = 'dna_gpt_'+name
                    record = HERE/'status/stages'/(stage_name+'.json')
                    if record.exists() and json.loads(record.read_text())['returncode']==0:
                        main_stages.add(stage_name)
            def stage(name,module,arguments=(),model=None):
                if args.resume_after_main and name in main_stages:
                    record = json.loads((HERE/'status/stages'/(name+'.json')).read_text())
                    if record['returncode'] or Path(args.run_dir).resolve()!=RUN.resolve():
                        raise ValueError('Resume requires the completed main experiment')
                    return
                gpu=wait_a800(args.gpu,name,32000 if module=='features' else 45000) if module in {'generation','ablation','features','baselines','poger_local','dna_gpt','attacks','test_protocol'} else args.gpu
                return run_stage(name,'thesis_ch5_2026.src.'+module,arguments,args.python,
                                 runtime_env(args.python,gpu,model))
            stage('unit_tests', 'test_protocol')
            stage('preflight', 'preflight')
            stage('preflight_minicpm','preflight',['--model','minicpm4.1-8b',
                  '--output',HERE/'results/tokenizer_preflight_minicpm.json',
                  '--reference',HERE/'results/tokenizer_preflight.json'],model='minicpm4.1-8b')
            for name in protocol()['models']:
                stage('smoke_'+name, 'generation', ['--model',name,'--smoke','--run-dir',HERE/'runs/smoke_authentic_prompts'],model=name)
            stage('smoke_audit', 'report', ['--smoke','--run-dir',HERE/'runs/smoke_authentic_prompts'])
            for name in protocol()['models']:
                stage('generation_'+name, 'generation', ['--model',name,'--main-only','--run-dir',args.run_dir],model=name)
            stage('main_scores', 'scoring', ['--main-only','--run-dir',args.run_dir])
            stage('main_metrics', 'evaluate', ['--main-only','--run-dir',args.run_dir])
            stage('main_report', 'report', ['--run-dir',args.run_dir])
            stage('attack_edits', 'attacks', ['--run-dir',args.run_dir])
            stage('attack_metrics', 'attack_evaluate', ['--run-dir',args.run_dir])
            stage('detection_timing', 'benchmark', ['--run-dir',args.run_dir])
            if not args.main_only:
                for name in protocol()['models']:
                    stage('ablation_generation_'+name, 'ablation', ['--model',name,'--run-dir',args.run_dir],model=name)
                stage('ablation_scores', 'scoring', ['--ablation-only','--run-dir',args.run_dir])
                stage('ablation_report', 'report', ['--ablation-only','--run-dir',args.run_dir])
                for name in protocol()['proxy_models']:
                    stage('proxy_features_'+name,'features',['--provider',name,'--run-dir',args.run_dir])
                for method in ['sniffer','t5_sentinel','seqxgpt']:
                    stage('baseline_'+method,'baselines',['--method',method,'--run-dir',args.run_dir])
                for name in protocol()['models']:
                    stage('candidate_features_'+name,'features',['--provider',name,'--source-model','--run-dir',args.run_dir],model=name)
                stage('baseline_poger_local','poger_local',['--run-dir',args.run_dir])
                stage('baseline_report','baseline_report',['--run-dir',args.run_dir])
                for name in protocol()['models']:
                    stage('dna_gpt_'+name,'dna_gpt',['--candidate',name,'--run-dir',args.run_dir],model=name)
                stage('dna_gpt_report','dna_gpt',['--run-dir',args.run_dir])
            status('pipeline', 'complete', run=args.run_dir,
                   scope='main, OOD, attacks, detection timing'+(' and ablation, fresh local baselines' if not args.main_only else ''))
        except Exception as error:
            status('pipeline', 'failed', error_type=type(error).__name__, error=str(error))
            raise


if __name__ == '__main__':
    main()
