"""Run one thesis module with isolated libraries and optional MiniCPM runtime."""
import argparse
import subprocess
import sys

from .pipeline import runtime_env
from .common import ROOT


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--python',required=True)
    parser.add_argument('--gpu',default='1')
    parser.add_argument('--model-runtime')
    parser.add_argument('module')
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    module=args.module if '.' in args.module else 'thesis_ch5_2026.src.'+args.module
    sys.exit(subprocess.call([args.python,'-u','-m',module,*args.arguments],cwd=ROOT,
        env=runtime_env(args.python,args.gpu,args.model_runtime)))
