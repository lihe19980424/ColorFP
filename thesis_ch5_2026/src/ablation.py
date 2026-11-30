"""Run the frozen generation implementation with the supplement task schedule."""
import argparse
from unittest.mock import patch

from . import generation
from .common import RUN


def ablation_tasks(cfg, include_ablation=True):
    seed = cfg['generation_seeds'][0]
    for variant in ('fixed', 'prefix'):
        for h in cfg['ablation_weights']:
            if h != cfg['active_bits']:
                for split in ('val', 'test'):
                    yield variant, h, seed, split


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--run-dir', default=str(RUN))
    args = parser.parse_args()
    # Existing shards authenticate the generation module by its full file hash.
    # Substitute only the task iterator inside this dedicated worker process.
    with patch.object(generation, 'tasks', ablation_tasks):
        generation.generate(args.model, args.run_dir)
