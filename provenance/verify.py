"""Verify released files, recompute ColorFP F1, optionally check full local archives."""
import argparse
import json
from pathlib import Path

from .archive import inventory, sha256
from .paths import ROOT


def verify_exports():
    source_index = json.loads((ROOT/'results/SOURCES.json').read_text())['files']
    for item in source_index:
        path = ROOT/item['export']
        if sha256(path) != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError(f'Changed exported result: {path}')
    return len(source_index)


def verify_colorfp_metrics():
    from colorfp_experiments.metrics import classification_metrics
    base = ROOT/'results/experiments'
    rows = []
    for relative in ['colorfp_experiments/runs/poger_prefix50_seed2026',
                     'colorfp_prefix_experiments/runs/prefix_onebit_seed2026',
                     'colorfp_prefix_experiments/runs/prefix_half_seed2026']:
        run = base/relative
        config = json.loads((run/'manifest.json').read_text())['config']
        summary = json.loads((run/'results/summary.json').read_text())
        for setting, report in summary.items():
            predictions = [json.loads(line) for line in
                           (run/'results'/setting/'test_predictions.jsonl').read_text().splitlines()]
            metrics = classification_metrics([r['true_model'] for r in predictions],
                                             [r['predicted_model'] for r in predictions],
                                             list(config['fingerprints'][setting]))
            for key in ['macro_f1', 'accuracy', 'num_samples']:
                if abs(metrics[key] - report['test'][key]) > 1e-12:
                    raise ValueError(f'Recomputed metric differs: {relative}, {setting}, {key}')
            rows.append({'run': relative, 'classes': int(setting),
                         'macro_f1': metrics['macro_f1'], 'n': metrics['num_samples']})
    return rows


def verify_archive():
    checked = 0
    differences = []
    for relative, item in inventory()['artifact_files'].items():
        path = ROOT/relative
        if not path.is_file() or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            differences.append(relative)
        checked += 1
    if differences:
        raise ValueError(f'Migration changed historical artifacts: {differences}')
    return checked


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--full-archive', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    report = {'export_files_verified': verify_exports(), 'colorfp_metrics': verify_colorfp_metrics()}
    if args.full_archive:
        report['historical_files_verified'] = verify_archive()
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
