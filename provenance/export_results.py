"""Export measured metrics and label predictions from the preserved local runs."""
import json
import shutil
from pathlib import Path

from .archive import sha256
from .paths import ROOT

RUNS = [
    'baseline_experiments/sniffer/runs/poger8_blackbox_seed2026',
    'baseline_experiments/t5_sentinel/runs/poger8_seed2026',
    'baseline_experiments/seqxgpt/runs/poger8_blackbox_seed2026',
    'baseline_experiments/dna_gpt/runs/poger5_k3_seed2026',
    'baseline_experiments/poger/runs/poger8_official_features_seed2026',
    'colorfp_experiments/runs/poger_prefix50_seed2026',
    'colorfp_experiments/runs/poger_ood_prefix50_seed2026',
    'colorfp_ablation/runs/k8_h1to7_seed2026',
    'colorfp_prefix_experiments/runs/prefix_onebit_seed2026',
    'colorfp_prefix_experiments/runs/prefix_half_seed2026',
    'colorfp_prefix_experiments/runs/paired_attacks_seed2026',
    'comparison_experiments/runs/attack_pilot',
] + [f'comparison_experiments/runs/{method}_{k}class'
     for method in ['sniffer', 't5_sentinel', 'seqxgpt', 'dna_gpt', 'poger'] for k in [3, 5]]


def selected(path, run):
    relative = path.relative_to(run)
    if path.is_symlink() or not path.is_file():
        return False
    # Numeric results, source identities and label predictions only.
    if path.name in {'manifest.json', 'summary.json', 'metrics.json', 'selection.json',
                     'confidence_intervals.json', 'VALIDATION_REPORT.json',
                     'verification.json', 'results.csv', 'RESULTS.md'}:
        return True
    if 'model_manifests' in relative.parts:
        return path.suffix == '.json'
    if path.name.endswith('predictions.jsonl') or 'evaluated' in relative.parts:
        return path.suffix == '.jsonl'
    return False


def main():
    destination = ROOT / 'results/experiments'
    index = []
    for relative in RUNS:
        run = ROOT / relative
        if not run.exists():
            raise FileNotFoundError(f'Local full-run archive required for export: {run}')
        for path in sorted(run.rglob('*')):
            if not selected(path, run):
                continue
            source = path.relative_to(ROOT)
            target = destination / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            index.append({'source': str(source), 'export': str(target.relative_to(ROOT)),
                          'bytes': target.stat().st_size, 'sha256': sha256(target)})
    # Latest completed overviews and independent validations.
    for source, target in [
        ('comparison_experiments/results/summary.json', 'class_settings.json'),
        ('comparison_experiments/results/RESULTS.md', 'baseline_results.md'),
        ('colorfp_prefix_experiments/results/summary.json', 'prefix_full.json'),
        ('colorfp_prefix_experiments/results/RESULTS.md', 'prefix_results.md'),
        ('colorfp_prefix_experiments/results/FINAL_VALIDATION.json', 'prefix_validation.json'),
        ('colorfp_ablation/runs/k8_h1to7_seed2026/RESULTS.md', 'ablation_results.md'),
    ]:
        path = ROOT / source
        output = ROOT / 'results' / target
        shutil.copy2(path, output)
        index.append({'source': source, 'export': str(output.relative_to(ROOT)),
                      'bytes': output.stat().st_size, 'sha256': sha256(output)})
    (ROOT / 'results/SOURCES.json').write_text(json.dumps({'files': index}, indent=2) + '\n')
    print(f'Exported {len(index)} files, {sum(item["bytes"] for item in index)/1024**2:.2f} MiB')


if __name__ == '__main__':
    main()
