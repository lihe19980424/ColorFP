"""Regenerate published LaTeX tables from the compact exported results."""
import shutil
import tempfile
from pathlib import Path

from .paths import ROOT


def main():
    from baseline_experiments import export_results_table as baseline
    from comparison_experiments import report as comparison
    from colorfp_prefix_experiments import report as prefix
    from colorfp_prefix_experiments import adapter

    with tempfile.TemporaryDirectory(prefix='model_provenance_tables_') as temporary:
        stage = Path(temporary)
        shutil.copytree(ROOT / 'results/experiments', stage, dirs_exist_ok=True)
        tables = stage / 'paper/tables'
        tables.mkdir(parents=True)
        # Exporters retain their established metric and table formatting logic.
        baseline.ROOT = stage
        baseline.OUT = tables
        comparison.ROOT = stage
        comparison.HERE = stage / 'comparison_experiments'
        prefix.ROOT = stage
        prefix.HERE = stage / 'colorfp_prefix_experiments'
        prefix.BASE = prefix.HERE / 'runs/paired_attacks_seed2026'
        adapter.FIXED = stage / 'colorfp_experiments/runs/poger_prefix50_seed2026'
        adapter.FIXED_OOD = stage / 'colorfp_experiments/runs/poger_ood_prefix50_seed2026'
        adapter.variant_root = lambda variant: prefix.HERE / 'runs' / f'{variant}_seed2026'
        prefix.main()
        comparison.main()
        baseline.main()
        destination = ROOT / 'paper/tables'
        destination.mkdir(parents=True, exist_ok=True)
        for path in tables.iterdir():
            shutil.copy2(path, destination / path.name)
        preview = stage / 'paper/reproduced_results_preview.tex'
        shutil.copy2(preview, ROOT / 'paper' / preview.name)
    print('Tables regenerated from exported metrics.')


if __name__ == '__main__':
    main()
