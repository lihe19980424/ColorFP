"""Paths, protocol access, source identities and atomic files for the thesis run."""
import hashlib
import json
from pathlib import Path

from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint, load_jsonl
from provenance.paths import resolve_config

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
CONFIG = HERE / 'configs/protocol.json'
RUN = HERE / 'runs/authentic_prompts_k8_2026'


def protocol():
    return resolve_config(json.loads(CONFIG.read_text()))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def status(name, phase, **extra):
    from datetime import datetime, timezone
    atomic_json(HERE / 'status' / (name + '.json'), {
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'phase': phase, **extra})


def source_hashes():
    files = [*HERE.glob('src/*.py'), CONFIG,
             ROOT/'watermark/colorfp/colorfp.py', ROOT/'watermark/colorfp/attribution.py',
             ROOT/'watermark/colorfp_prefix/colorfp_prefix.py',
             ROOT/'colorfp_experiments/metrics.py', ROOT/'colorfp_ablation/codebooks.py']
    return {str(path.relative_to(ROOT)): sha(path) for path in files}
