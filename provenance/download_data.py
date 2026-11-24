"""Download and verify the three official POGER multiclass splits."""
import hashlib
import json
from pathlib import Path

from colorfp_experiments.data import atomic_json, load_groups
from colorfp_experiments.download_models import session
from .paths import ROOT, resource_root


def main():
    manifest = json.loads((ROOT / 'resources/poger_multiclass_sources.json').read_text())
    destination = resource_root('data') / 'POGER'
    for item in manifest['files']:
        path = destination / item['relative_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Existing dataset differs from the recorded source: {path}')
        else:
            temporary = path.with_suffix('.jsonl.part')
            digest = hashlib.sha256()
            with session().get('https://drive.usercontent.google.com/download',
                               params={'id': item['id'], 'export': 'download', 'confirm': 't'},
                               timeout=(30, 180), stream=True) as response:
                response.raise_for_status()
                with temporary.open('wb') as stream:
                    for block in response.iter_content(1024 * 1024):
                        digest.update(block)
                        stream.write(block)
            if digest.hexdigest() != item['sha256']:
                raise ValueError(f'Download checksum mismatch: {temporary}')
            temporary.replace(path)
        print('VERIFIED', item['relative_path'], flush=True)
    load_groups(destination / 'data/multiclass')
    atomic_json(destination / 'SOURCE_MANIFEST.json', manifest)


if __name__ == '__main__':
    main()
