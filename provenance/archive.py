"""Read verified pre-migration runs while preserving original experiment identities."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .paths import ROOT, resource_path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def inventory():
    return json.loads((ROOT / 'migration/before.json').read_text())


def ensure_writable_run(root):
    """Existing archived runs require a distinct output directory for new work."""
    path = Path(root).resolve() / 'manifest.json'
    try:
        relative = str(path.relative_to(ROOT))
    except ValueError:
        return
    if relative in inventory()['artifact_files']:
        raise ValueError('This is a preserved pre-migration run. Choose a new run directory.')


def validate_code_identity(recorded, current, manifest_path):
    if recorded == current:
        return
    manifest_path = Path(manifest_path).resolve()
    relative = str(manifest_path.relative_to(ROOT))
    original = inventory()['artifact_files'].get(relative)
    if original is None or sha256(manifest_path) != original['sha256']:
        raise ValueError('Experiment/core code or archived manifest changed. Use a new run.')
    mapping = json.loads((ROOT / 'migration/code_map.json').read_text())
    # Sniffer records filenames relative to its own method directory.
    method_root = relative.split('/runs/', 1)[0]
    def canonical(key):
        if Path(key).is_absolute():
            return str(Path(resource_path(key)).relative_to(ROOT))
        if key in mapping:
            return key
        return method_root + '/' + key
    saved = {canonical(key): value for key, value in recorded.items()}
    actual = {canonical(key): value for key, value in current.items()}
    if saved.keys() != actual.keys():
        raise ValueError('Archived source file set changed. Use a new run.')
    for name, digest in saved.items():
        transition = mapping.get(name)
        if transition is None or digest != transition['before'] or actual[name] != transition['after']:
            raise ValueError(f'Unregistered source change in {name}. Use a new run.')
