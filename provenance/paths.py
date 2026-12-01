"""Resolve repository files and external resources without machine-specific paths."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PATH_KEYS = {'path', 'dataset', 'dataset_dir', 'ood_dir', 'official_data',
              'feature_dir', 'roberta_path', 'cache_run', 'original_prompts'}


def resource_root(kind):
    variable = {'data': 'MODEL_PROVENANCE_DATA_ROOT',
                'models': 'MODEL_PROVENANCE_MODEL_ROOT'}[kind]
    local_file = ROOT / 'paths.local.json'
    local = json.loads(local_file.read_text()) if local_file.exists() else {}
    value = os.environ.get(variable, local.get(kind, kind))
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def resource_path(value):
    """Resolve new placeholders and paths saved in pre-migration manifests."""
    value = str(value)
    prefixes = [('${DATA_ROOT}', resource_root('data')),
                ('${MODEL_ROOT}', resource_root('models')),
                ('${REPO_ROOT}', ROOT)]
    # Historical paths are recognized for reading archived experiment metadata.
    legacy_home = '/home/' + 'lihe'
    prefixes += [(legacy_home + '/dataset', resource_root('data')),
                 (legacy_home + '/models', resource_root('models')),
                 (legacy_home + '/MarkLLM/Model_Provenance', ROOT),
                 (legacy_home + '/Model_Provenance', ROOT),
                 (legacy_home + '/MarkLLM', ROOT)]
    for prefix, root in prefixes:
        if value == prefix or value.startswith(prefix + '/'):
            suffix = value[len(prefix):].lstrip('/')
            if root == ROOT and suffix.startswith('watermark/paper/'):
                suffix = 'paper/' + suffix[len('watermark/paper/'):]
            return str(root / suffix)
    path = Path(os.path.expandvars(value)).expanduser()
    return str(path if path.is_absolute() else ROOT / path)


def resolve_config(value):
    """Return a resolved copy. Original manifests and their hashes stay intact."""
    if isinstance(value, list):
        return [resolve_config(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: resource_path(item) if key in _PATH_KEYS and isinstance(item, str)
            else resolve_config(item) for key, item in value.items()}


def portable_config(value):
    """Convert resolved configuration back to placeholders before saving it."""
    if isinstance(value, list):
        return [portable_config(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in _PATH_KEYS and isinstance(item, str):
            for prefix, root in [('${DATA_ROOT}', resource_root('data')),
                                 ('${MODEL_ROOT}', resource_root('models')),
                                 ('${REPO_ROOT}', ROOT)]:
                try:
                    relative = Path(item).relative_to(root)
                except ValueError:
                    continue
                item = prefix + '/' + relative.as_posix()
                break
        result[key] = portable_config(item)
    return result
