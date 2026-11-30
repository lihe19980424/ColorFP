"""Pin five official checkpoints, select index shards, resume and verify downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import time

from colorfp_experiments.download_models import session
from .transfer import download_file
from .common import HERE, protocol, atomic_json, status


def plan(name, spec):
    root = Path(spec['path'])
    marker = root/'COLORFP_DOWNLOAD.json'
    if root.exists() and not marker.exists():
        raise ValueError(f'Untracked existing model directory: {root}')
    if marker.exists():
        old = json.loads(marker.read_text())
        if old['repo'] != spec['repo'] or old['revision'] != spec['revision']:
            raise ValueError(f'Checkpoint identity changed: {name}')
    response = session().get(f'https://huggingface.co/api/models/{spec["repo"]}/revision/{spec["revision"]}',
                             params={'blobs': 'true'}, timeout=(20, 60))
    response.raise_for_status()
    metadata = response.json()
    if metadata['sha'] != spec['revision']:
        raise ValueError('Revision did not resolve to the pinned commit')
    files = {item['rfilename']: item for item in metadata['siblings'] if '/' not in item['rfilename']}
    index = 'model.safetensors.index.json'
    if index not in files:
        raise ValueError(f'Missing Hugging Face weight index: {name}')
    response = session().get(f'https://huggingface.co/{spec["repo"]}/raw/{spec["revision"]}/{index}', timeout=(20, 60))
    response.raise_for_status()
    shards = set(response.json()['weight_map'].values())
    if any(shard not in files for shard in shards):
        raise ValueError('Index names a missing shard')
    # Include custom MiniCPM code and Mistral tekken tokenizer files, excluding duplicate weights.
    selected = [item for filename, item in files.items() if filename in shards or filename == index
                or Path(filename).suffix in {'.json', '.model', '.tiktoken', '.py', '.jinja'}
                or filename in {'README.md', 'LICENSE', 'LICENSE.txt', 'LICENSE.md', 'vocab.txt', 'merges.txt'}]
    root.mkdir(parents=True, exist_ok=True)
    verified = json.loads(marker.read_text()).get('verified_files', []) if marker.exists() else []
    manifest = {'repo': spec['repo'], 'revision': spec['revision'], 'status': 'downloading',
                'expected_files': selected, 'verified_files': verified, 'selection': 'index shards, tokenizer, configuration, pinned custom code'}
    atomic_json(marker, manifest)
    return root, marker, manifest


def run(workers, range_workers):
    cfg = protocol()
    with (HERE/'download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans = {name: plan(name, spec) for name, spec in cfg['models'].items()}
        total = sum(item['size'] for _, _, manifest in plans.values() for item in manifest['expected_files'])
        jobs = sorted([(name, item) for name, (_, _, manifest) in plans.items()
                       for item in manifest['expected_files']], key=lambda job: job[1]['size'])
        completed = {}
        failures = []
        status('download', 'downloading', expected_bytes=total, model_count=len(plans))
        print('TOTAL_BYTES', total, flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for name, item in jobs:
                root, _, manifest = plans[name]
                pending[pool.submit(download_file, root, manifest['repo'], manifest['revision'], item, range_workers)] = (name, item)
            for future in as_completed(pending):
                name, item = pending[future]
                root, marker, manifest = plans[name]
                try:
                    result = future.result()
                    completed[(name, item['rfilename'])] = result
                    entries = {entry['file']: entry for entry in manifest['verified_files']}
                    entries[result['file']] = result
                    manifest['verified_files'] = list(entries.values())
                except Exception as error:
                    failures.append({'model': name, 'file': item['rfilename'], 'error_type': type(error).__name__})
                    print('DOWNLOAD_FAILED', name, item['rfilename'], type(error).__name__, flush=True)
                expected = {entry['rfilename'] for entry in manifest['expected_files']}
                if expected <= {entry['file'] for entry in manifest['verified_files']}:
                    manifest['status'] = 'complete'
                atomic_json(marker, manifest)
                status('download', 'downloading', expected_bytes=total,
                       verified_bytes=sum(entry['bytes'] for entry in completed.values()),
                       complete_models=[key for key, (_, _, value) in plans.items() if value['status'] == 'complete'], failures=failures)
        if failures:
            status('download', 'retry_needed', failures=failures, expected_bytes=total)
            raise RuntimeError('Some model files need a retry; completed files are verified and preserved')
        status('download', 'complete', expected_bytes=total, models=list(plans))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--range-workers', type=int, default=8)
    args = parser.parse_args()
    for attempt in range(1, 9):
        try:
            run(args.workers, args.range_workers)
            return
        except Exception as error:
            print('DOWNLOAD_ATTEMPT_FAILED', attempt, type(error).__name__, flush=True)
            if attempt == 8:
                status('download', 'failed', error_type=type(error).__name__)
                raise
            time.sleep(30)


if __name__ == '__main__':
    main()
