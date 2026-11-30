"""Inspect source datasets for authentic prompts and recover only verifiable matches."""
import csv
import io
import json
from pathlib import Path
import re
import unicodedata

from colorfp_experiments.download_models import session, download_file
from .common import HERE, atomic_json, sha
from provenance.paths import resource_root

SOURCES = {
    'bbc': ('SetFit/bbc-news', '9c31f7087a8c225be8b4c420d70216ef1f121eb0', 'bbc-text.csv'),
    'ielts': ('karanzrk/ielts', 'a9b41ba547aaad5566ce99b6c63593f6052a9336', 'ielts_num.csv'),
    'quora': ('toughdata/quora-question-answer-dataset', '359cbfa702e23902bd5efd769370e016702056a1', 'Quora-QuAD.jsonl'),
    'ielts_prompt': ('chillies/IELTS_essay_human_feedback', '6dafdca5338a88ef93c9aa710ede5f68312c3ae5', 'ielts_essay_evaluation_human_feedback.csv'),
    'eli5_hc3': ('Hello-SimpleAI/HC3', '4d0ff18143b5a7e1b1e79beb540c04549d1e59d3', 'reddit_eli5.jsonl'),
}


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).lower().split())


def fetch(name, repo, revision, filename):
    root = resource_root('data')/'POGER_prompt_sources'/name
    root.mkdir(parents=True, exist_ok=True)
    response = session().get(f'https://huggingface.co/api/datasets/{repo}/revision/{revision}',
                             params={'blobs': 'true'}, timeout=(20, 60))
    response.raise_for_status()
    item = next(item for item in response.json()['siblings'] if item['rfilename'] == filename)
    target = root/filename
    download_file(root,'datasets/'+repo,revision,item,range_workers=2)
    return target, {'repo': repo, 'revision': revision, 'file': filename,
                    'bytes': target.stat().st_size, 'sha256': sha(target)}


def main():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(fetch, name, *spec): name for name, spec in SOURCES.items()}
        for future in as_completed(jobs):
            name = jobs[future]
            path, identity = future.result()
            if path.suffix == '.csv':
                rows = list(csv.DictReader(io.StringIO(path.read_text())))
            else:
                rows = [json.loads(line) for line in path.open() if line.strip()]
            results[name] = {'source': identity, 'rows': len(rows), 'fields': list(rows[0]) if rows else []}
            print('SOURCE_SCHEMA', name, json.dumps(results[name], ensure_ascii=False), flush=True)
            atomic_json(HERE/'results/PROMPT_SOURCE_INVESTIGATION.json', results)


if __name__ == '__main__':
    main()
