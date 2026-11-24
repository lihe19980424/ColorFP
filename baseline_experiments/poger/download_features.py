"""Download only public author-provided POGER features; no model/API sampling."""
from provenance.paths import resource_path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from colorfp_experiments.download_models import session
from colorfp_experiments.data import atomic_json

FILES={'train_poger_feature.jsonl':'1-nk1HPfZKVdirjQrOASKDXpFkfDToDaz',
       'test_poger_feature.jsonl':'1PIRGV7voYHY1HHju-8DBtH7o_qhgvzQc'}
ROOT=Path(resource_path('${DATA_ROOT}/POGER/features'))


def fetch(pair):
    name,file_id=pair
    path=ROOT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with session().get('https://drive.usercontent.google.com/download',
             params={'id':file_id,'export':'download','confirm':'t'},timeout=(30,180),stream=True) as r:
            r.raise_for_status()
            temporary=path.with_suffix('.part')
            with temporary.open('wb') as f:
                for block in r.iter_content(1024*1024): f.write(block)
        with temporary.open() as f:
            for line in f:
                row=json.loads(line)
                if not {'text','label','label_int','est_prob_list','target_roberta_idx'}<=row.keys():
                    raise ValueError('Invalid feature file')
        temporary.replace(path)
    content=path.read_bytes()
    rows=[json.loads(line) for line in content.splitlines() if line.strip()]
    print(name,len(rows),'rows',len(content),'bytes',flush=True)
    return {'name':name,'id':file_id,'rows':len(rows),'bytes':len(content),
            'sha256':hashlib.sha256(content).hexdigest(),
            'url':f'https://drive.google.com/file/d/{file_id}/view'}


def main():
    with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(fetch,FILES.items()))
    atomic_json(ROOT/'SOURCE_MANIFEST.json',{'repository':'https://github.com/ICTMCG/POGER',
        'official_folder':'https://drive.google.com/drive/folders/1Cjejo-FgS2OOVzfho4Z26FsQUJK0leVE',
        'downloaded_utc':datetime.now(timezone.utc).isoformat(),'files':results})


if __name__=='__main__': main()
