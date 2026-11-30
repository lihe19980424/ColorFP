"""Read actual local download, process, and experiment state without inference."""
import json
import os
from pathlib import Path

from .common import HERE, protocol


def snapshot():
    result={'models':{},'processes':{},'stages':{}}
    total=present=verified=0
    for name,spec in protocol()['models'].items():
        folder=Path(spec['path']);marker=folder/'COLORFP_DOWNLOAD.json'
        if not marker.exists():result['models'][name]={'state':'not_started'};continue
        data=json.loads(marker.read_text());expected=sum(r['size'] for r in data['expected_files'])
        downloaded=0
        for item in data['expected_files']:
            target=folder/item['rfilename'];partial=target.with_name(target.name+'.part')
            path=target if target.exists() else partial
            if path.exists():downloaded+=min(path.stat().st_size,item['size'])
        checked=sum(r['bytes'] for r in data['verified_files'])
        result['models'][name]={'state':data['status'],'downloaded_gb':round(downloaded/1e9,3),
                               'verified_gb':round(checked/1e9,3),'expected_gb':round(expected/1e9,3)}
        total+=expected;present+=downloaded;verified+=checked
    result['download_total']={'downloaded_gb':round(present/1e9,3),'verified_gb':round(verified/1e9,3),
                              'expected_gb':round(total/1e9,3),'percent':round(100*present/total,2) if total else None}
    for name in ['download','pipeline']:
        path=HERE/'status'/(name+'.pid')
        if path.exists():
            pid=int(path.read_text().strip())
            try:os.kill(pid,0);alive=True
            except ProcessLookupError:alive=False
            result['processes'][name]={'pid':pid,'alive':alive}
        path=HERE/'status'/(name+'.json')
        if path.exists():result['stages'][name]=json.loads(path.read_text())
    return result


if __name__=='__main__':print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
