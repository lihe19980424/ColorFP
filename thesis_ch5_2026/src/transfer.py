"""Bounded range downloads with smaller resumable chunks for this server's proxy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import threading
import time

import requests
from colorfp_experiments.download_models import session, digest

_LOCAL = threading.local()
CHUNK = 4 * 1024 * 1024


def client():
    if not hasattr(_LOCAL, 'session'):
        _LOCAL.session = session()
    return _LOCAL.session


def fetch_range(url, name, start, end, total, folder):
    target = folder/f'range_{start}_{end}'
    if target.exists() and target.stat().st_size == end-start+1:
        return target
    part = target.with_suffix('.partial')
    for attempt in range(8):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > end-start+1:
                raise ValueError('Range partial exceeds expected length')
            if offset == end-start+1:
                part.replace(target)
                return target
            begin = start+offset
            with client().get(url,params={'download':'true','range_start':begin,'ts':int(time.time())},
                 headers={'Range':f'bytes={begin}-{end}'},stream=True,timeout=(20,90)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {begin}-{end}/{total}':
                    raise ValueError('Server returned an unexpected byte range')
                with part.open('ab') as stream:
                    for block in response.iter_content(256*1024):
                        if block:
                            stream.write(block)
            if part.stat().st_size != end-start+1:
                raise ValueError('Incomplete range')
            part.replace(target)
            return target
        except (requests.RequestException,ValueError) as error:
            print('RANGE_RETRY',name,start,end,type(error).__name__,attempt+1,flush=True)
            if attempt == 7:
                raise
            time.sleep(min(2**attempt,15))


def download_file(root,repo,revision,item,range_workers=4):
    from colorfp_experiments.download_models import download_file as small_file
    name = item['rfilename']
    size = item['size']
    expected = item.get('lfs',{}).get('sha256')
    if size < 128*1024*1024:
        return small_file(root,repo,revision,item,1)
    root = Path(root)
    path = root/name
    if path.exists():
        checksum = digest(path)
        if path.stat().st_size != size or (expected and checksum != expected):
            raise ValueError(f'Existing weight file failed its checksum: {path}')
        return {'file':name,'bytes':size,'sha256':checksum}
    partial = path.with_name(name+'.part')
    folder = path.with_name(name+'.ranges')
    folder.mkdir(exist_ok=True)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError('Partial file exceeds expected weight size')
    url = item.get('download_url',f'https://huggingface.co/{repo}/resolve/{revision}/{name}')
    workers = max(1,range_workers)
    with ThreadPoolExecutor(max_workers=workers) as pool,partial.open('ab') as output:
        pending = {}
        next_start = offset
        last_report = time.monotonic()
        while offset < size:
            while next_start < size and len(pending) < 2*workers:
                end = min(next_start+CHUNK,size)-1
                pending[next_start] = pool.submit(fetch_range,url,name,next_start,end,size,folder)
                next_start = end+1
            block = pending.pop(offset).result()
            with block.open('rb') as source:
                shutil.copyfileobj(source,output,1024*1024)
            output.flush()
            offset += block.stat().st_size
            block.unlink()
            if time.monotonic()-last_report > 30 or offset == size:
                os.fsync(output.fileno())
                print('PROGRESS',root.name+'/'+name,offset,'/',size,flush=True)
                last_report = time.monotonic()
    checksum = digest(partial)
    if partial.stat().st_size != size or (expected and checksum != expected):
        raise ValueError(f'Downloaded weight failed its SHA-256: {partial}')
    partial.replace(path)
    shutil.rmtree(folder)
    return {'file':name,'bytes':size,'sha256':checksum}
