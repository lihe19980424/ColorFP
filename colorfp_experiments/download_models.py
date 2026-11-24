"""Download only inference files of pinned public checkpoints, with LFS checksums.

Never replaces an existing model directory unless it contains this script's
download manifest. Interrupted .part files can be resumed by byte range.
"""
from __future__ import annotations
from provenance.paths import resolve_config

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .data import atomic_json


def session():
    s = requests.Session()
    # This host has conflicting uppercase/lowercase proxies; uppercase works.
    proxy = os.environ.get("HTTPS_PROXY")
    if proxy:
        s.trust_env = False
        s.proxies = {"https": proxy, "http": proxy}
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    return s


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_range(repo, revision, name, start, end, total, folder):
    """Fetch a resumable range; the complete file gets LFS SHA-256 verification."""
    target = folder / f"range_{start}_{end}"
    if target.exists() and target.stat().st_size == end - start + 1:
        return target
    temporary = target.with_suffix(".partial")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    for attempt in range(4):
        try:
            with session().get(url, params={"download": "true", "range_start": start,
                                          "ts": int(time.time())},
                               headers={"Range": f"bytes={start}-{end}"}, stream=True,
                               timeout=(30, 90)) as r:
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise ValueError("Range response does not match requested bytes")
                with temporary.open("wb") as f:
                    for block in r.iter_content(1024 * 1024):
                        if block:
                            f.write(block)
            if temporary.stat().st_size != end - start + 1:
                raise ValueError("Incomplete range")
            temporary.replace(target)
            return target
        except (requests.RequestException, ValueError) as exc:
            print(f"RANGE_RETRY {name} {start}-{end}: {type(exc).__name__} ({attempt+1}/4)", flush=True)
            if attempt == 3:
                raise


def download_file(root, repo, revision, item, range_workers=1):
    name = item["rfilename"]
    path = root / name
    expected = item.get("lfs", {}).get("sha256")
    expected_size = item["size"]
    if path.exists():
        if path.stat().st_size != expected_size or (expected and digest(path) != expected):
            raise ValueError(f"Existing file fails integrity check: {path}")
        return {"file": name, "bytes": expected_size, "sha256": digest(path)}
    part = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_size > 128 * 1024 * 1024 and range_workers > 1:
        folder = path.with_name(path.name + ".ranges")
        folder.mkdir(exist_ok=True)
        offset = part.stat().st_size if part.exists() else 0
        chunk_size = 16 * 1024 * 1024
        with ThreadPoolExecutor(max_workers=range_workers) as pool:
            # Keep a bounded look-ahead window so one slow range does not leave
            # every other connection idle at a batch barrier.
            pending = {}
            next_start = offset
            last_report = time.monotonic()
            with part.open("ab") as output:
                while offset < expected_size:
                    while next_start < expected_size and len(pending) < 2 * range_workers:
                        end = min(next_start + chunk_size, expected_size) - 1
                        pending[next_start] = pool.submit(
                            download_range, repo, revision, name, next_start, end,
                            expected_size, folder)
                        next_start = end + 1
                    chunk = pending.pop(offset).result()
                    with chunk.open("rb") as source:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            output.write(block)
                    output.flush()
                    os.fsync(output.fileno())
                    offset += chunk.stat().st_size
                    chunk.unlink()
                    if time.monotonic() - last_report > 30 or offset == expected_size:
                        print(f"PROGRESS {root.name}/{name}: {offset}/{expected_size}", flush=True)
                        last_report = time.monotonic()
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset == expected_size:
            break
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session().get(url, params={"download": "true", "ts": int(time.time())},
                               headers=headers, stream=True, timeout=(30, 90)) as r:
                r.raise_for_status()
                if offset and r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Wrong Content-Range")
                    mode = "ab"
                else:
                    mode = "wb"
                    offset = 0
                last_report = time.monotonic()
                with part.open(mode) as f:
                    for block in r.iter_content(4 * 1024 * 1024):
                        if not block:
                            continue
                        f.write(block)
                        offset += len(block)
                        if time.monotonic() - last_report > 30:
                            print(f"PROGRESS {root.name}/{name}: {offset}/{expected_size}", flush=True)
                            last_report = time.monotonic()
            if offset != expected_size:
                raise ValueError(f"Incomplete download: {offset}/{expected_size}")
            break
        except (requests.RequestException, ValueError) as exc:
            print(f"RETRY {repo}/{name}: {type(exc).__name__}", flush=True)
            if attempt == 3:
                raise
    actual_hash = digest(part)
    if part.stat().st_size != expected_size or (expected and actual_hash != expected):
        raise ValueError(f"Downloaded file fails integrity check: {part}")
    part.replace(path)
    print(f"COMPLETE {path} {expected_size}", flush=True)
    return {"file": name, "bytes": expected_size, "sha256": actual_hash}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("protocol.json")))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--range-workers", type=int, default=1)
    args = parser.parse_args()
    cfg = resolve_config(json.loads(Path(args.config).read_text()))
    jobs = []
    manifests = {}
    for name, spec in cfg["models"].items():
        if spec["revision"] == "local" or (args.models and name not in args.models):
            continue
        root = Path(spec["path"])
        marker = root / "COLORFP_DOWNLOAD.json"
        if root.exists() and not marker.exists():
            raise ValueError(f"Refusing to modify existing untracked model directory: {root}")
        if marker.exists():
            manifest = json.loads(marker.read_text())
            if manifest["repo"] != spec["repo"]:
                raise ValueError("Repository mismatch")
            if manifest["status"] == "complete":
                # Preserve the immutable provenance of models already in use.
                print(f"ALREADY_COMPLETE {name} pinned {manifest['revision']}", flush=True)
                continue
            revision = manifest["revision"]
        else:
            revision = spec["revision"]
        r = session().get(f"https://huggingface.co/api/models/{spec['repo']}/revision/{revision}",
                          params={"blobs": "true"}, timeout=(20, 60))
        r.raise_for_status()
        metadata = r.json()
        files = metadata["siblings"]
        has_safe = any(x["rfilename"].endswith(".safetensors") for x in files)
        small = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
                 "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                 "added_tokens.json", "README.md", "LICENSE", "LICENSE.txt", "LICENSE.md"}
        selected = [x for x in files if "/" not in x["rfilename"] and (
            x["rfilename"] in small
            or (has_safe and (x["rfilename"].endswith(".safetensors")
                             or x["rfilename"] == "model.safetensors.index.json"))
            or (not has_safe and x["rfilename"].startswith("pytorch_model")
                and x["rfilename"].endswith((".bin", ".index.json"))))]
        root.mkdir(parents=True, exist_ok=True)
        manifest = {"repo": spec["repo"], "revision": metadata["sha"],
                    "status": "downloading", "expected_files": selected, "verified_files": []}
        atomic_json(marker, manifest)
        manifests[name] = (marker, manifest)
        print(f"MODEL {name}: {sum(x['size'] for x in selected)/1e9:.2f} GB pinned {metadata['sha']}", flush=True)
        # Config/tokenizer first, then weights: enables tokenizer-only preflight.
        for item in sorted(selected, key=lambda x: x["size"]):
            jobs.append((name, root, spec["repo"], metadata["sha"], item))
    errors = []
    # Preflight every tokenizer before slow weight files occupy all workers.
    jobs.sort(key=lambda job: job[-1]["size"] >= 128 * 1024 * 1024)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_file, root, repo, rev, item, args.range_workers): name
                   for name, root, repo, rev, item in jobs}
        for future in as_completed(futures):
            name = futures[future]
            marker, manifest = manifests[name]
            try:
                manifest["verified_files"].append(future.result())
            except Exception as exc:
                # Exception strings can contain signed network URLs. Log type
                # and model only, while keeping a persistent failure status.
                failure = {"model": name, "error_type": type(exc).__name__}
                errors.append(failure)
                manifest.setdefault("errors", []).append(failure)
                print(f"DOWNLOAD_FAILED {name}: {type(exc).__name__}", flush=True)
            manifest["status"] = ("failed" if manifest.get("errors") else
                                  "complete" if len(manifest["verified_files"]) ==
                                  len(manifest["expected_files"]) else "downloading")
            atomic_json(marker, manifest)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
