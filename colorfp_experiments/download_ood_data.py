"""Fetch the official POGER Table 4 splits without modifying multiclass data."""
from provenance.paths import resource_path
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .data import atomic_json
from .download_models import session

FILES = {
    "QA2W": {"train": "1O1Lq--lqdt-mrY7_Hggh7CIdwEq2HwPT",
             "val": "1FhdJM_MCs109hPVFfmW6s234xgG0R1B4",
             "test": "1IS0Sl5Mmdo6r0QvQ-yRUi9wpm2-qsL4v"},
    "W2QA": {"train": "1vMRoggRJaPDLh432ZggcyK_C1Fo7G9Fm",
             "val": "1oravmnyYLzVp1UiT1pLvmYVTk8pdi5AN",
             "test": "1jnD0XU-jr5XMI1MJQRpkWU5S4_rbWkRD"},
}


def download(root, direction, split, file_id):
    path = root / direction / (split + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://drive.usercontent.google.com/download"
    if not path.exists():
        with session().get(url, params={"id": file_id, "export": "download", "confirm": "t"},
                           timeout=(30, 120)) as response:
            response.raise_for_status()
            data = response.content
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        if not rows or any(not {"text", "label", "source"} <= row.keys() for row in rows):
            raise ValueError(f"Invalid official data: {direction}/{split}")
        temporary = path.with_suffix(".jsonl.part")
        temporary.write_bytes(data)
        temporary.replace(path)
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    result = {"direction": direction, "split": split, "id": file_id,
              "relative_path": str(path.relative_to(root)), "rows": len(rows),
              "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
              "source_url": f"https://drive.google.com/file/d/{file_id}/view"}
    print(f"VERIFIED {direction}/{split}: {len(rows)} rows, {len(data)} bytes", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=resource_path('${DATA_ROOT}/POGER/data/OOD'))
    args = parser.parse_args()
    root = Path(args.output)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, root, direction, split, file_id)
                   for direction, files in FILES.items() for split, file_id in files.items()]
        results = [future.result() for future in futures]
    atomic_json(root / "SOURCE_MANIFEST.json", {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_repository": "https://github.com/ICTMCG/POGER",
        "official_ood_folder": "https://drive.google.com/drive/folders/1uFiaPS8TCM50hgFQdysRlubhr9Lq88Zt",
        "paper_target": "POGER IJCAI 2024 Section 5.3 / Table 4",
        "files": results,
    })


if __name__ == "__main__":
    main()
