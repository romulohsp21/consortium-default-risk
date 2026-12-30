"""Download the monthly BCB consortium zips (cached in data/raw/) and write a manifest."""
from __future__ import annotations

import hashlib
import json
import time
import zipfile

import requests

from . import config as C


def _get(url: str, dest) -> None:
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "research-download/1.0"})
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            zipfile.ZipFile(tmp).testzip()
            tmp.replace(dest)
            return
        except Exception:  # noqa: BLE001 - retry any network/zip error
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def download_all() -> dict:
    C.RAW.mkdir(parents=True, exist_ok=True)
    man_path = C.RAW / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"files": {}}
    new = 0
    for ym in C.months():
        dest = C.RAW / f"{ym}Consorcios.zip"
        if not dest.exists():
            _get(C.ZIP_URL.format(yyyymm=ym), dest)
            new += 1
            time.sleep(0.3)
        manifest["files"][dest.name] = {
            "url": C.ZIP_URL.format(yyyymm=ym),
            "bytes": dest.stat().st_size,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
    if new:
        manifest["accessed"] = time.strftime("%Y-%m-%d")
    manifest.setdefault("accessed", C.ACCESS_DATE)
    manifest["source_page"] = C.PAGE_URL
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f"  {len(C.months())} monthly files ({new} downloaded now)")
    return manifest
