"""Fetch the pinned Tranco list and UMUDGA domain lists into data/raw/, verifying checksums.

Usage: python scripts/01_download.py

Reads config/dataset.toml. Files already present with the right checksum are skipped.
Any checksum mismatch stops the script: a silently changed download must never change results.
"""

import hashlib
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "dataset.toml"
RAW = ROOT / "data" / "raw"

TRANCO_URL = "https://tranco-list.eu/download/{list_id}/{top_n}"
UMUDGA_URL = "https://data.mendeley.com/public-files/datasets/y8ph45msv8/files/{file_id}/file_downloaded"
USER_AGENT = "dga-detector-download"


def main() -> int:
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    ok = download_umudga(config["umudga"])
    ok = download_tranco(config["tranco"]) and ok
    return 0 if ok else 1


def download_umudga(umudga: dict) -> bool:
    print(f"UMUDGA {umudga['doi']} (version {umudga['version']}): {len(umudga['files'])} variant lists")
    ok = True
    for entry in umudga["files"]:
        path = RAW / "umudga" / f"{entry['variant']}.txt"
        ok = fetch(UMUDGA_URL.format(file_id=entry["file_id"]), path, entry["sha256"]) and ok
    return ok


def download_tranco(tranco: dict) -> bool:
    if not tranco["list_id"]:
        print("Tranco: no list_id recorded in config/dataset.toml yet; skipped.")
        return False
    path = RAW / f"tranco_{tranco['list_id']}_top{tranco['top_n']}.csv"
    url = TRANCO_URL.format(list_id=tranco["list_id"], top_n=tranco["top_n"])
    if not tranco["sha256"]:
        fetch(url, path, expected_sha256=None)
        print(f"Tranco {tranco['list_id']}: no checksum recorded yet. Record this in config/dataset.toml:")
        print(f'  sha256 = "{sha256_of(path)}"')
        return False
    return fetch(url, path, tranco["sha256"])


def fetch(url: str, path: Path, expected_sha256: str | None) -> bool:
    """Download url to path unless it is already there with the expected checksum."""
    if expected_sha256 and path.exists() and sha256_of(path) == expected_sha256:
        print(f"  ok (cached)  {path.relative_to(ROOT)}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        print(f"  CHECKSUM MISMATCH  {path.relative_to(ROOT)}: expected {expected_sha256}, got {actual}")
        return False
    path.write_bytes(data)
    print(f"  ok           {path.relative_to(ROOT)}")
    return True


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
