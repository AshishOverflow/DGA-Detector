"""Extract domain labels, deduplicate, drop label conflicts, build splits into data/processed/.

Usage: python scripts/02_build_dataset.py

Reads config/dataset.toml and the files 01_download.py put in data/raw/. Writes the four
splits as CSV plus summary.json, and prints the summary. The rules live in dga.dataset.
"""

import json
import sys
import tomllib
from pathlib import Path

from dga.dataset import DatasetConfig, build_dataset, write_dataset

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "dataset.toml"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    tranco, umudga, build = config["tranco"], config["umudga"], config["build"]
    if not tranco["list_id"] or not build["held_out_families"]:
        print("Record the Tranco list ID and the held-out families in config/dataset.toml first.")
        return 1

    tranco_csv = RAW / f"tranco_{tranco['list_id']}_top{tranco['top_n']}.csv"
    legit = [line.split(",", 1)[1] for line in tranco_csv.read_text(encoding="utf-8").splitlines()]
    legit = legit[: tranco["top_n"]]
    dga = {
        entry["variant"]: (RAW / "umudga" / f"{entry['variant']}.txt").read_text(encoding="utf-8").split()
        for entry in umudga["files"]
    }

    dataset = build_dataset(
        legit,
        dga,
        DatasetConfig(**{**build, "held_out_families": tuple(build["held_out_families"])}),
    )
    write_dataset(dataset, PROCESSED)
    summary = {
        "data": {"tranco_list_id": tranco["list_id"], "umudga_doi": umudga["doi"], "umudga_version": umudga["version"]},
        "config": build,
        **dataset.summary,
    }
    (PROCESSED / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_summary(summary)
    print(f"\nWrote {', '.join(dataset.splits)} and summary.json to {PROCESSED.relative_to(ROOT)}")
    return 0


def print_summary(s: dict) -> None:
    print(f"Tranco {s['data']['tranco_list_id']}, UMUDGA {s['data']['umudga_doi']}\n")
    print(f"{'':32}{'legit':>10}{'dga':>10}")
    for key in ("input_rows", "unextractable_removed", "duplicates_removed"):
        print(f"{key:32}{s[key]['legit']:>10,}{s[key]['dga']:>10,}")
    conflicts = s["label_conflicts_removed"]
    print(f"{'label_conflicts_removed':32}{conflicts:>10,}{conflicts:>10,}")
    downsampled = s["training_downsampled_removed"]
    print(f"{'training_downsampled_removed':32}{downsampled['legit']:>10,}{downsampled['dga']:>10,}")
    cross = s["cross_family_labels"]
    print(f"\ncross-family labels: {cross['found']} found, {cross['removed_from_family_held_out']} removed from the family-held-out test set")
    capped = ", ".join(f"{f} {n:,}" for f, n in s["family_cap_removed"].items())
    print(f"removed by the family cap ({s['config']['family_cap']:,}): {capped}")
    gone = ", ".join(s["families_with_no_domains_left"]) or "none"
    print(f"families with no domains left after extraction, deduplication and conflicts: {gone}")

    families = sorted({f for split in s["splits"].values() for f in split["dga_families"]})
    names = list(s["splits"])
    print(f"\n{'':16}" + "".join(f"{n:>22}" for n in names))
    for label, key in (("legit", "legit"), ("dga", "dga")):
        print(f"{label:16}" + "".join(f"{s['splits'][n][key]:>22,}" for n in names))
    print()
    for f in families:
        print(f"  {f:14}" + "".join(f"{s['splits'][n]['dga_families'].get(f, 0):>22,}" for n in names))


if __name__ == "__main__":
    sys.exit(main())
