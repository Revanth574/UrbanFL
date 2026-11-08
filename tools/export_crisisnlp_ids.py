"""
Write the shareable part of CrisisNLP CrowdFlower v2 into the repo: data/crisisnlp_ids/<event>.tsv with columns
tweet_id, label (as in the source, all 12 events, no text), plus manifest.json with each source TSV's SHA-256 and row
count. QCRI's terms allow sharing tweet IDs; the texts stay outside the repo (src/fl/partition.crisisnlp_root).

Run:  python -m tools.export_crisisnlp_ids
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from src.fl.partition import REPO_ROOT, crisisnlp_root

OUT = REPO_ROOT / "data" / "crisisnlp_ids"


def main() -> None:
    root = crisisnlp_root()
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for tsv in sorted(root.glob("*/*.tsv")):
        df = pd.read_csv(tsv, sep="\t", dtype=str, quoting=3, encoding="utf-8")
        ids = df[["tweet_id", "label"]].copy()
        ids["tweet_id"] = ids["tweet_id"].str.strip("'")
        event = tsv.parent.name
        ids.to_csv(OUT / f"{event}.tsv", sep="\t", index=False, lineterminator="\n")
        files[event] = {"source_file": f"{event}/{tsv.name}", "rows": int(len(ids)),
                        "source_sha256": hashlib.sha256(tsv.read_bytes()).hexdigest()}
    (OUT / "manifest.json").write_text(json.dumps({
        "dataset": "CrisisNLP CrowdFlower v2 (Imran, Mitra, Castillo, LREC 2016)",
        "text_included": False,
        "terms": "QCRI: 'You will keep the contents of these dataset(s) confidential (you can always share the "
                 "tweet-ids)'. Texts are kept outside the repository (docs/EXTERNAL_DATA.md).",
        "columns": ["tweet_id", "label"], "files": files}, indent=1), encoding="utf-8")
    print(f"wrote {len(files)} id tables to {OUT}")


if __name__ == "__main__":
    main()
