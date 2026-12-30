"""Restore the frozen training shards and verify their original hashes."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path


def restore(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    results = root / "results"
    with (results / "collection.csv").open(newline="", encoding="utf-8") as f:
        entries = list(csv.DictReader(f))
    for row in entries:
        stem = row["shard"]
        target = dest / (stem + ".bin")
        with gzip.open(root / "data_archive" / (stem + ".bin.gz"), "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for {stem}")
        if target.exists():
            if target.read_bytes() != raw:
                raise FileExistsError(f"Existing shard differs: {target}")
        else:
            with target.open("xb") as f:
                f.write(raw)
        log = dest / (stem + ".log")
        if not log.exists():
            with log.open("xb") as f:
                f.write((results / "collection_logs" / log.name).read_bytes())
    print(f"Restored and verified {len(entries)} training and validation shards.")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here / "data")
    args = parser.parse_args()
    restore(here, args.out)

