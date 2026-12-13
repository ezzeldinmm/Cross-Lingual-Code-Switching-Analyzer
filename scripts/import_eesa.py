"""Rebuild ``data/eesa/{train,dev}.jsonl`` from the pinned EESA CSVs.

The CSVs have no header: ``text,sentiment``. Row order is stable, so a row's id is its
1-based CSV line number (``eesa-train-898``). Train rows whose normalized text appears in dev
are dropped, and repeated normalized train texts keep their first occurrence. This reproduces
the frozen JSONL byte for byte.

Usage:
  PYTHONPATH=src python scripts/import_eesa.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch.data import digest, save_json, write_lines  # noqa: E402
from codeswitch.text import nfc  # noqa: E402

REVISION = "c98f360aa121a26ead8b23db61e78e60d72cca60"
SOURCES = {
    "train": f"https://raw.githubusercontent.com/ASTalaat/EESA-Corpus/{REVISION}/EESA-Train.csv",
    "dev": f"https://raw.githubusercontent.com/ASTalaat/EESA-Corpus/{REVISION}/EESA-Dev.csv",
}
FILES = {"train": "EESA-Train.csv", "dev": "EESA-Dev.csv"}
LABELS = {"positive", "negative", "neutral"}


def canonical(text: str) -> str:
    return " ".join(nfc(text).casefold().split())


def read_csv(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    bad = [index + 1 for index, row in enumerate(rows) if len(row) != 2]
    if bad:
        raise ValueError(f"{path.name}: expected 2 columns, bad rows {bad[:5]}")
    labels = {row[1].strip().casefold() for row in rows}
    if not labels <= LABELS:
        raise ValueError(f"{path.name}: unexpected labels {sorted(labels - LABELS)}")
    return [(row[0], row[1].strip().casefold()) for row in rows]


def build(source: list[tuple[str, str]], dev: list[tuple[str, str]]) -> tuple[list[dict], list[dict], list[dict]]:
    dev_keys = {canonical(text) for text, _ in dev}
    seen: set[str] = set()
    rows, removed = [], []
    for index, (text, sentiment) in enumerate(source, start=1):
        key = canonical(text)
        reason = ("matches dev text" if key in dev_keys else
                  "duplicate train text" if key in seen else None)
        if reason:
            removed.append(dict(id=f"eesa-train-{index}", reason=reason))
            continue
        seen.add(key)
        rows.append(dict(id=f"eesa-train-{index}", text=text, sentiment=sentiment,
                         source="eesa"))
    return rows, removed, [dict(id=f"eesa-dev-{index}", text=text, sentiment=sentiment,
                                source="eesa")
                           for index, (text, sentiment) in enumerate(dev, start=1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/eesa")
    parser.add_argument("--output", type=Path, default=ROOT / "data/eesa")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train_raw = read_csv(args.input / FILES["train"])
    dev_raw = read_csv(args.input / FILES["dev"])
    train, removed, dev = build(train_raw, dev_raw)
    write_lines(args.output / "train.jsonl", train)
    write_lines(args.output / "dev.jsonl", dev)

    manifest = dict(
        source=SOURCES,
        revision=REVISION,
        generated_by="scripts/import_eesa.py",
        deduplication="NFC + casefold + whitespace collapse",
        input_hashes={name: digest(args.input / FILES[split])
                      for split, name in FILES.items()},
        split_hashes={name: digest(args.output / f"{name}.jsonl")
                      for name in ("train", "dev")},
        raw_counts={split: dict(Counter(label for _, label in part))
                    for split, part in (("train", train_raw), ("dev", dev_raw))},
        counts={split: dict(Counter(row["sentiment"] for row in part))
                for split, part in (("train", train), ("dev", dev))},
        removed_train=removed,
    )
    save_json(args.output / "manifest.json", manifest)
    print(json.dumps(dict(rows={split: len(part) for split, part in
                                (("train", train), ("dev", dev))},
                          removed=removed, hashes=manifest["split_hashes"]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
