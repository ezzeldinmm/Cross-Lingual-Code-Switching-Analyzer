"""Freeze the two sentiment conditions used by every Option 1 run.

Both conditions share byte-identical ``dev.jsonl`` and ``test.jsonl``; only the sentiment
training rows differ:

- core: LID train + EESA train (6 near-duplicates removed, 10 % internal dev carved)
- aug:  core train + Lebanese Arabizi train

LID rows use the official Haifa/Sabty splits from ``data/source_splits``. EESA official dev is
the sentiment test set. The Arabizi split comes from ``scripts/import_arabizi.py``.

Usage:
  PYTHONPATH=src python scripts/build_final.py
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch.data import digest, read_lines, save_json, summarize, write_lines  # noqa: E402
from codeswitch.text import nfc, tokenize  # noqa: E402

# Six EESA train rows whose texts are near-duplicates of EESA dev (the test set).
NEAR_DUPLICATE_EESA = {f"eesa-train-{number}" for number in
                       (1402, 1586, 1622, 1684, 2211, 2440)}
LABELS = {"positive": "POS", "negative": "NEG", "neutral": "NEU"}
LID_SOURCES = {"haifa", "sabty"}
SPLITS = ("train", "dev", "test")
SEED = 42


def eesa_row(row: dict, split: str) -> dict:
    """Convert one EESA CSV-derived record to the common post schema."""
    text = nfc(row["text"])
    sentiment = LABELS[row["sentiment"]]
    return dict(
        id=row["id"],
        group_id=row["id"],
        source="eesa",
        split=split,
        raw_text=text,
        offset_origin="original",
        sentiment=sentiment,
        source_sentiment=row["sentiment"],
        dialect="egyptian",
        tokens=tokenize(text),
    )


def stratified_dev(rows: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Carve a per-label internal dev split, matching ``scripts/analyze_planned.py``."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["sentiment"]].append(row)
    rng = random.Random(seed)
    dev: list[dict] = []
    for label in sorted(by_label):
        part = sorted(by_label[label], key=lambda row: row["id"])
        rng.shuffle(part)
        dev.extend(part[:round(len(part) * fraction)])
    dev_ids = {row["id"] for row in dev}
    return [row for row in rows if row["id"] not in dev_ids], dev


def load_lid(directory: Path) -> dict[str, list[dict]]:
    splits = {}
    for split in SPLITS:
        rows = [row for row in read_lines(directory / f"{split}.jsonl")
                if row["source"] in LID_SOURCES]
        for row in rows:
            if row.get("split") != split:
                raise ValueError(f"LID row {row['id']} is in the wrong file")
            if any(row["raw_text"][token["start"]:token["end"]] != token["surface"]
                   for token in row["tokens"]):
                raise ValueError(f"LID offset mismatch in {row['id']}")
        splits[split] = rows
    return splits


def load_eesa(directory: Path) -> dict[str, list[dict]]:
    train = [row for row in read_lines(directory / "train.jsonl")
             if row["id"] not in NEAR_DUPLICATE_EESA]
    dropped = [row["id"] for row in read_lines(directory / "train.jsonl")
               if row["id"] in NEAR_DUPLICATE_EESA]
    if len(dropped) != len(NEAR_DUPLICATE_EESA):
        raise ValueError(f"Expected {len(NEAR_DUPLICATE_EESA)} EESA near-duplicates, "
                         f"found {len(dropped)}: {sorted(dropped)}")
    train = [eesa_row(row, "train") for row in train]
    train, dev = stratified_dev(train, 0.10, SEED)
    for row in dev:
        row["split"] = "dev"
    test = [eesa_row(row, "test") for row in read_lines(directory / "dev.jsonl")]
    return dict(train=train, dev=dev, test=test, dropped=dropped)


def load_arabizi(path: Path) -> dict[str, list[dict]]:
    rows = read_lines(path)
    if not rows:
        raise ValueError(f"No Arabizi rows in {path}; run scripts/import_arabizi.py first.")
    for row in rows:
        if row["source"] != "arabizi_le":
            raise ValueError(f"Unexpected Arabizi source in {row['id']}")
        if row["split"] not in SPLITS:
            raise ValueError(f"Arabizi row {row['id']} has no split")
        if any(token["lid"] is not None for token in row["tokens"]):
            raise ValueError(f"Arabizi row {row['id']} must not carry LID labels")
        if any(row["raw_text"][token["start"]:token["end"]] != token["surface"]
               for token in row["tokens"]):
            raise ValueError(f"Arabizi offset mismatch in {row['id']}")
    return {split: [row for row in rows if row["split"] == split] for split in SPLITS}


def check_ids(rows: list[dict], name: str) -> None:
    identifiers = [row["id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        duplicates = [item for item, count in Counter(identifiers).items() if count > 1]
        raise ValueError(f"Duplicate ids in {name}: {duplicates[:5]}")


def canonical(text: str) -> str:
    return " ".join(nfc(text).casefold().split())


def cross_split_texts(splits: dict[str, list[dict]]) -> list[dict]:
    """Find exact normalized texts that appear in more than one split."""
    seen: dict[str, list[dict]] = defaultdict(list)
    for split, rows in splits.items():
        for row in rows:
            seen[canonical(row["raw_text"])].append(
                dict(split=split, id=row["id"], source=row["source"],
                     sentiment=row.get("sentiment"), text=row["raw_text"])
            )
    return [dict(text=text, rows=rows) for text, rows in seen.items()
            if len({row["split"] for row in rows}) > 1]


def shared_rows(lid: dict[str, list[dict]], eesa: dict[str, list[dict]],
                arabizi: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Dev and test are identical in both conditions."""
    return {
        split: sorted(lid[split] + eesa[split] + arabizi[split], key=lambda row: row["id"])
        for split in ("dev", "test")
    }


def write_condition(directory: Path, splits: dict[str, list[dict]], condition: str,
                    lexicon_source: Path, extra: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        check_ids(splits[split], f"{condition}/{split}")
        write_lines(directory / f"{split}.jsonl", splits[split])
    for name in ("lexicon.json", "normalization_train.jsonl", "franco_pairs.csv"):
        source = lexicon_source / name
        if source.exists():
            shutil.copyfile(source, directory / name)
    all_rows = [row for split in SPLITS for row in splits[split]]
    counts = summarize(all_rows)
    split_hashes = {name: digest(directory / name)
                    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "lexicon.json")
                    if (directory / name).exists()}
    manifest = dict(
        condition=condition,
        seed=SEED,
        generated_by="scripts/build_final.py",
        split_hashes=split_hashes,
        input_hashes=extra["input_hashes"],
        counts=counts,
        posts={split: len(splits[split]) for split in SPLITS},
        sources={split: dict(Counter(row["source"] for row in splits[split]))
                 for split in SPLITS},
        sentiment={split: dict(Counter(row["sentiment"] for row in splits[split]
                                       if row["sentiment"]))
                   for split in SPLITS},
        lid={split: dict(Counter(token["lid"] for row in splits[split]
                                 for token in row["tokens"] if token["lid"]))
             for split in SPLITS},
        exclusions=extra["exclusions"],
        arabizi=extra["arabizi"],
        notes=[
            "dev.jsonl and test.jsonl are identical to the other condition (same hashes).",
            "EESA official dev is the sentiment test set; an internal 10 % dev is carved from train.",
            "Arabizi rows carry no LID labels; the trainer filters them out of LID supervision.",
            "The lexicon is the frozen workbook lexicon copied from data/prepared_franco750.",
        ],
    )
    save_json(directory / "manifest.json", manifest)
    return manifest


def build(lid_dir: Path, eesa_dir: Path, arabizi_path: Path, lexicon_source: Path,
          core_dir: Path, aug_dir: Path) -> tuple[dict, dict]:
    lid = load_lid(lid_dir)
    eesa = load_eesa(eesa_dir)
    arabizi = load_arabizi(arabizi_path)
    shared = shared_rows(lid, eesa, arabizi)

    core = dict(train=sorted(lid["train"] + eesa["train"], key=lambda row: row["id"]),
                dev=shared["dev"], test=shared["test"])
    aug = dict(train=sorted(lid["train"] + eesa["train"] + arabizi["train"],
                            key=lambda row: row["id"]),
               dev=shared["dev"], test=shared["test"])

    extra = dict(
        input_hashes={
            "source_splits": {split: digest(lid_dir / f"{split}.jsonl") for split in SPLITS},
            "eesa": {split: digest(eesa_dir / f"{split}.jsonl") for split in ("train", "dev")},
            "arabizi": digest(arabizi_path),
            "lexicon": {name: digest(lexicon_source / name)
                        for name in ("lexicon.json", "normalization_train.jsonl", "franco_pairs.csv")
                        if (lexicon_source / name).exists()},
        },
        exclusions=dict(
            eesa_near_duplicates=sorted(eesa["dropped"]),
            cross_split_conflicts=[],
        ),
        arabizi=dict(
            file=str(arabizi_path),
            counts={split: len(arabizi[split]) for split in SPLITS},
            labels={split: dict(Counter(row["sentiment"] for row in arabizi[split]))
                    for split in SPLITS},
        ),
    )

    overlaps = cross_split_texts(core)
    allowed = {"hahahaha"}
    unexpected = [item for item in overlaps if canonical(item["text"]) not in allowed]
    if unexpected:
        raise ValueError(f"Unexpected cross-split duplicate texts: {unexpected[:3]}")
    extra["exclusions"]["cross_split_conflicts"] = overlaps
    extra["exclusions"]["allowed_trivial_overlaps"] = sorted(
        {canonical(item["text"]) for item in overlaps} & allowed
    )

    core_manifest = write_condition(core_dir, core, "core", lexicon_source, extra)
    aug_manifest = write_condition(aug_dir, aug, "augmented", lexicon_source, extra)

    if core_manifest["split_hashes"]["dev.jsonl"] != aug_manifest["split_hashes"]["dev.jsonl"]:
        raise ValueError("dev split differs between conditions")
    if core_manifest["split_hashes"]["test.jsonl"] != aug_manifest["split_hashes"]["test.jsonl"]:
        raise ValueError("test split differs between conditions")
    return core_manifest, aug_manifest


def plan_check(core: dict, aug: dict) -> list[str]:
    """Compare the frozen counts with the plan's expected post counts."""
    expected = {
        "core": {"train": (6212, 80236), "dev": (1224, 14980), "test": (1802, 22697)},
        "augmented": {"train": (8449, 106163), "dev": (1224, 14980), "test": (1802, 22697)},
    }
    messages = []
    for name, manifest in (("core", core), ("augmented", aug)):
        for split, (posts, tokens) in expected[name].items():
            actual_posts = manifest["posts"][split]
            actual_tokens = sum(source[split]["tokens"]
                                for source in manifest["counts"].values())
            messages.append(
                f"{name}/{split}: posts {actual_posts}/{posts}, "
                f"tokens {actual_tokens}/{tokens}"
            )
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lid", type=Path, default=ROOT / "data/source_splits")
    parser.add_argument("--eesa", type=Path, default=ROOT / "data/eesa")
    parser.add_argument("--arabizi", type=Path,
                        default=ROOT / "data/external/arabizi_lebanese.jsonl")
    parser.add_argument("--lexicon", type=Path, default=ROOT / "data/prepared_franco750")
    parser.add_argument("--core", type=Path, default=ROOT / "data/prepared_final")
    parser.add_argument("--aug", type=Path, default=ROOT / "data/prepared_final_aug")
    args = parser.parse_args()
    core, aug = build(args.lid, args.eesa, args.arabizi, args.lexicon, args.core, args.aug)
    print(json.dumps(dict(
        core={split: core["posts"][split] for split in SPLITS},
        augmented={split: aug["posts"][split] for split in SPLITS},
        core_sentiment=core["sentiment"],
        aug_sentiment=aug["sentiment"],
        core_sources=core["sources"],
        aug_sources=aug["sources"],
    ), ensure_ascii=False, indent=2))
    for message in plan_check(core, aug):
        print(message)


if __name__ == "__main__":
    main()
