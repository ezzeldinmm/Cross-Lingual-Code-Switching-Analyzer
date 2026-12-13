"""Import the Kaggle Lebanese Arabizi files and freeze a group-aware split.

The Kaggle dataset ships three overlapping snapshots. The project uses the union of the
``unbalanced`` and ``3-class`` files (the ``2-class`` file is a subset), deduplicated by NFC
text. The pool is split 70/15/15, stratified by sentiment, seed 42, with near-duplicate
clusters kept inside a single split.

Outputs:
  data/external/arabizi_lebanese.jsonl          3,196 rows with ``split`` assigned
  data/external/arabizi_lebanese.manifest.json  input hashes, dedupe/conflict audit, split audit
  data/external/arabizi_near_duplicates.csv     raw-text near-duplicate audit (local only)

Usage:
  PYTHONPATH=src python scripts/import_arabizi.py \
      --input data/raw/kaggle_arabizi --output data/external
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch.data import digest, read_lines, save_json, write_lines  # noqa: E402
from codeswitch.text import nfc, tokenize  # noqa: E402

FILES = ("unbalanced-sentiment-arabizi-ds.csv", "3-class-sentiment-arabizi-ds.csv")
LABELS = {
    "Positive": "POS", "Negative": "NEG", "Neutral": "NEU",
    "positive": "POS", "negative": "NEG", "neutral": "NEU",
}
DATASET = "mariajmraidy/datasets-for-sentiment-analysis-of-arabizi"
PAPER = ("Raïdy & Harmanani (2023), A Deep Learning Approach for Sentiment and Emotional "
         "Analysis of Lebanese Arabizi Twitter Data, ITNG 2023")
LICENSE = "CC0"
THRESHOLD = 0.90
SEED = 42


def clean(text: str) -> str:
    return nfc(text.lstrip("\ufeff").strip())


def load_pool(input_dir: Path) -> tuple[dict[str, dict], dict]:
    """Union the two usable snapshots, keeping one row per NFC text."""
    pool: dict[str, dict] = {}
    audit = dict(
        files={},
        rows_read={},
        unique_texts=0,
        overlapping_texts=0,
        label_conflicts=[],
        highlight_filled=0,
    )
    for name in FILES:
        path = input_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Copy the Kaggle CSV files into {input_dir} first."
            )
        audit["files"][name] = digest(path)
        read = 0
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                text = clean(row["tweet"])
                if not text:
                    continue
                read += 1
                try:
                    label = LABELS[row["sentiment"].strip()]
                except KeyError as error:
                    raise ValueError(f"Unknown sentiment {row['sentiment']!r} in {name}") from error
                highlight = clean(row.get("highlight", "")) or None
                old = pool.get(text)
                if old is None:
                    pool[text] = dict(text=text, sentiment=label, highlight=highlight,
                                      datasets=[name])
                else:
                    audit["overlapping_texts"] += 1
                    old["datasets"].append(name)
                    if old["sentiment"] != label:
                        audit["label_conflicts"].append(
                            dict(text=text, labels=sorted({old["sentiment"], label}))
                        )
                    if old["highlight"] in (None, "None") and highlight not in (None, "None"):
                        old["highlight"] = highlight
                        audit["highlight_filled"] += 1
        audit["rows_read"][name] = read
    audit["unique_texts"] = len(pool)
    if audit["label_conflicts"]:
        raise ValueError(f"Label conflicts in overlapping Arabizi texts: {audit['label_conflicts'][:3]}")
    return pool, audit


def near_duplicate_groups(rows: list[dict], threshold: float) -> tuple[list[list[int]], list[dict]]:
    """Cluster near-duplicate texts with TF-IDF cosine >= threshold + union-find.

    Only texts with the same sentiment label are linked. Cross-label near-duplicates are
    returned separately so the caller can report them without moving gold labels.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1,
                                 sublinear_tf=True)
    matrix = vectorizer.fit_transform([row["raw_text"] for row in rows])
    similarities = cosine_similarity(matrix)

    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    cross_label: list[dict] = []
    pair_count = 0
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            if similarities[left, right] < threshold:
                continue
            pair_count += 1
            if rows[left]["sentiment"] != rows[right]["sentiment"]:
                cross_label.append(dict(
                    left=rows[left]["id"], right=rows[right]["id"],
                    left_label=rows[left]["sentiment"], right_label=rows[right]["sentiment"],
                    similarity=round(float(similarities[left, right]), 4),
                ))
            else:
                union(left, right)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    clusters = sorted(groups.values(), key=lambda group: min(rows[i]["id"] for i in group))
    return clusters, cross_label + [dict(pair_count=pair_count)]


def group_key(rows: list[dict], group: list[int]) -> str:
    text = "\n".join(sorted(rows[index]["raw_text"] for index in group))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_groups(rows: list[dict], clusters: list[list[int]], seed: int) -> dict[str, list[int]]:
    """Assign whole clusters to train/dev/test with exact per-label 70/15/15 targets."""
    parts: dict[str, list[int]] = {"train": [], "dev": [], "test": []}
    order = ("train", "dev", "test")
    for label in ("POS", "NEU", "NEG"):
        groups = [group for group in clusters if rows[group[0]]["sentiment"] == label]
        total = sum(len(group) for group in groups)
        n_train = round(total * 0.70)
        rest = total - n_train
        n_dev = rest // 2
        targets = {"train": n_train, "dev": n_dev, "test": rest - n_dev}
        remaining = dict(targets)
        # Large groups first; deterministic tie-break by content hash.
        groups.sort(key=lambda group: (-len(group), group_key(rows, group)))
        for group in groups:
            choices = [(remaining[name], name) for name in order if remaining[name] >= len(group)]
            if not choices:
                raise ValueError(
                    f"Cannot place Arabizi cluster of size {len(group)} into {remaining}"
                )
            # Put the group in the split with the most room that can still hold it.
            _, name = max(choices, key=lambda item: (item[0], -order.index(item[1])))
            parts[name].extend(group)
            remaining[name] -= len(group)
        if any(remaining.values()):
            raise ValueError(f"Arabizi split targets not met for {label}: {remaining} vs {targets}")
    # Stable row order inside each split.
    for name, indexes in parts.items():
        parts[name] = sorted(indexes, key=lambda index: rows[index]["id"])
    return parts


def build(input_dir: Path, output_dir: Path, seed: int, threshold: float) -> dict:
    pool, audit = load_pool(input_dir)
    rows = []
    for text, item in sorted(pool.items()):
        identifier = "arabizi:" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        rows.append(dict(
            id=identifier,
            group_id=identifier,  # replaced with the cluster id below
            source="arabizi_le",
            split=None,
            raw_text=text,
            offset_origin="original",
            sentiment=item["sentiment"],
            highlight=item["highlight"],
            dialect="lebanese",
            datasets=item["datasets"],
            tokens=tokenize(text),
        ))
    if not rows:
        raise ValueError("The Arabizi pool is empty")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Arabizi id collision")

    clusters, cluster_audit = near_duplicate_groups(rows, threshold)
    for group in clusters:
        group_id = "arabizi:group:" + group_key(rows, group)[:16]
        for index in group:
            rows[index]["group_id"] = group_id

    parts = split_groups(rows, clusters, seed)
    for split, indexes in parts.items():
        for index in indexes:
            rows[index]["split"] = split

    for row in rows:
        if row["split"] is None:
            raise ValueError(f"Unassigned row {row['id']}")
        if any(row["raw_text"][token["start"]:token["end"]] != token["surface"]
               for token in row["tokens"]):
            raise ValueError(f"Offset mismatch in {row['id']}")
        if any(token["lid"] is not None for token in row["tokens"]):
            raise ValueError(f"Arabizi row {row['id']} must not carry LID labels")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_lines(output_dir / "arabizi_lebanese.jsonl", sorted(rows, key=lambda row: row["id"]))

    # Near-duplicate audit (raw text; local only).
    cluster_lookup = {}
    cluster_size = {}
    for group in clusters:
        key = group_key(rows, group)[:16]
        for index in group:
            cluster_lookup[rows[index]["id"]] = key
        cluster_size[key] = len(group)
    with (output_dir / "arabizi_near_duplicates.csv").open("w", encoding="utf-8-sig",
                                                           newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", "id", "sentiment", "text"])
        writer.writeheader()
        for row in sorted(rows, key=lambda row: (cluster_lookup[row["id"]], row["id"])):
            key = cluster_lookup[row["id"]]
            if cluster_size[key] > 1:
                writer.writerow(dict(group=key, id=row["id"],
                                     sentiment=row["sentiment"], text=row["raw_text"]))

    split_counts = {split: dict(Counter(row["sentiment"] for row in rows if row["split"] == split))
                    for split in ("train", "dev", "test")}
    split_tokens = {split: sum(len(row["tokens"]) for row in rows if row["split"] == split)
                    for split in ("train", "dev", "test")}
    cluster_sizes = Counter(len(group) for group in clusters)
    manifest = dict(
        source=DATASET,
        paper=PAPER,
        license=LICENSE,
        seed=seed,
        near_duplicate_threshold=threshold,
        files=audit.pop("files"),
        audit=audit,
        near_duplicates=dict(
            pairs=next((item["pair_count"] for item in cluster_audit if "pair_count" in item), 0),
            cross_label=[item for item in cluster_audit if "pair_count" not in item],
            clusters=len(clusters),
            non_singleton_clusters=sum(1 for group in clusters if len(group) > 1),
            rows_in_non_singleton_clusters=sum(len(group) for group in clusters if len(group) > 1),
            cluster_sizes={str(size): count for size, count in sorted(cluster_sizes.items())},
        ),
        counts={split: len([row for row in rows if row["split"] == split])
                for split in ("train", "dev", "test")},
        labels=split_counts,
        tokens=split_tokens,
        split_hashes={"arabizi_lebanese.jsonl": digest(output_dir / "arabizi_lebanese.jsonl")},
        notes=[
            "Union of unbalanced + 3-class; the 2-class file is a subset and is not used.",
            "The 2-class CSV is still hashed below for provenance.",
            "Near-duplicate clusters never cross splits; cross-label near-duplicates are reported.",
            "Rows carry sentenceless tokenization: each row is one tweet and has no LID labels.",
        ],
        extra_file_hashes={name: digest(input_dir / name)
                           for name in ("2-class-sentiment-arabizi-ds.csv",)
                           if (input_dir / name).exists()},
    )
    save_json(output_dir / "arabizi_lebanese.manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/kaggle_arabizi")
    parser.add_argument("--output", type=Path, default=ROOT / "data/external")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()
    manifest = build(args.input, args.output, args.seed, args.threshold)
    print(json_summary(manifest))


def json_summary(manifest: dict) -> str:
    import json
    return json.dumps(dict(
        counts=manifest["counts"],
        labels=manifest["labels"],
        tokens=manifest["tokens"],
        near_duplicates=manifest["near_duplicates"],
        audit=manifest["audit"],
    ), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
