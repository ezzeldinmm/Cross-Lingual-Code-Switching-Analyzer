"""Provisional analysis of the planned core and augmented splits.

This script measures the data *before* `build_final.py` / `import_arabizi.py` exist, so the
numbers are provisional. It applies the split rules from PLAN.md:

- LID rows come from `data/source_splits` (Haifa + Sabty, official splits).
- EESA train loses the 6 near-duplicate rows, then a stratified 10 % internal dev is carved.
- EESA official dev becomes the sentiment test.
- Lebanese Arabizi is the union of the unbalanced + 3-class files, deduped, split 70/15/15
  stratified with seed 42.

The final frozen manifest is the authority once the builders run.

Usage: PYTHONPATH=src python scripts/analyze_planned.py
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch.text import LID, SENTIMENT, nfc, script, tokenize, view  # noqa: E402

OUT = ROOT / "reports/data_analysis/planned"
OUT.mkdir(parents=True, exist_ok=True)
KAGGLE = Path("/private/var/folders/cd/3xpyfs1d6jl7v6p3sgpxb7440000gn/T/opencode/kaggle_arabizi/files")
LEXICON = json.loads((ROOT / "data/prepared_franco750/lexicon.json").read_text())

NEAR_DUPS = {f"eesa-train-{n}" for n in (1402, 1586, 1622, 1684, 2211, 2440)}
LABELS = {"positive": "POS", "negative": "NEG", "neutral": "NEU",
          "Positive": "POS", "Negative": "NEG", "Neutral": "NEU"}
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")
DIACRITICS = re.compile("[\u064B-\u0652]")
TATWEEL = "\u0640"
DIRECTION = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
ELONGATION = re.compile(r"(.)\1{2,}")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def make_row(rid: str, source: str, split: str, text: str, sentiment: str | None,
             highlight: str | None = None) -> dict:
    tokens = tokenize(nfc(text))
    return dict(id=rid, source=source, split=split, text=nfc(text), sentiment=sentiment,
                highlight=highlight, tokens=tokens)


def load_arabizi() -> dict[str, dict]:
    """Union the two files, dedupe by NFC text, keep the first non-None highlight."""
    pool: dict[str, dict] = {}
    for filename in ("unbalanced-sentiment-arabizi-ds.csv", "3-class-sentiment-arabizi-ds.csv"):
        path = KAGGLE / filename
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                text = nfc(row["tweet"].lstrip("\ufeff").strip())
                if not text:
                    continue
                label = LABELS[row["sentiment"].strip()]
                old = pool.get(text)
                if old is None:
                    pool[text] = dict(text=text, sentiment=label,
                                      highlight=row["highlight"].strip() or None)
                elif old["highlight"] in (None, "None") and row["highlight"].strip() not in ("", "None"):
                    old["highlight"] = row["highlight"].strip()
    return pool


def stratified_dev(rows: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["sentiment"]].append(row)
    rng = random.Random(seed)
    dev: list[dict] = []
    for label in sorted(by_label):
        part = sorted(by_label[label], key=lambda r: r["id"])
        rng.shuffle(part)
        n_dev = round(len(part) * fraction)
        dev.extend(part[:n_dev])
    dev_ids = {row["id"] for row in dev}
    return [row for row in rows if row["id"] not in dev_ids], dev


def split_arabizi(pool: dict[str, dict]) -> dict[str, list[dict]]:
    rows = [dict(id="arabizi:" + str(index), source="arabizi_le", text=item["text"],
                 sentiment=item["sentiment"], highlight=item["highlight"], tokens=tokenize(item["text"]))
            for index, item in enumerate(sorted(pool.values(), key=lambda x: x["text"]))]
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["sentiment"]].append(row)
    rng = random.Random(42)
    parts: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for label in sorted(by_label):
        part = sorted(by_label[label], key=lambda r: r["id"])
        rng.shuffle(part)
        n_train = round(len(part) * 0.7)
        rest = part[n_train:]
        n_dev = len(rest) // 2
        parts["train"] += part[:n_train]
        parts["dev"] += rest[:n_dev]
        parts["test"] += rest[n_dev:]
    for split in parts:
        for row in parts[split]:
            row["split"] = split
    return parts


def quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    def pick(p: float) -> float:
        return float(ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))])
    return {"min": float(ordered[0]), "p50": pick(.50), "p90": pick(.90),
            "p95": pick(.95), "p99": pick(.99), "max": float(ordered[-1])}


def text_of(row: dict) -> str:
    return row.get("text") or row.get("raw_text") or ""


def token_stats(rows: list[dict], lexicon: dict) -> dict:
    tokens = [token for row in rows for token in row["tokens"]]
    surfaces = [token["surface"] for token in tokens]
    normalized = [value for row in rows for value in view(row["tokens"], lexicon, True)]
    changed = sum(1 for token, value in zip(tokens, normalized) if value != nfc(token["surface"]))
    changed_posts = sum(1 for row in rows
                        if any(value != nfc(token["surface"])
                               for token, value in zip(row["tokens"], view(row["tokens"], lexicon, True))))
    switches = Counter()
    for row in rows:
        word_lang = [token for token in row["tokens"] if token["lid"] in ("AR", "EN")]
        for left, right in zip(word_lang, word_lang[1:]):
            if left["lid"] != right["lid"]:
                switches["between" if left["sentence_id"] != right["sentence_id"] else "within"] += 1
        if word_lang:
            switches["posts_with_AR_and_EN"] += len({token["lid"] for token in word_lang}) == 2
    return dict(
        posts=len(rows),
        tokens=len(tokens),
        types=len({nfc(surface).casefold() for surface in surfaces}),
        lid={label: sum(1 for token in tokens if token["lid"] == label) for label in LID},
        unlabeled=sum(1 for token in tokens if token["lid"] is None),
        sentiment={label: sum(1 for row in rows if row["sentiment"] == label) for label in SENTIMENT},
        scripts=dict(Counter(token["script"] for token in tokens)),
        token_lengths=quantiles([len(row["tokens"]) for row in rows]),
        char_lengths=quantiles([len(text_of(row)) for row in rows]),
        switches=dict(switches),
        changed_tokens=changed,
        changed_posts=changed_posts,
        emoji_posts=sum(1 for row in rows if EMOJI.search(text_of(row))),
        diacritic_posts=sum(1 for row in rows if DIACRITICS.search(text_of(row))),
        tatweel_posts=sum(1 for row in rows if TATWEEL in text_of(row)),
        elongation_posts=sum(1 for row in rows if ELONGATION.search(text_of(row))),
        direction_posts=sum(1 for row in rows if DIRECTION.search(text_of(row))),
    )


def oov(rows: list[dict], vocab: set[str], lexicon: dict) -> dict:
    tokens = [token for row in rows for token in row["tokens"]]
    values = [value for row in rows for value in view(row["tokens"], lexicon, True)]
    missing = sum(1 for value in values if value.casefold() not in vocab)
    return dict(tokens=len(tokens), oov=missing, rate=round(missing / max(1, len(tokens)), 4))


def main() -> None:
    lexicon = LEXICON
    # LID rows (official splits).
    lid = {split: [row for row in read_jsonl(ROOT / f"data/source_splits/{split}.jsonl")
                   if row["source"] in ("haifa", "sabty")]
           for split in ("train", "dev", "test")}

    # EESA: drop near-dups, carve internal dev, official dev becomes test.
    eesa_train_all = [row for row in read_jsonl(ROOT / "data/eesa/train.jsonl")
                      if row["id"] not in NEAR_DUPS]
    eesa_train = [make_row(row["id"], "eesa", "train", row["text"], LABELS[row["sentiment"]])
                  for row in eesa_train_all]
    eesa_train, eesa_dev = stratified_dev(eesa_train, 0.10, 42)
    for row in eesa_dev:
        row["split"] = "dev"
    eesa_test = [make_row(row["id"], "eesa", "test", row["text"], LABELS[row["sentiment"]])
                 for row in read_jsonl(ROOT / "data/eesa/dev.jsonl")]

    # Arabizi.
    pool = load_arabizi()
    arabizi = split_arabizi(pool)

    # Conditions.
    conditions = {
        "core": {
            "train": lid["train"] + eesa_train,
            "dev": lid["dev"] + eesa_dev + arabizi["dev"],
            "test": lid["test"] + eesa_test + arabizi["test"],
        },
        "aug": {
            "train": lid["train"] + eesa_train + arabizi["train"],
            "dev": lid["dev"] + eesa_dev + arabizi["dev"],
            "test": lid["test"] + eesa_test + arabizi["test"],
        },
    }

    report: dict = {"provisional": True, "arabizi_highlights": dict(Counter(
        row["highlight"] for row in arabizi["train"] + arabizi["dev"] + arabizi["test"]))}
    report["arabizi_split"] = {
        split: token_stats(rows, lexicon) for split, rows in arabizi.items()
    }
    report["conditions"] = {}
    for name, splits in conditions.items():
        report["conditions"][name] = {}
        train_vocab = {value.casefold() for row in splits["train"]
                       for value in view(row["tokens"], lexicon, True)}
        for split, rows in splits.items():
            per_source = {}
            for source in sorted({row["source"] for row in rows}):
                part = [row for row in rows if row["source"] == source]
                per_source[source] = token_stats(part, lexicon)
                if split != "train":
                    per_source[source]["oov"] = oov(part, train_vocab, lexicon)
            combined = token_stats(rows, lexicon)
            if split != "train":
                combined["oov"] = oov(rows, train_vocab, lexicon)
            combined["sources"] = per_source
            report["conditions"][name][split] = combined
        report["conditions"][name]["train"]["vocab_size"] = len(train_vocab)

    # Frequency lists and vocabulary sizes for model sizing.
    train_rows = conditions["aug"]["train"]
    by_script: dict[str, Counter] = defaultdict(Counter)
    char_counts: Counter = Counter()
    for row in train_rows:
        for token in row["tokens"]:
            by_script[token["script"]][nfc(token["surface"]).casefold()] += 1
            char_counts.update(nfc(token["surface"]).casefold())
    report["vocab"] = {
        "core_words": report["conditions"]["core"]["train"]["vocab_size"],
        "aug_words": report["conditions"]["aug"]["train"]["vocab_size"],
        "chars": len(char_counts),
        "top_by_script": {kind: counts.most_common(20) for kind, counts in by_script.items()},
    }

    (OUT / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    # Flat CSVs for the report.
    with (OUT / "sources.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "split", "source", "posts", "tokens", "types",
                         "ar", "en", "ne", "other", "unlabeled", "pos", "neg", "neu",
                         "changed_tokens", "changed_posts", "oov", "oov_rate"])
        for name, splits in report["conditions"].items():
            for split, data in splits.items():
                for source, stats in data["sources"].items():
                    lid_counts = stats["lid"]
                    sent = stats["sentiment"]
                    extra = stats.get("oov", {})
                    writer.writerow([name, split, source, stats["posts"], stats["tokens"],
                                     stats["types"], lid_counts["AR"], lid_counts["EN"],
                                     lid_counts["NE"], lid_counts["OTHER"], stats["unlabeled"],
                                     sent["POS"], sent["NEG"], sent["NEU"],
                                     stats["changed_tokens"], stats["changed_posts"],
                                     extra.get("oov", ""), extra.get("rate", "")])
    with (OUT / "lengths.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "split", "source", "min", "p50", "p90", "p95", "p99", "max"])
        for name, splits in report["conditions"].items():
            for split, data in splits.items():
                for source, stats in data["sources"].items():
                    q = stats["token_lengths"]
                    writer.writerow([name, split, source, q["min"], q["p50"], q["p90"],
                                     q["p95"], q["p99"], q["max"]])
    with (OUT / "arabizi_highlights.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["highlight", "posts"])
        for highlight, count in Counter(report["arabizi_highlights"]).most_common():
            writer.writerow([highlight, count])

    print(json.dumps({
        "arabizi_split": {split: {"posts": data["posts"], "tokens": data["tokens"],
                                  "sentiment": data["sentiment"]}
                          for split, data in report["arabizi_split"].items()},
        "conditions": {name: {split: {"posts": data["posts"], "tokens": data["tokens"],
                                      "sentiment": data["sentiment"],
                                      "lid": data["lid"], "oov": data.get("oov")}
                              for split, data in splits.items()}
                       for name, splits in report["conditions"].items()},
        "vocab": {"core_words": report["vocab"]["core_words"],
                  "aug_words": report["vocab"]["aug_words"],
                  "chars": report["vocab"]["chars"]},
        "highlights": Counter(report["arabizi_highlights"]).most_common(12),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
