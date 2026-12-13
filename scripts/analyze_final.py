"""Analyze the frozen final splits and write the report's data artifacts.

Reads ``data/prepared_final`` and ``data/prepared_final_aug`` (never the raw corpora), so every
number in the report can be traced to a manifest hash.

Usage:
  PYTHONPATH=src python scripts/analyze_final.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from codeswitch.data import read_lines, save_json  # noqa: E402
from codeswitch.text import LID, SENTIMENT, nfc, view  # noqa: E402

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")
DIACRITICS = re.compile("[\u064B-\u0652]")
TATWEEL = "\u0640"
DIRECTION = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
ELONGATION = re.compile(r"(.)\1{2,}")
SPLITS = ("train", "dev", "test")


def quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def pick(p: float) -> float:
        return float(ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))])

    return {"min": float(ordered[0]), "p50": pick(.50), "p90": pick(.90),
            "p95": pick(.95), "p99": pick(.99), "max": float(ordered[-1])}


def token_stats(rows: list[dict], lexicon: dict) -> dict:
    tokens = [token for row in rows for token in row["tokens"]]
    values = [value for row in rows for value in view(row["tokens"], lexicon, True)]
    changed = sum(1 for token, value in zip(tokens, values, strict=True)
                  if value != nfc(token["surface"]))
    changed_posts = sum(
        1 for row in rows
        if any(value != nfc(token["surface"])
               for token, value in zip(row["tokens"], view(row["tokens"], lexicon, True), strict=True))
    )
    switches = Counter()
    for row in rows:
        word_lang = [token for token in row["tokens"] if token["lid"] in ("AR", "EN")]
        for left, right in zip(word_lang, word_lang[1:]):
            if left["lid"] != right["lid"]:
                switches["between" if left["sentence_id"] != right["sentence_id"] else "within"] += 1
        if word_lang:
            switches["posts_with_AR_and_EN"] += len({token["lid"] for token in word_lang}) == 2
    texts = [row.get("raw_text", "") for row in rows]
    return dict(
        posts=len(rows),
        tokens=len(tokens),
        types=len({nfc(token["surface"]).casefold() for token in tokens}),
        exact_types=len({nfc(token["surface"]) for token in tokens}),
        lid={label: sum(1 for token in tokens if token["lid"] == label) for label in LID},
        unlabeled=sum(1 for token in tokens if token["lid"] is None),
        sentiment={label: sum(1 for row in rows if row["sentiment"] == label)
                   for label in SENTIMENT},
        scripts=dict(Counter(token["script"] for token in tokens)),
        token_lengths=quantiles([len(row["tokens"]) for row in rows]),
        char_lengths=quantiles([len(text) for text in texts]),
        switches=dict(switches),
        changed_tokens=changed,
        changed_posts=changed_posts,
        emoji_posts=sum(1 for text in texts if EMOJI.search(text)),
        diacritic_posts=sum(1 for text in texts if DIACRITICS.search(text)),
        tatweel_posts=sum(1 for text in texts if TATWEEL in text),
        elongation_posts=sum(1 for text in texts if ELONGATION.search(text)),
        direction_posts=sum(1 for text in texts if DIRECTION.search(text)),
    )


def oov(rows: list[dict], vocab: set[str], lexicon: dict) -> dict:
    values = [value for row in rows for value in view(row["tokens"], lexicon, True)]
    missing = sum(1 for value in values if nfc(value) not in vocab)
    return dict(tokens=len(values), oov=missing,
                rate=round(missing / max(1, len(values)), 4))


def condition_report(directory: Path, lexicon: dict) -> tuple[dict, dict[str, list[dict]]]:
    rows = {split: read_lines(directory / f"{split}.jsonl") for split in SPLITS}
    vocab = {nfc(value) for row in rows["train"] for value in view(row["tokens"], lexicon, True)}
    report = {"vocab_size_normalized_exact": len(vocab),
              "vocab_size_normalized_casefold": len({value.casefold() for value in vocab}),
              "char_vocab_size_normalized": len({char for value in vocab for char in value}),
              "splits": {}}
    for split in SPLITS:
        combined = token_stats(rows[split], lexicon)
        if split != "train":
            combined["oov"] = oov(rows[split], vocab, lexicon)
        per_source = {}
        for source in sorted({row["source"] for row in rows[split]}):
            part = [row for row in rows[split] if row["source"] == source]
            per_source[source] = token_stats(part, lexicon)
            if split != "train":
                per_source[source]["oov"] = oov(part, vocab, lexicon)
        combined["sources"] = per_source
        report["splits"][split] = combined
    return report, rows


def arabizi_report(rows: dict[str, list[dict]]) -> dict:
    pool = [row for split in SPLITS for row in rows[split]
            if row["source"] == "arabizi_le"]
    return {
        "pool": token_stats(pool, {}),
        "splits": {split: token_stats([row for row in rows[split]
                                       if row["source"] == "arabizi_le"], {})
                   for split in SPLITS},
        "highlights": dict(Counter(row.get("highlight") or "None" for row in pool)),
    }


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot(report: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    conditions = list(report["conditions"])
    sources = sorted({source for condition in report["conditions"].values()
                      for split in condition["splits"].values()
                      for source in split["sources"]})
    source_palette = dict(zip(sources, plt.cm.tab10.colors))

    ax = axes[0, 0]
    x = range(len(conditions))
    bottom = [0] * len(conditions)
    for source in sources:
        values = [report["conditions"][condition]["splits"]["train"]["sources"]
                  .get(source, {}).get("posts", 0) for condition in conditions]
        ax.bar(x, values, bottom=bottom, label=source, color=source_palette[source])
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_xticks(list(x), conditions)
    ax.set(title="Training posts by source", ylabel="Posts")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for source in sources:
        part = report["conditions"]["augmented"]["splits"]["train"]["sources"].get(source)
        if not part:
            continue
        q = part["token_lengths"]
        ax.plot(["p50", "p90", "p95", "p99", "max"],
                [q["p50"], q["p90"], q["p95"], q["p99"], q["max"]], marker="o", label=source)
    ax.set(title="Training length summary (augmented)", ylabel="Tokens")
    ax.legend(fontsize=7)

    ax = axes[0, 2]
    labels = list(LID)
    width = .8 / len(conditions)
    for index, condition in enumerate(conditions):
        values = [report["conditions"][condition]["splits"]["train"]["lid"][label]
                  for label in labels]
        ax.bar([i + index * width for i in range(len(labels))], values, width, label=condition)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(title="Training LID tokens", ylabel="Tokens")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    labels = list(SENTIMENT)
    for index, condition in enumerate(conditions):
        values = [report["conditions"][condition]["splits"]["train"]["sentiment"][label]
                  for label in labels]
        ax.bar([i + index * width for i in range(len(labels))], values, width, label=condition)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(title="Training sentiment posts", ylabel="Posts")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    scripts = sorted({script for condition in conditions for split in SPLITS
                      for script in report["conditions"][condition]["splits"][split]["scripts"]})
    for index, condition in enumerate(conditions):
        values = [report["conditions"][condition]["splits"]["train"]["scripts"].get(script, 0)
                  for script in scripts]
        ax.bar([i + index * width for i in range(len(scripts))], values, width, label=condition)
    ax.set_xticks(range(len(scripts)), scripts)
    ax.set(title="Training token scripts", ylabel="Tokens")
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    highlights = Counter(report["arabizi"]["highlights"]).most_common(10)
    ax.barh([name for name, _ in highlights], [count for _, count in highlights])
    ax.set(title="Arabizi highlight metadata", xlabel="Posts")
    ax.tick_params(axis="y", labelsize=8)

    fig.savefig(out / "dataset_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=ROOT / "data/prepared_final")
    parser.add_argument("--aug", type=Path, default=ROOT / "data/prepared_final_aug")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/data_analysis/final")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    lexicon = json.loads((args.core / "lexicon.json").read_text())
    core, core_rows = condition_report(args.core, lexicon)
    aug, aug_rows = condition_report(args.aug, lexicon)
    report = dict(
        frozen=True,
        conditions={"core": core, "augmented": aug},
        arabizi=arabizi_report(aug_rows),
        manifests={
            "core": json.loads((args.core / "manifest.json").read_text()),
            "augmented": json.loads((args.aug / "manifest.json").read_text()),
        },
    )
    save_json(args.output / "analysis.json", report)

    rows = []
    for condition, data in report["conditions"].items():
        for split, stats in data["splits"].items():
            for source, part in stats["sources"].items():
                rows.append([condition, split, source, part["posts"], part["tokens"],
                             part["types"], part["lid"]["AR"], part["lid"]["EN"],
                             part["lid"]["NE"], part["lid"]["OTHER"], part["unlabeled"],
                             part["sentiment"]["POS"], part["sentiment"]["NEG"],
                             part["sentiment"]["NEU"], part["changed_tokens"],
                             part["changed_posts"], part.get("oov", {}).get("oov", ""),
                             part.get("oov", {}).get("rate", "")])
    write_csv(args.output / "sources.csv",
              ["condition", "split", "source", "posts", "tokens", "types", "ar", "en", "ne",
               "other", "unlabeled", "pos", "neg", "neu", "changed_tokens", "changed_posts",
               "oov", "oov_rate"], rows)

    rows = []
    for condition, data in report["conditions"].items():
        for split, stats in data["splits"].items():
            for source, part in stats["sources"].items():
                q = part["token_lengths"]
                rows.append([condition, split, source, q["min"], q["p50"], q["p90"],
                             q["p95"], q["p99"], q["max"]])
    write_csv(args.output / "lengths.csv",
              ["condition", "split", "source", "min", "p50", "p90", "p95", "p99", "max"], rows)

    write_csv(args.output / "arabizi_highlights.csv", ["highlight", "posts"],
              [[name, count] for name, count in
               Counter(report["arabizi"]["highlights"]).most_common()])
    plot(report, args.output)

    summary = {}
    for condition, data in report["conditions"].items():
        summary[condition] = {
            "splits": {split: {"posts": stats["posts"], "tokens": stats["tokens"],
                               "vocab": data["vocab_size_normalized_exact"],
                               "sentiment": stats["sentiment"],
                               "oov": stats.get("oov")}
                       for split, stats in data["splits"].items()},
            "vocab": data["vocab_size_normalized_exact"],
            "chars": data["char_vocab_size_normalized"],
        }
    summary["arabizi"] = {split: {"posts": stats["posts"], "tokens": stats["tokens"],
                                  "sentiment": stats["sentiment"]}
                          for split, stats in report["arabizi"]["splits"].items()}
    summary["highlights"] = Counter(report["arabizi"]["highlights"]).most_common()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
