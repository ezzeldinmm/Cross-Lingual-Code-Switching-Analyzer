"""Generate the first-milestone plots and scientific result artifacts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import read_lines, save_json
from .encoding import encode_post, load_tokenizer, vocabularies
from .text import SEED_EXAMPLE, tokenize

def plot_data(data, out):
    counts = json.loads((data / "manifest.json").read_text())["counts"]
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, key, title in zip(axes.flat[:4], ("lid", "sentiment", "scripts", "switch_counts"),
                             ("LID labels", "Sentiment labels", "Token scripts", "Gold switch locations")):
        merged = {}
        for source, splits in counts.items():
            merged[source] = Counter()
            for row in splits.values():
                merged[source].update(row[key])
        cats = sorted({c for counts in merged.values() for c in counts})
        if cats:
            base = [0] * len(cats)
            for source, values in merged.items():
                height = [values[c] for c in cats]
                if any(height):
                    ax.bar(cats, height, bottom=base, label=source)
                    base = [a + b for a, b in zip(base, height)]
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=20)
    ax = axes.flat[4]
    for source, splits in counts.items():
        lengths = [n for row in splits.values() for n in row["lengths"]]
        ax.hist(lengths, bins=35, histtype="step", label=source, log=True)
    ax.set(title="Post length by source", xlabel="Original tokens", ylabel="Count (log scale)")
    ax.legend(fontsize=8)
    ax = axes.flat[5]
    sources = sorted(counts)
    bottom = [0] * len(sources)
    for split in ("train", "dev", "test"):
        y = [counts[s][split]["posts"] for s in sources]
        ax.bar(sources, y, bottom=bottom, label=split)
        bottom = [a + b for a, b in zip(bottom, y)]
    ax.set_title("Posts per frozen split")
    ax.legend(fontsize=8)
    fig.savefig(out / "data_audit.png", dpi=160)
    plt.close(fig)

def tokenizer_trace(data, out, tokenizer_path=None):
    out.mkdir(parents=True, exist_ok=True)
    train = read_lines(data / "train.jsonl")
    word_vocab = vocabularies(train, {}, False)
    tokenizer = load_tokenizer(tokenizer_path)
    text = SEED_EXAMPLE + " | 3ayez 7aga موفي"
    row = dict(raw_text=text, tokens=tokenize(text), sentiment=None)
    scratch = encode_post(row, {}, False, vocab=word_vocab)
    words = [r["surface"] for r in row["tokens"]]
    actual = tokenizer(words, is_split_into_words=True)
    totals = Counter()
    piece_totals = Counter()
    for start in range(0, len(train), 64):
        batch = train[start:start + 64]
        encoded = tokenizer([[t["surface"] for t in r["tokens"]] for r in batch],
                            is_split_into_words=True, add_special_tokens=False, verbose=False)
        for index, row in enumerate(batch):
            for token in row["tokens"]:
                totals[token["script"]] += 1
            for word in encoded.word_ids(batch_index=index):
                piece_totals[row["tokens"][word]["script"]] += 1
    trace = dict(text=text, original_words=words, scratch_ids=scratch["windows"][0][0],
        xlmr_pieces=[dict(piece=piece, token_id=id, original_word=i) for piece, id, i in
                      zip(actual.tokens(), actual["input_ids"], actual.word_ids(), strict=True)],
        xlmr_train_subwords_per_word_by_script={
            key: {"words": n, "pieces": piece_totals[key], "mean": piece_totals[key] / n}
            for key, n in sorted(totals.items())})
    save_json(out / "tokenizer_trace.json", trace)
    return trace

def plot_results(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for path in sorted(runs.rglob("history.json")):
        history = json.loads(path.read_text())
        if not history:
            continue
        destination = out / path.parent.name
        destination.mkdir(exist_ok=True)
        fig, ax = plt.subplots(layout="constrained")
        for task in history[0]["train_loss"]:
            for key in ("train_loss", "dev_loss"):
                ax.plot([v["epoch"] for v in history], [v[key][task] for v in history], marker="o", label=f"{task} {key}")
        ax.set(xlabel="Epoch", ylabel="Cross-entropy", title=path.parent.name)
        ax.legend()
        fig.savefig(destination / "loss.png", dpi=155)
        plt.close(fig)
    for path in sorted(runs.rglob("metrics.json")):
        result = json.loads(path.read_text())
        if "metrics" not in result:
            continue
        run = path.parent.parent
        meta = run / "history.json"
        history = json.loads(meta.read_text()) if meta.exists() else []
        destination = out / (run.name + "_" + result["split"])
        destination.mkdir(exist_ok=True)
        for task, subsets in result["metrics"].items():
            subset_rows = []
            for subset, metric in subsets.items():
                subset_rows.append(dict(subset=subset, count=metric["count"], macro_f1=metric["macro_f1"],
                                        per_class=metric["per_class"]))
                if subset not in ("all", "source/team", "source/astd"):
                    continue
                fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
                ax.imshow(metric["confusion"], cmap="Blues")
                labels = metric["labels"]
                ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
                       yticklabels=labels, xlabel="Predicted", ylabel="Gold", title=f"{task} / {subset}")
                highest = max(map(max, metric["confusion"]))
                for i, values in enumerate(metric["confusion"]):
                    for j, v in enumerate(values):
                        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > highest / 2 else "black")
                fig.savefig(destination / f"{task}_{subset.replace('/', '_')}.png", dpi=155)
                plt.close(fig)
            save_json(destination / f"{task}_slices.json", subset_rows)
            prediction_path = path.parent / f"{task}_predictions.jsonl"
            examples = {"correct": [], "incorrect": []}
            if prediction_path.exists():
                for row in read_lines(prediction_path):
                    if task == "lid":
                        judged = [(t["surface"], t["lid"], p) for t, p in zip(row["tokens"], row["lid_predictions"], strict=True)
                                  if t["lid"] is not None]
                        correct = bool(judged) and all(g == p for _, g, p in judged)
                        detail = judged
                    else:
                        correct = row["sentiment"] == row["sentiment_prediction"]
                        detail = [row["sentiment"], row["sentiment_prediction"]]
                    bucket = "correct" if correct else "incorrect"
                    if len(examples[bucket]) < 5:
                        examples[bucket].append(dict(id=row["id"], source=row["source"], text=row["raw_text"], detail=detail))
            save_json(destination / f"{task}_examples.json", examples)
            table.append(dict(run=run.name, task=task, split=result["split"], spec=result["spec"],
                              overall=subsets.get("all"), team=subsets.get("source/team"),
                              normalization=result["normalization"], runtime_seconds=sum(r["elapsed_seconds"] for r in history),
                              gpu=history[-1]["gpu"] if history else None,
                              peak_memory_bytes=max((r["peak_memory_bytes"] or 0 for r in history), default=0)))
    save_json(out / "model_comparison.json", table)
    columns = ["run", "task", "split", "architecture", "normalized", "characters",
               "overall_macro_f1", "team_macro_f1", "runtime_seconds", "gpu", "peak_memory_bytes"]
    with (out / "model_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in table:
            writer.writerow({k: row[k] for k in ("run", "task", "split", "runtime_seconds", "gpu", "peak_memory_bytes")} |
                {k: row["spec"].get(k) for k in ("architecture", "normalized", "characters")} |
                {f"{key}_macro_f1": (row[key] or {}).get("macro_f1") for key in ("overall", "team")})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/prepared_final_aug"))
    p.add_argument("--output", type=Path, default=Path("reports/generated"))
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--runs", type=Path)
    args = p.parse_args()
    plot_data(args.data, args.output)
    if args.trace:
        tokenizer_trace(args.data, args.output, args.tokenizer)
    if args.runs:
        plot_results(args.runs, args.output)

if __name__ == "__main__":
    main()
