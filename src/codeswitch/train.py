"""Manual experiment entrypoint with deterministic task batches and resumable state."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .data import digest, read_lines, save_json, write_lines
from .encoding import REVISION, collate, encode_post, load_tokenizer, vocabularies
from .metrics import evaluate_lid, evaluate_normalization, evaluate_sentiment
from .models import AnalyzerModel
from .text import IGNORE, LID, SENTIMENT, view

TASKS = ("lid", "sentiment")

def code_hash():
    files = sorted(Path(__file__).parent.glob("*.py"))
    content = "".join(f"{p.name}:{digest(p)}\n" for p in files)
    return hashlib.sha256(content.encode()).hexdigest()

def tasks_for(spec):
    return TASKS if spec["task"] == "joint" else (spec["task"],)

def labeled(row, task):
    if task == "lid":
        return any(t["lid"] in LID for t in row["tokens"])
    return row["sentiment"] in SENTIMENT

def setup_rows(data, spec, tokenizer, vocab, lexicon, limit_posts=None):
    raw = read_lines(data)
    result = {}
    for task in tasks_for(spec):
        rows = [r for r in raw if labeled(r, task)]
        if limit_posts:
            strata = defaultdict(list)
            for row in rows:
                key = (row["source"], row["sentiment"]) if task == "sentiment" else (
                    row["source"], tuple(sorted({t["lid"] for t in row["tokens"] if t["lid"]})))
                strata[key].append(row)
            rng = random.Random(42)
            for part in strata.values():
                rng.shuffle(part)
            rows = []
            while strata and len(rows) < limit_posts:
                for key in sorted(strata, key=str):
                    rows.append(strata[key].pop())
                    if not strata[key]:
                        del strata[key]
                    if len(rows) == limit_posts:
                        break
        if not rows:
            raise ValueError(f"Missing {task} supervision in {data.name}")
        result[task] = [encode_post(r, lexicon, spec["normalized"], vocab, tokenizer) for r in rows]
    return result

def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

def supervised_loss(model, batch, task, reduction="mean"):
    logits = model(batch, task)
    target = batch[task]
    return F.cross_entropy(logits.flatten(0, -2), target.flatten(), ignore_index=IGNORE, reduction=reduction), logits

def epoch_batches(rows, size, epoch, task, seed):
    indexes = list(range(len(rows)))
    random.Random(seed + epoch * 17 + TASKS.index(task)).shuffle(indexes)
    return [[rows[i] for i in indexes[start:start + size]] for start in range(0, len(rows), size)]

def task_step(model, task, examples, micro, pad, device, weight):
    labels = sum(sum(x != IGNORE for x in e["labels"]) if task == "lid" else 1 for e in examples)
    total = 0.0
    for start in range(0, len(examples), micro):
        b = to_device(collate(examples[start:start + micro], pad), device)
        loss, _ = supervised_loss(model, b, task, reduction="sum")
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        (loss * (weight / labels)).backward()
        total += float(loss.detach())
    return total, labels

@torch.inference_mode()
def predict(model, spec, prepared, pad, device, batch_size=8):
    model.eval()
    metrics, outputs, losses = {}, {}, {}
    for task in tasks_for(spec):
        examples = prepared[task]
        rows = []
        loss_sum, count = 0., 0
        for start in range(0, len(examples), batch_size):
            group = examples[start:start + batch_size]
            batch = to_device(collate(group, pad), device)
            loss, logits = supervised_loss(model, batch, task, reduction="sum")
            loss_sum += float(loss)
            count += int(batch[task].ne(IGNORE).sum())
            guess = logits.argmax(-1).cpu().tolist()
            chunk = [dict(e["row"]) for e in group]
            if task == "lid":
                for row in chunk:
                    row["lid_predictions"] = [None] * len(row["tokens"])
                for window, position, owner, word in batch["word_positions"]:
                    chunk[owner]["lid_predictions"][word] = LID[guess[window][position]]
            else:
                for row, label in zip(chunk, guess, strict=True):
                    row["sentiment_prediction"] = SENTIMENT[label]
            rows.extend(chunk)
        metrics[task] = evaluate_lid(rows) if task == "lid" else evaluate_sentiment(rows)
        outputs[task] = rows
        losses[task] = loss_sum / count
    return metrics, outputs, losses

def atomic_checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)

def save_memorization_check(model, spec, train_rows, pad, device, args):
    scores, predictions, losses = predict(model, spec, train_rows, pad, device, args.micro)
    save_json(args.output / "memorization.json", dict(split="train_subset", loss=losses, metrics=scores))
    for task, rows in predictions.items():
        write_lines(args.output / f"memorization_{task}.jsonl", rows)
    print(json.dumps({"train_subset_macro_f1": {task: scores[task]["all"]["macro_f1"] for task in scores}}))

def validate_split(data, names):
    hashes = json.loads((data / "manifest.json").read_text())["split_hashes"]
    for name in names:
        if digest(data / name) != hashes[name]:
            raise ValueError(f"Frozen file changed: {name}")

def run(args):
    names = ("train.jsonl", "dev.jsonl", "lexicon.json")
    validate_split(args.data, names)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Enable the Kaggle GPU accelerator.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    spec = dict(architecture=args.architecture, task=args.task, normalized=args.view == "normalized",
                characters=args.characters, revision=REVISION, seed=args.seed, learning_rate=args.lr,
                epochs=args.epochs, patience=args.patience, micro=args.micro, batch=args.batch,
                limit_posts=args.limit_posts, paired=args.paired or args.task == "joint",
                memorization_check=getattr(args, "memorization_check", False),
                split_manifest_sha256=digest(args.data / "manifest.json"), code_sha256=code_hash())
    if args.characters and args.architecture != "scratch":
        raise ValueError("The character ablation uses the scratch encoder")
    lexicon = json.loads((args.data / "lexicon.json").read_text())
    if spec["normalized"] and not lexicon:
        raise ValueError("Normalized experiments require the team training lexicon.")
    vocab = None
    tokenizer = None
    if args.architecture == "xlmr":
        tokenizer = load_tokenizer(args.tokenizer)
        spec["tokenizer_sha256"] = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    else:
        vocab = vocabularies(read_lines(args.data / "train.jsonl"), lexicon, spec["normalized"])
    pad = tokenizer.pad_token_id if tokenizer else 0
    train_rows = setup_rows(args.data / "train.jsonl", spec, tokenizer, vocab, lexicon, args.limit_posts)
    dev_rows = setup_rows(args.data / "dev.jsonl", spec, tokenizer, vocab, lexicon)
    targets = tasks_for(spec)
    counts = {task: len(train_rows[task]) for task in targets}
    if spec["paired"] and len(targets) == 1:
        other = next(t for t in TASKS if t != targets[0])
        counts[other] = len(setup_rows(args.data / "train.jsonl", dict(spec, task=other),
                                     tokenizer, vocab, lexicon, args.limit_posts)[other])
    steps = max(math.ceil(v / args.batch) for v in counts.values())
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    if latest.exists() and not args.resume:
        raise ValueError("Run already exists. Use --resume or choose a new output directory.")
    previous = torch.load(latest, map_location="cpu", weights_only=True) if args.resume else None
    if previous and previous["spec"] != spec:
        raise ValueError("Resume settings, seed or dataset differ")
    if tokenizer:
        tokenizer.save_pretrained(args.output / "tokenizer")
    else:
        save_json(args.output / "tokenizer.json", vocab)
    model = AnalyzerModel(spec, vocab, xlmr_config=previous["xlmr_config"] if previous else None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    config = model.encoder.base.config.to_dict() if tokenizer else None
    history, best, bad = [], -1., 0
    if previous:
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        history, best, bad = previous["history"], previous["best"], previous["bad"]
        torch.set_rng_state(previous["cpu_rng"])
        if device.type == "cuda" and previous["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
    if len(history) >= args.epochs or bad >= args.patience:
        if spec["memorization_check"]:
            save_memorization_check(model, spec, train_rows, pad, device, args)
        print("This run already reached its planned stopping condition.")
        return
    for epoch in range(len(history), args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        streams = {t: epoch_batches(train_rows[t], args.batch, epoch, t, args.seed) for t in targets}
        sums, supports, exposures = defaultdict(float), defaultdict(int), defaultdict(int)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            for task, batches in streams.items():
                batch = batches[step % len(batches)]
                loss, count = task_step(model, task, batch, args.micro, pad, device, 1 / len(targets))
                sums[task] += loss
                supports[task] += count
                exposures[task] += len(batch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        metrics, outputs, dev_loss = predict(model, spec, dev_rows, pad, device, args.micro)
        metric = sum(m["all"]["macro_f1"] for m in metrics.values()) / len(targets)
        improved = metric > best
        best, bad = (metric, 0) if improved else (best, bad + 1)
        record = dict(epoch=epoch + 1, train_loss={t: sums[t] / supports[t] for t in targets},
                      dev_loss=dev_loss, dev_f1={t: metrics[t]["all"]["macro_f1"] for t in targets},
                      macro_f1=metric, examples_seen=dict(exposures), optimizer_updates=steps,
                      elapsed_seconds=time.perf_counter() - started,
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      peak_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        history.append(record)
        shared = dict(spec=spec, vocab=vocab, lexicon=lexicon, xlmr_config=config, model=model.state_dict(),
                      history=history, best=best, bad=bad)
        if improved:
            atomic_checkpoint(args.output / "best.pt", shared)
            save_json(args.output / "best_dev_metrics.json", metrics)
            for task, rows in outputs.items():
                write_lines(args.output / f"best_dev_{task}.jsonl", rows)
        atomic_checkpoint(latest, dict(shared, optimizer=optimizer.state_dict(), cpu_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None))
        save_json(args.output / "history.json", history)
        save_json(args.output / "config.json", spec)
        print(json.dumps(record), flush=True)
        if bad >= args.patience:
            break
    if spec["memorization_check"]:
        save_memorization_check(model, spec, train_rows, pad, device, args)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", choices=["scratch", "bilstm", "xlmr"], required=True)
    p.add_argument("--task", choices=["lid", "sentiment", "joint"], required=True)
    p.add_argument("--view", choices=["raw", "normalized"], default="raw")
    p.add_argument("--characters", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--data", type=Path, default=Path("data/prepared_final_aug"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--limit-posts", type=int)
    p.add_argument("--memorization-check", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch, args.micro) < 1:
        p.error("Batch sizes, epoch cap and patience must be positive.")
    if args.memorization_check and not 16 <= (args.limit_posts or 0) <= 32:
        p.error("Select 16–32 posts per task for the memorization check.")
    run(args)

if __name__ == "__main__":
    main()
