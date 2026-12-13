"""Score frozen checkpoints and provide the notebook demo entrypoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import digest, read_lines, save_json, write_lines
from .encoding import collate, encode_post, load_tokenizer
from .metrics import evaluate_normalization
from .models import AnalyzerModel
from .text import LID, SENTIMENT, render, tokenize, view
from .train import predict, setup_rows, tasks_for, to_device, validate_split

def load_run(path, device, tokenizer_path=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    spec = ckpt["spec"]
    saved = path.parent / "tokenizer"
    tokenizer = load_tokenizer(tokenizer_path or (saved if saved.exists() else None)) if spec["architecture"] == "xlmr" else None
    if tokenizer:
        checksum = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        if checksum != spec["tokenizer_sha256"]:
            raise ValueError("Tokenizer differs from the training run")
    model = AnalyzerModel(spec, ckpt["vocab"], xlmr_config=ckpt["xlmr_config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), spec, ckpt["lexicon"], ckpt["vocab"], tokenizer

@torch.inference_mode()
def analyze(text, checkpoints, device="cpu", tokenizer_path=None):
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Enter a nonempty post.")
    row = dict(raw_text=text, tokens=tokens, sentiment=None)
    outputs = {}
    for checkpoint in checkpoints:
        model, spec, lexicon, vocab, tokenizer = load_run(checkpoint, device, tokenizer_path)
        encoded = encode_post(row, lexicon, spec["normalized"], vocab, tokenizer)
        batch = to_device(collate([encoded], tokenizer.pad_token_id if tokenizer else 0), device)
        display = view(tokens, lexicon, True)
        for task in tasks_for(spec):
            if task in outputs:
                raise ValueError("Choose one checkpoint per task, or one joint checkpoint")
            pred = model(batch, task).argmax(-1).cpu().tolist()
            if task == "lid":
                tagged = [None] * len(tokens)
                for w, p, _, i in batch["word_positions"]:
                    tagged[i] = dict(tokens[i], lid=LID[pred[w][p]], normalized=display[i],
                                     normalization_changed=display[i] != tokens[i]["surface"])
                outputs["lid"] = tagged
                outputs["normalized_text"] = render(text, tokens, display)
            else:
                outputs["sentiment"] = SENTIMENT[pred[0]]
    if not {"lid", "sentiment"} <= outputs.keys():
        raise ValueError("Provide both a LID and sentiment checkpoint, or one joint checkpoint")
    return outputs

def score(checkpoint, data, split, output, device, tokenizer_path=None):
    validate_split(data, (f"{split}.jsonl", "lexicon.json"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if digest(data / "manifest.json") != state["spec"]["split_manifest_sha256"]:
        raise ValueError("Use the frozen dataset that produced this checkpoint")
    if split == "test" and state["spec"]["limit_posts"] is not None:
        raise ValueError("Pilot checkpoints use development data only.")
    del state
    model, spec, lexicon, vocab, tokenizer = load_run(checkpoint, device, tokenizer_path)
    prepared = setup_rows(data / f"{split}.jsonl", spec, tokenizer, vocab, lexicon)
    scores, rows, losses = predict(model, spec, prepared, tokenizer.pad_token_id if tokenizer else 0, device)
    output.mkdir(parents=True, exist_ok=True)
    for task, predictions in rows.items():
        for row in predictions:
            row["normalized_values"] = view(row["tokens"], lexicon, spec["normalized"])
        write_lines(output / f"{task}_predictions.jsonl", predictions)
    gold = [r for r in read_lines(data / f"{split}.jsonl") if r["source"] == "team"]
    for row in gold:
        row["normalized_values"] = view(row["tokens"], lexicon, spec["normalized"])
    result = dict(spec=spec, split=split, loss=losses, metrics=scores, normalization=evaluate_normalization(gold))
    save_json(output / "metrics.json", result)
    print(json.dumps({task: m["all"]["macro_f1"] for task, m in scores.items()}))
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/prepared_final_aug"))
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    score(args.checkpoint, args.data, args.split, args.output, args.device, args.tokenizer)

if __name__ == "__main__":
    main()
