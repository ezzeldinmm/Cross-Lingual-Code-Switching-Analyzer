"""Prepare Option 1 train/dev splits and a normalization dictionary from Excel."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import re

from openpyxl import load_workbook

from codeswitch.data import digest, read_lines, save_json, write_lines
from codeswitch.text import nfc, script, tokenize, view


def key(text):
    return " ".join(nfc(text).casefold().split())


def workbook_entries(path):
    workbook = load_workbook(path, read_only=True)
    try:
        sheet = workbook["إدخال الكلمات"]
        for index, row in enumerate(
                sheet.iter_rows(min_row=8, min_col=2, max_col=5, values_only=True), 8):
            if not any(value is not None for value in row):
                continue
            if not all(isinstance(value, str) and value.strip() for value in row):
                raise ValueError(f"Expected four text fields in workbook row {index}")
            surface, normalized, meaning, example = (nfc(value.strip()) for value in row)
            yield dict(row=index, surface=surface, normalized=normalized, meaning=meaning,
                       example=example)
    finally:
        workbook.close()


def prepare(workbook, lid_directory, eesa_directory, output):
    paths = {}
    splits = {}
    for split in ("dev", "train"):
        lid_path = lid_directory / f"{split}.jsonl"
        eesa_path = eesa_directory / f"{split}.jsonl"
        paths[f"lid_{split}"] = lid_path
        paths[f"eesa_{split}"] = eesa_path
        lid = [row for row in read_lines(lid_path) if row["source"] in {"haifa", "sabty"}]
        eesa = []
        for row in read_lines(eesa_path):
            raw = row["text"]
            sentiment = {"positive": "POS", "negative": "NEG", "neutral": "NEU"}[row["sentiment"]]
            eesa.append(dict(id=row["id"], source="eesa", split=split, raw_text=raw,
                             group_id=row["id"], dialect="egyptian", sentiment=sentiment,
                             tokens=tokenize(raw), offset_origin="original"))
        splits[split] = lid + eesa

    dev_text = {key(row["raw_text"]) for row in splits["dev"]}
    before = len(splits["train"])
    train = [row for row in splits["train"] if key(row["raw_text"]) not in dev_text]
    splits["train"] = train

    protected = {key(token["surface"]) for row in train for token in row["tokens"]
                 if token["lid"] in {"EN", "NE"}}
    # Common English readings that may be underrepresented in the labeled train split.
    protected.update("are arm ash bad bar base bat bowl bus can car cash cool date day far fat for had hat in is law man me men met net no on or pan pay red sat set so soon ten to was way we win yes".split())

    entries = list(workbook_entries(workbook))
    candidates = []
    lexicon = {}
    reasons = Counter()
    for entry in entries:
        surface = key(entry["surface"])
        normalized = entry["normalized"]
        if not (re.fullmatch(r"[a-z0-9]+", surface) and script(normalized) == "arabic"):
            continue
        text_tokens = tokenize(normalized)
        if len(text_tokens) != 1 or text_tokens[0]["surface"] != normalized:
            reason = "target_not_one_token"
        elif surface in protected:
            reason = "english_or_name_collision"
        elif len(surface) <= 2:
            reason = "short_ambiguous_key"
        else:
            if surface in lexicon:
                raise ValueError(f"Repeated dictionary key on row {entry['row']}")
            lexicon[surface] = normalized
            reason = "included"
        reasons[reason] += 1
        candidates.append(dict(entry, decision=reason, provenance="assistant_authored"))

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        assert len({row["id"] for row in rows}) == len(rows)
        for row in rows:
            assert all(row["raw_text"][token["start"]:token["end"]] == token["surface"]
                       for token in row["tokens"])
        write_lines(output / f"{split}.jsonl", rows)
    save_json(output / "lexicon.json", dict(sorted(lexicon.items())))
    write_lines(output / "franco_candidates.jsonl", candidates)
    with (output / "franco_pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["surface", "normalized", "meaning", "example",
                                                    "decision", "provenance", "row"])
        writer.writeheader()
        writer.writerows(candidates)
    # These mappings support normalization. Human corpus labels supervise the two heads.
    normalization_pairs = [dict(id=f"lexicon-{entry['row']}", input=key(entry["surface"]),
                                target=entry["normalized"], meaning=entry["meaning"],
                                provenance=entry["provenance"])
                           for entry in candidates if entry["decision"] == "included"]
    write_lines(output / "normalization_train.jsonl", normalization_pairs)
    counts = {split: dict(Counter(r["source"] for r in rows)) for split, rows in splits.items()}
    coverage = {}
    for split, rows in splits.items():
        by_source = Counter()
        for row in rows:
            raw = view(row["tokens"], {}, False)
            normalized = view(row["tokens"], lexicon, True)
            by_source[row["source"]] += sum(a != b for a, b in zip(raw, normalized, strict=True))
        coverage[split] = dict(by_source)
    manifest = dict(
        input_hashes={"workbook": digest(workbook), **{k: digest(v) for k, v in paths.items()}},
        split_hashes={name: digest(output / name)
                      for name in ("train.jsonl", "dev.jsonl", "lexicon.json")},
        team_gold_posts=0,
        counts=counts, dropped_cross_split_train=before - len(train),
        workbook_entries=len(entries), franco_candidates=len(candidates),
        normalization_decisions=dict(reasons), changed_token_occurrences=coverage,
        provenance="Assistant-authored dictionary. Independent candidate mapping, not gold annotations.",
    )
    save_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    defaults = dict(workbook=root / "data/lexicon/Option1_Words.xlsx",
                    lid=root / "data/source_splits", eesa=root / "data/eesa",
                    output=root / "data/prepared_franco750")
    for name, default in defaults.items():
        parser.add_argument("--" + name, type=Path, default=default)
    args = parser.parse_args()
    prepare(args.workbook, args.lid, args.eesa, args.output)


if __name__ == "__main__":
    main()
