"""Read original corpus formats and freeze a common post-level split."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

from .text import LID, SENTIMENT, make_lexicon, nfc, script, tokenize

SOURCES = {
    "sabty": ("https://github.com/CSabty/Arabic-English-Intra-Word-Code-Switching-Corpus.git", "ed202b5f1a903943450e20f02aa17c20c6b286e9"),
    "haifa": ("https://github.com/HaifaCLG/Arabizi.git", "0448c3f0ac0410a877bf829685f1db1972d1cbf4"),
    "astd": ("https://github.com/mahmoudnabil/ASTD.git", "0eac69a559bbc38a2cf06266411fa8bf47eed042"),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, rev) in SOURCES.items():
        target = raw / name
        if not (target / ".git").exists():
            subprocess.run(["git", "init", str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "fetch", "--depth=1", url, rev], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"], check=True)
        check_revision(target, rev)

def check_revision(path, revision):
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError(f"Unexpected revision for {path.name}: {actual}")

def from_words(source, identifier, words, group=None):
    tokens = []
    offset = 0
    for surface, label, original, sentence in words:
        tokens.append(dict(surface=surface, start=offset, end=offset + len(surface), sentence_id=sentence,
                           script=script(surface), lid=label, source_lid=original,
                           intra_word=("AR" in original.split() and "EN" in original.split())))
        offset += len(surface) + 1
    return dict(id=f"{source}:{identifier}", source=source, group_id=group or f"{source}:{identifier}",
                raw_text=" ".join(t["surface"] for t in tokens), offset_origin="reconstructed",
                sentiment=None, tokens=tokens, dialect="unknown")

def import_sabty(path, audit):
    rows = []
    original = {"AR": "AR", "EN": "EN", "NE.AR": "NE", "NE.EN": "NE", "OTHER": "OTHER",
                "AMBIG": "OTHER", "LANG3": "OTHER"}
    for index, paragraph in enumerate(re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig"))):
        words = []
        if not paragraph.strip():
            continue
        for line in paragraph.splitlines():
            parts = line.split("\t")
            if len(parts) != 3 or not parts[0].strip():
                audit["sabty_malformed_token"] += 1
                continue
            surface, _, tag = parts
            if tag not in original and not set(tag.split()) <= {"AR", "EN", "OTHER"}:
                raise ValueError(f"Unknown Sabty label {tag}")
            words.append((surface, original.get(tag, "OTHER"), tag, 0))
        if words:
            rows.append(from_words("sabty", index, words))
    return rows

def import_haifa(path, audit):
    labels = {"0": "AR", "1": "EN", "2": "OTHER", "3": "AR", "4": "OTHER", "5": "OTHER"}
    groups = defaultdict(list)
    authors = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = f"{row['source']}:{row['sen_id']}"
            if not row["token"].strip() or not row["sen_id"] or not row["sen_num"].isdigit():
                audit["haifa_malformed_token"] += 1
                continue
            groups[key].append((row["token"], labels[row["categ"]], row["categ"], int(row["sen_num"])))
            if row["user_name"].strip():
                authors[key] = hashlib.sha256(f"{row['source']}:{row['user_name']}".encode()).hexdigest()[:20]
    return [from_words("haifa", key, sorted(words, key=lambda w: w[3]),
                       f"haifa:author:{authors[key]}" if key in authors else None) for key, words in groups.items()]

def import_astd(directory, audit):
    lines = (directory / "Tweets.txt").read_text(encoding="utf-8-sig").strip("\n").split("\n")
    rows = []
    seen = set()
    for split, name in (("train", "train"), ("dev", "validation"), ("test", "test")):
        path = directory / f"4class-unbalanced-{name}.txt"
        for idx in map(int, path.read_text().split()):
            if idx in seen or not 0 <= idx < len(lines):
                raise ValueError(f"Invalid ASTD official index {idx}")
            seen.add(idx)
            text, _, label = lines[idx].rpartition("\t")
            if label == "NEUTRAL":
                audit["astd_source_mixed_NEUTRAL_excluded"] += 1
                continue
            if not text.strip():
                audit["astd_malformed"] += 1
                continue
            rating = {"OBJ": "NEU", "POS": "POS", "NEG": "NEG"}[label]
            rows.append(dict(id=f"astd:{idx}", group_id=f"astd:{idx}", source="astd", split=split,
                             raw_text=text, offset_origin="source", sentiment=rating,
                             source_sentiment=label, tokens=tokenize(text), dialect="unknown"))
    return rows

def exact_key(text):
    return " ".join(nfc(text).casefold().split())

def link_and_split(rows, audit):
    parent = {}
    def root(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def link(a, b):
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    # Inverted trigram index generates review candidates. Keep short posts exact only.
    exact = {}
    index = defaultdict(list)
    shingles = []
    duplicate_links = []
    for i, row in enumerate(rows):
        group = row["group_id"]
        key = exact_key(row["raw_text"])
        if key in exact:
            j = exact[key]
            link(group, rows[j]["group_id"])
            duplicate_links.append((rows[j]["id"], row["id"], "exact"))
        else:
            exact[key] = i
        words = [nfc(t["surface"]).casefold() for t in row["tokens"] if any(c.isalnum() for c in t["surface"])]
        tri = set(zip(words, words[1:], words[2:])) if len(words) >= 6 else set()
        candidates = {j for k in tri for j in index[k]}
        for j in sorted(candidates):
            other = shingles[j]
            if root(group) != root(rows[j]["group_id"]) and len(tri & other) / len(tri | other) >= .85:
                link(group, rows[j]["group_id"])
                duplicate_links.append((rows[j]["id"], row["id"], "trigram_jaccard>=.85"))
        for k in tri:
            index[k].append(i)
        shingles.append(tri)

    groups = defaultdict(list)
    for row in rows:
        row["group_id"] = root(row["group_id"])
        groups[row["group_id"]].append(row)
    rank = {"train": 0, "dev": 1, "test": 2}
    drafts = defaultdict(list)
    kept = []
    for key, part in sorted(groups.items()):
        anchors = {r["split"] for r in part if r.get("split")}
        if anchors:
            chosen = max(anchors, key=rank.get)
            for row in part:
                if row.get("split") and row["split"] != chosen:
                    audit[f"{row['source']}_removed_to_preserve_official_or_team_split"] += 1
                else:
                    row["split"] = chosen
                    kept.append(row)
        else:
            drafts[part[0]["source"]].append(part)
    for source, parts in drafts.items():
        random.Random(42).shuffle(parts)
        goal = sum(map(len, parts))
        seen = 0
        for part in parts:
            fraction = (seen + len(part) / 2) / goal
            split = "train" if fraction < .8 else "dev" if fraction < .9 else "test"
            for row in part:
                row["split"] = split
            kept.extend(part)
            seen += len(part)
    result = {}
    conflicted = set()
    for row in sorted(kept, key=lambda x: x["id"]):
        task = "sentiment" if row["source"] == "astd" else row["source"]
        key = (task, exact_key(row["raw_text"]))
        if key in result:
            audit[f"{row['source']}_duplicates_removed"] += 1
            previous = result[key]
            if (row["sentiment"], [t["lid"] for t in row["tokens"]]) != (
                previous["sentiment"], [t["lid"] for t in previous["tokens"]]
            ):
                conflicted.add(key)
                audit[f"{row['source']}_conflict_pairs_quarantined"] += 1
        else:
            result[key] = row
    return [v for k, v in result.items() if k not in conflicted], duplicate_links

def summarize(rows):
    totals = {}
    for source in sorted({r["source"] for r in rows}):
        totals[source] = {}
        for split in ("train", "dev", "test"):
            part = [r for r in rows if (r["source"], r["split"]) == (source, split)]
            totals[source][split] = dict(posts=len(part),
                tokens=sum(len(r["tokens"]) for r in part),
                lid=dict(Counter(t["lid"] for r in part for t in r["tokens"] if t["lid"])),
                sentiment=dict(Counter(r["sentiment"] for r in part if r["sentiment"])),
                scripts=dict(Counter(t["script"] for r in part for t in r["tokens"])),
                lengths=[len(r["tokens"]) for r in part],
                switch_counts=dict(Counter(
                    "between" if a["sentence_id"] != b["sentence_id"] else "within"
                    for r in part
                    for seq in [[t for t in r["tokens"] if t["lid"] in ("AR", "EN")]]
                    for a, b in zip(seq, seq[1:]) if a["lid"] != b["lid"])))
    return totals

def prepare(raw, out, team=None):
    audit = Counter()
    for source, (_, revision) in SOURCES.items():
        check_revision(raw / source, revision)
    inputs = {
        "sabty": raw / "sabty" / "AR-EN Intra-word CS Corpus.txt",
        "haifa": raw / "haifa" / "words_annotated.csv",
        "astd": raw / "astd" / "data",
    }
    all_rows = import_sabty(inputs["sabty"], audit) + import_haifa(inputs["haifa"], audit) + import_astd(inputs["astd"], audit)
    if team:
        team_rows = read_lines(team)
        for row in team_rows:
            if row["source"] != "team" or row["split"] not in ("train", "dev", "test"):
                raise ValueError("Team rows need assigned splits")
        all_rows.extend(team_rows)
    rows, links = link_and_split(all_rows, audit)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for token in row["tokens"]:
            if row["raw_text"][token["start"]:token["end"]] != token["surface"]:
                raise ValueError(f"Offset mismatch in {row['id']}")
    for split in ("train", "dev", "test"):
        write_lines(out / f"{split}.jsonl", [r for r in rows if r["split"] == split])
    save_json(out / "lexicon.json", make_lexicon(rows))
    team_count = sum(r["source"] == "team" for r in rows)
    file_hashes = {f"{s}.jsonl": digest(out / f"{s}.jsonl") for s in ("train", "dev", "test")}
    file_hashes["lexicon.json"] = digest(out / "lexicon.json")
    manifest = dict(seed=42, team_gold_posts=team_count, source_manifest={
        s: {"url": url, "revision": revision} for s, (url, revision) in SOURCES.items()},
        raw_hashes={p.name: digest(p) for p in [inputs["sabty"], inputs["haifa"],
                   *sorted(inputs["astd"].glob("4class-unbalanced-*.txt")), inputs["astd"] / "Tweets.txt"]},
        input_team_sha256=digest(team) if team else None, split_hashes=file_hashes,
        audit=dict(audit), duplicate_links=len(links), counts=summarize(rows))
    save_json(out / "manifest.json", manifest)
    write_lines(out / "duplicate_links.jsonl", [dict(left=a, right=b, reason=c) for a, b, c in links])
    print(json.dumps({s: {k: v["posts"] for k, v in a.items()} for s, a in manifest["counts"].items()}))
    return manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--team", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.raw)
    prepare(args.raw, args.output, args.team)

if __name__ == "__main__":
    main()
