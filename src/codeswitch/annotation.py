"""Prepare blind labeling templates, then validate/adjudicate the team's records."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import random

from .data import exact_key, read_lines, save_json, write_lines
from .text import LID, SENTIMENT, tokenize

def seed_posts(path, out):
    originals = read_lines(path)
    groups = defaultdict(list)
    ids = set()
    texts = set()
    for p in originals:
        if not all(p.get(k) for k in ("id", "text", "source_url", "group_id")):
            raise ValueError("Each collected post needs id, text, source_url and group_id.")
        if p.get("stratum") not in ("arabic_english", "franco_english", "multiple_scripts"):
            raise ValueError("Use a documented sampling stratum.")
        key = exact_key(p["text"])
        if p["id"] in ids or key in texts:
            raise ValueError("Collected posts contain duplicate IDs or text.")
        ids.add(p["id"])
        texts.add(key)
        if not tokenize(p["text"]):
            raise ValueError("Collected post has no tokens.")
        groups[p["group_id"]].append(p)
    rng = random.Random(42)
    ranked = list(sorted(groups.items()))
    rng.shuffle(ranked)
    targets = {"train": .5, "dev": .25, "test": .25}
    counts = Counter()
    strata = Counter(p["stratum"] for p in originals)
    output = []
    for group, posts in ranked:
        local = Counter(p["stratum"] for p in posts)
        split = max(targets, key=lambda s: sum(n * (strata[k] * targets[s] - counts[s, k])
                                              for k, n in local.items()))
        for post in posts:
            counts[split, post["stratum"]] += 1
            output.append(dict(id=f"team:{post['id']}", source="team", source_url=post["source_url"],
                group_id="team:" + hashlib.sha256(group.encode()).hexdigest()[:16], split=split, raw_text=post["text"],
                offset_origin="source", stratum=post["stratum"], sentiment=None, dialect="unknown",
                tokens=[dict(t, gold_normalization=None) for t in tokenize(post["text"])]))
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / "template.jsonl", output)
    print(dict(Counter(p["split"] for p in output)))

def compare(template, first, second, final, out):
    def keyed(path):
        rows = read_lines(path)
        result = {r["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError(f"Duplicate IDs in {path.name}")
        return result
    base, a, b, gold = map(keyed, (template, first, second, final))
    if not base or any(base.keys() != x.keys() for x in (a, b, gold)):
        raise ValueError("All three annotated files must cover the frozen template IDs.")
    disagreement = []
    lid_pairs, sent_pairs = [], []
    normalization_pairs = []
    for key, original in base.items():
        versions = [x[key] for x in (a, b, gold)]
        for row in versions:
            for field in ("id", "source", "source_url", "split", "group_id", "raw_text", "stratum", "offset_origin"):
                if row[field] != original[field]:
                    raise ValueError(f"{key} changed {field}")
            if row["sentiment"] not in (*SENTIMENT, None):
                raise ValueError(f"{key} has invalid sentiment")
            for x, y in zip(original["tokens"], row["tokens"], strict=True):
                if any(x[f] != y[f] for f in ("surface", "start", "end", "script", "sentence_id")) or y["lid"] not in LID:
                    raise ValueError(f"{key} has changed boundaries or a missing word tag")
                forms = y.get("gold_normalization")
                if forms is not None and (not isinstance(forms, list) or not forms or
                       not all(isinstance(v, str) and v.strip() for v in forms)):
                    raise ValueError("Normalization requires a list of nonempty alternative strings or null")
        left, right, resolved = versions
        observations = [("sentiment", left["sentiment"], right["sentiment"], resolved["sentiment"])]
        sent_pairs.append((left["sentiment"], right["sentiment"]))
        for i, (x, y, z) in enumerate(zip(left["tokens"], right["tokens"], resolved["tokens"], strict=True)):
            lid_pairs.append((x["lid"], y["lid"]))
            forms = [tuple(sorted(t.get("gold_normalization") or [])) for t in (x, y, z)]
            normalization_pairs.append(tuple(forms[:2]))
            observations.extend(((f"{i}/lid", x["lid"], y["lid"], z["lid"]), (f"{i}/normalization", *forms)))
            for flag in ("normalization_contextual", "intra_word"):
                observations.append((f"{i}/{flag}", x.get(flag, False), y.get(flag, False), z.get(flag, False)))
        for field, x, y, z in observations:
            if x != y:
                disagreement.append(dict(id=key, field=field, first=x, second=y, adjudicated=z))
    def agreement(pairs):
        n = len(pairs)
        observed = sum(x == y for x, y in pairs) / n
        left, right = (Counter(p[i] for p in pairs) for i in range(2))
        expected = sum(num * right[key] for key, num in left.items()) / (n * n)
        return dict(count=n, observed=observed, kappa=(observed - expected) / (1 - expected) if expected < 1 else None)
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / "gold.jsonl", gold.values())
    write_lines(out / "adjudication_log.jsonl", disagreement)
    save_json(out / "agreement.json", dict(lid=agreement(lid_pairs), sentiment=agreement(sent_pairs),
              normalization=agreement(normalization_pairs), disagreements=len(disagreement),
              split_counts=dict(Counter(x["split"] for x in gold.values()))))

def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    seed = commands.add_parser("template")
    seed.add_argument("posts", type=Path)
    seed.add_argument("output", type=Path)
    merge = commands.add_parser("adjudicate")
    for field in ("template", "first", "second", "final", "output"):
        merge.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "template":
        seed_posts(args.posts, args.output)
    else:
        compare(args.template, args.first, args.second, args.final, args.output)

if __name__ == "__main__":
    main()
