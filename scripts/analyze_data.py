"""Analyze train/dev data and dictionary, preserving frozen training inputs."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import regex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from codeswitch.data import read_lines, save_json
from codeswitch.text import script, view, nfc

OUT = ROOT / "reports/data_analysis"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/prepared_franco750"
rows = {s: read_lines(DATA / f"{s}.jsonl") for s in ("train", "dev")}
lexicon = json.loads((DATA / "lexicon.json").read_text())
reference = {s: [r for r in read_lines(ROOT / f"data/source_splits/{s}.jsonl")
                 if r["source"] == "astd"] for s in rows}
source_names = {"0": "Arabizi", "1": "English", "2": "French", "3": "Arabic",
                "4": "Shared", "5": "Other"}
stats = {}
flags = []
vocab = {}
token_rows = []
lengths_for_plot = {}
all_changes = []
fr_counts = {}
def canonical(text):
    return " ".join(nfc(text).casefold().split())
def quantiles(values):
    return {k: float(v) for k,v in zip(("min", "p50", "p90", "p95", "p99", "max"),
                                     np.percentile(values, [0,50,90,95,99,100]))}
def output_csv(name, records, fields=None):
    if not records and not fields:
        return
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)

for split in rows:
    combined = rows[split] + reference[split]
    for source in ("haifa", "sabty", "eesa", "astd"):
        part = [r for r in combined if r["source"] == source]
        tokens = [t for r in part for t in r["tokens"]]
        surfaces = [t["surface"] for t in tokens]
        counts = Counter(canonical(x) for x in surfaces)
        vocab[split,source] = counts
        label_counts = Counter(t["lid"] or "UNLABELED" for t in tokens)
        scripts = Counter(t["script"] for t in tokens)
        original = Counter(source_names.get(str(t.get("source_lid")), str(t.get("source_lid")))
                           for t in tokens) if source == "haifa" else Counter(t.get("source_lid") for t in tokens)
        lengths = [len(r["tokens"]) for r in part]
        lengths_for_plot[split,source] = lengths
        patterns = Counter()
        switch = Counter()
        changed = Counter()
        noise = Counter()
        french_words = Counter()
        lexical_lid = defaultdict(Counter)
        for row in part:
            ts = row["tokens"]
            word_lang = [t for t in ts if t["lid"] in ("AR","EN")]
            switches = 0
            for a,b in zip(word_lang,word_lang[1:]):
                if a["lid"] != b["lid"]:
                    switch["between_sentences" if a["sentence_id"] != b["sentence_id"] else "within_sentence"] += 1
                    switches += 1
            if word_lang:
                switch["posts_with_AR_and_EN"] += len({t["lid"] for t in word_lang}) == 2
            for t in ts:
                if t["lid"]:
                    lexical_lid[canonical(t["surface"])][t["lid"]] += 1
                if source == "haifa" and t.get("source_lid") == "2":
                    french_words[t["surface"]] += 1
            patterns["posts_both_scripts"] += any(t["script"] == "arabic" for t in ts) and any(t["script"] == "latin" for t in ts)
            patterns["posts_latin_only_letters"] += any(t["script"] == "latin" for t in ts) and not any(t["script"] in ("arabic","mixed") for t in ts)
            original_values = view(ts,lexicon,False)
            normalized_values = view(ts,lexicon,True)
            local_changes = 0
            for token,before,after in zip(ts,original_values,normalized_values):
                if before != after:
                    changed[token["lid"] or "UNLABELED"] += 1
                    local_changes += 1
                    all_changes.append(dict(split=split,source=source,id=row["id"],surface=before,
                                            normalized=after,lid=token["lid"],source_lid=token.get("source_lid"),
                                            context=row["raw_text"]))
            changed["posts_changed"] += bool(local_changes)
            checks = {
                "empty_text": not row["raw_text"].strip(),
                "url": bool(regex.search(r"https?://|www\.", row["raw_text"])),
                "mention": bool(regex.search(r"(?<!\w)@\w+", row["raw_text"])),
                "hashtag": bool(regex.search(r"(?<!\w)#\w+", row["raw_text"])),
                "emoji": bool(regex.search(r"\p{Extended_Pictographic}", row["raw_text"])),
                "elongated_3plus": bool(regex.search(r"(\p{L})\1{2,}",row["raw_text"])),
                "arabic_diacritics": bool(regex.search(r"[\u064b-\u065f\u0670]",row["raw_text"])),
                "tatweel": "\u0640" in row["raw_text"],
                "replacement_character": "\ufffd" in row["raw_text"],
                "html_entity": bool(regex.search(r"&(?:amp|quot|lt|gt|#\d+);",row["raw_text"])),
                "direction_controls": bool(regex.search(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]",row["raw_text"])),
                "beyond_128_tokens":len(ts)>128,
                "invalid_offset":any(row["raw_text"][t["start"]:t["end"]] != t["surface"] for t in ts)
            }
            for issue,present in checks.items():
                if present:
                    noise[issue] += 1
                    flags.append(dict(split=split,source=source,id=row["id"],issue=issue))
        frequencies = Counter(canonical(r["raw_text"]) for r in part)
        ambiguous = {word:dict(c) for word,c in lexical_lid.items() if len(c)>1}
        item = dict(posts=len(part), tokens=len(tokens), vocabulary=len(counts),
            labels=dict(label_counts),scripts=dict(scripts),original_labels=dict(original),
            sentiment=dict(Counter(r["sentiment"] for r in part if r["sentiment"])),
            token_lengths=quantiles(lengths), character_lengths=quantiles([len(r["raw_text"]) for r in part]),
            token_character_lengths=quantiles([len(s) for s in surfaces]),
            over_32char_tokens=sum(len(s)>32 for s in surfaces),
            duplicate_posts=sum(v-1 for v in frequencies.values()),
            repeated_texts=sum(v>1 for v in frequencies.values()),
            exact_shared_group_ids=len({r['group_id'] for r in part}),
            patterns=dict(patterns),switches=dict(switch),normalization=dict(changed),
            flags=dict(noise),top_tokens=counts.most_common(20),
            singletons=sum(v==1 for v in counts.values()),ambiguous_forms=ambiguous,
            dialect_labels=dict(Counter(r["dialect"] for r in part)))
        if source == "haifa":
            item["french_top_tokens"]=french_words.most_common(15)
            fr_counts[split] = sum(french_words.values())
        stats[split+"_"+source]=item
        for (lid, sc), ct in Counter((t["lid"] or "UNLABELED", t["script"]) for t in tokens).items():
            token_rows.append(dict(split=split,source=source,lid=lid,script=sc,tokens=ct))

cross = {}
for source in ("haifa","sabty","eesa","astd"):
    train = [r for r in rows["train"] + reference["train"] if r["source"]==source]
    dev = [r for r in rows["dev"] + reference["dev"] if r["source"]==source]
    train_keys={canonical(r["raw_text"]) for r in train}
    train_groups={r["group_id"] for r in train}
    unseen=sum(c for word,c in vocab["dev",source].items() if word not in vocab["train",source])
    cross[source]=dict(shared_texts=sum(canonical(r["raw_text"]) in train_keys for r in dev),
                       shared_groups=len(train_groups & {r["group_id"] for r in dev}),
                       unseen_dev_tokens=unseen, unseen_dev_token_fraction=unseen/sum(vocab["dev",source].values()))

near=[]
# Character n-grams detect copied/edited comments across train/dev for review.
for source in ("haifa","sabty","eesa"):
    train=[r for r in rows["train"] if r["source"]==source and len(r["tokens"])>=8]
    dev=[r for r in rows["dev"] if r["source"]==source and len(r["tokens"])>=8]
    def grams(text):
        text = canonical(text)
        return {text[i:i+5] for i in range(max(0,len(text)-4))}
    train_grams = [grams(r["raw_text"]) for r in train]
    inverted = defaultdict(set)
    for index, values in enumerate(train_grams):
        for value in values:
            inverted[value].add(index)
    for row in dev:
        values = grams(row["raw_text"])
        matches = Counter(index for value in values for index in inverted.get(value, ()))
        for index, overlap in matches.items():
            score = overlap / (len(values) + len(train_grams[index]) - overlap)
            if score >= .8:
                near.append(dict(source=source,train_id=train[index]["id"],dev_id=row["id"],
                                 similarity=round(score,5),train_text=train[index]["raw_text"],
                                 dev_text=row["raw_text"]))
candidates=read_lines(DATA/"franco_candidates.jsonl")
lex_report=dict(entries=len(candidates),included=len(lexicon),
    decisions=dict(Counter(r["decision"] for r in candidates)),
    included_with_digit=sum(bool(regex.search(r"\d",k)) for k in lexicon),
    key_lengths=quantiles([len(k) for k in lexicon]),
    multiple_keys_same_output={k:v for k,v in
        ((target,[s for s,t in lexicon.items() if t==target]) for target in set(lexicon.values())) if len(v)>1},
    all_changes=len(all_changes),known_non_AR_changes=[r for r in all_changes if r['lid'] and r['lid']!='AR'],
    examples_without_exact_token=sum(not regex.search(r"(?<!\w)"+regex.escape(r["surface"])+r"(?!\w)",r["example"],regex.I) for r in candidates))
save_json(OUT/"analysis.json",dict(sources=stats,cross_split=cross,lexicon=lex_report,
                                 french_tokens=fr_counts,near_duplicates=len(near)))
output_csv("source_counts.csv",[dict(source=k,posts=v['posts'],tokens=v['tokens'],vocabulary=v['vocabulary'],
    p50=v['token_lengths']['p50'],p95=v['token_lengths']['p95'],maximum=v['token_lengths']['max']) for k,v in stats.items()])
output_csv("token_scripts.csv",token_rows)
output_csv("quality_flags.csv",flags)
output_csv("normalization_changes.csv",all_changes)
output_csv("near_duplicate_candidates.csv",near,["source","train_id","dev_id","similarity","train_text","dev_text"])
save_json(OUT/"input_hashes.json",{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [DATA/'train.jsonl',DATA/'dev.jsonl',DATA/'lexicon.json',DATA/'franco_candidates.jsonl',
              ROOT/'data/source_splits/train.jsonl',ROOT/'data/source_splits/dev.jsonl']})

plt.rcParams.update({"font.size":10})
fig,ax=plt.subplots(2,2,figsize=(13,9),layout="constrained")
sources=["haifa","sabty","eesa","astd"]
x=np.arange(4)
for split,offset in [('train',-.18),('dev',.18)]:
 ax[0,0].bar(x+offset,[stats[split+'_'+s]['posts'] for s in sources],.36,label=split)
ax[0,0].set_xticks(x,sources);ax[0,0].set_title('Posts by source');ax[0,0].legend()
for s in sources:
 a=np.array(lengths_for_plot['train',s])
 ax[0,1].plot(np.sort(a),np.arange(1,len(a)+1)/len(a),label=s)
ax[0,1].set_xlim(0,150);ax[0,1].set_xlabel('Original tokens per post');ax[0,1].set_title('Training length cumulative distribution');ax[0,1].legend()
base=np.zeros(3)
for label in ['AR','EN','NE','OTHER','UNLABELED']:
 vals=np.array([stats['train_'+s]['labels'].get(label,0) for s in sources[:3]])
 ax[1,0].bar(sources[:3],vals,bottom=base,label=label);base+=vals
ax[1,0].set_title('Training token labels');ax[1,0].legend()
for i,s in enumerate(['eesa','astd']):
 ax[1,1].bar(np.arange(3)+(i-.5)*.36,[stats['train_'+s]['sentiment'].get(k,0) for k in ['POS','NEU','NEG']],.36,label=s)
ax[1,1].set_xticks(np.arange(3),['POS','NEU','NEG']);ax[1,1].set_title('Training sentiment labels');ax[1,1].legend()
fig.savefig(OUT/'dataset_overview.png',dpi=160)
plt.close(fig)
print('Saved',OUT)
for k,v in stats.items():
 print(k,v['posts'],v['tokens'],v['token_lengths'],v['duplicate_posts'],v['normalization'])
print('cross',cross,'French',fr_counts,'near',len(near),'wrong LID changes',len(lex_report['known_non_AR_changes']))
