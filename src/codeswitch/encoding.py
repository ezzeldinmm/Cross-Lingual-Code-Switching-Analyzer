"""Convert common annotated words to aligned model windows."""
from collections import Counter

import torch

from .text import IGNORE, LID, SENTIMENT, view

MODEL_ID = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
# Fixed table capacity in both conditions, so the scratch model has identical parameters
# whether it is trained on EESA only or on EESA + Arabizi (see PLAN.md §7.7).
WORD_CAPACITY = 40_002   # 40,000 realized words + <PAD>, <UNK>
CHAR_CAPACITY = 2_050    # 2,048 realized characters + <PAD>, <UNK>


def _table(counts, capacity: int) -> dict[str, int]:
    if capacity < 2:
        raise ValueError("Vocabulary capacity must leave room for <PAD> and <UNK>")
    ordered = ["<PAD>", "<UNK>"] + sorted(
        counts, key=lambda value: (-counts[value], value)
    )[:capacity - 2]
    # Unused rows keep the embedding size fixed across conditions; they are never emitted
    # by the tokenizer, so they receive no gradient and stay at their initial values.
    ordered.extend(f"<UNUSED_{index}>" for index in range(len(ordered), capacity))
    return {value: index for index, value in enumerate(ordered)}


def vocabularies(posts, lexicon, normalized, word_capacity=WORD_CAPACITY,
                 char_capacity=CHAR_CAPACITY):
    word_counts, char_counts = Counter(), Counter()
    for row in posts:
        if row["split"] != "train":
            raise ValueError("Vocabulary expects the training split only")
        words = view(row["tokens"], lexicon, normalized)
        word_counts.update(words)
        char_counts.update(c for word in words for c in word)
    return {
        "word": _table(word_counts, word_capacity),
        "char": _table(char_counts, char_capacity),
    }

def load_tokenizer(local=None):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(local or MODEL_ID), use_fast=True,
                      **({"local_files_only": True} if local else {"revision": REVISION}))
    if not tokenizer.is_fast:
        raise ValueError("Word alignment requires the fast XLM-R tokenizer")
    return tokenizer

def encode_post(row, lexicon, normalized, vocab=None, tokenizer=None, limit=128):
    words = view(row["tokens"], lexicon, normalized)
    if not words:
        raise ValueError("Enter text with at least one token.")
    windows = []
    labels = [LID.index(t["lid"]) if t["lid"] in LID else IGNORE for t in row["tokens"]]
    if tokenizer:
        out = tokenizer(words, is_split_into_words=True, add_special_tokens=False,
                        return_attention_mask=False, verbose=False)
        pieces = [[] for _ in words]
        for token, index in zip(out["input_ids"], out.word_ids(), strict=True):
            pieces[index].append(token)
        max_content = limit - 2
        buffer, position = [], []
        def flush():
            indexes = [-1, *position, -1]
            windows.append(([tokenizer.bos_token_id, *buffer, tokenizer.eos_token_id], indexes, None))
        for index, ids in enumerate(pieces):
            # Preserve a single stable position for pathological words.
            ids = ids if 0 < len(ids) <= max_content else [tokenizer.unk_token_id]
            if len(buffer) + len(ids) > max_content:
                flush()
                buffer, position = [], []
            buffer.extend(ids)
            position.extend([index, *([-1] * (len(ids) - 1))])
        flush()
    else:
        for start in range(0, len(words), limit):
            block = words[start:start + limit]
            ids = [vocab["word"].get(word, 1) for word in block]
            chars = [[vocab["char"].get(c, 1) for c in word[:32]] or [1] for word in block]
            windows.append((ids, list(range(start, start + len(block))), chars))
    return dict(windows=windows, labels=labels, sentiment=SENTIMENT.index(row["sentiment"])
                if row.get("sentiment") in SENTIMENT else IGNORE, row=row)

def collate(examples, pad):
    windows = [(i, w) for i, ex in enumerate(examples) for w in ex["windows"]]
    size = max(len(w[0]) for _, w in windows)
    shape = (len(windows), size)
    ids = torch.full(shape, pad, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    lid = torch.full(shape, IGNORE, dtype=torch.long)
    owners = torch.tensor([i for i, _ in windows])
    chars = torch.zeros((*shape, 32), dtype=torch.long) if windows[0][1][2] is not None else None
    word_positions = []
    for j, (owner, (pieces, positions, char_ids)) in enumerate(windows):
        ids[j, :len(pieces)] = torch.tensor(pieces)
        mask[j, :len(pieces)] = True
        for k, pos in enumerate(positions):
            if pos >= 0:
                lid[j, k] = examples[owner]["labels"][pos]
                word_positions.append((j, k, owner, pos))
        if chars is not None:
            for k, word in enumerate(char_ids):
                chars[j, k, :len(word)] = torch.tensor(word)
    assert len(word_positions) == sum(len(e["labels"]) for e in examples)
    return dict(ids=ids, mask=mask, lid=lid, owners=owners, chars=chars,
                sentiment=torch.tensor([ex["sentiment"] for ex in examples]),
                word_positions=word_positions, examples=examples)
