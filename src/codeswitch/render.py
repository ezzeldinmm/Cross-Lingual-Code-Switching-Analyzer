"""Deterministic Arabic / Arabizi / English views built from LID + normalization.

These are post-processing views, not model outputs. The Arabic and Arabizi views are token
aligned with the original post; the English view is a labelled glossary/template and may
reorder or merge words. No translation model is used and no BLEU-style claim is made.

See PLAN.md §18.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
import re

from .text import nfc, script, view

LETTERS = {
    "ا": "a", "أ": "a", "إ": "e", "آ": "a", "ٱ": "a",
    "ب": "b", "ت": "t", "ث": "th", "ج": "g", "ح": "7", "خ": "kh",
    "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "sh",
    "ص": "9", "ض": "d", "ط": "t", "ظ": "z", "ع": "3", "غ": "gh",
    "ف": "f", "ق": "2", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "و": "w", "ي": "y", "ى": "a", "ة": "a", "ء": "2",
    "ئ": "2", "ؤ": "2",
}
DIACRITICS = re.compile("[\u064B-\u0652\u0670]")
TATWEEL = "\u0640"
SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?؟،…])")
SPACE_AFTER_OPEN = re.compile(r"([(\[{])\s+")


@dataclass
class Glossary:
    """Small, reviewed demo glossary. It never changes training data."""

    normalize: dict[str, str] = field(default_factory=dict)
    arabic: dict[str, str] = field(default_factory=dict)
    inverse: dict[str, str] = field(default_factory=dict)
    words: dict[tuple[str, ...], str] = field(default_factory=dict)
    templates: dict[tuple[str, ...], str] = field(default_factory=dict)


def load_glossary(path: str | Path) -> Glossary:
    glossary = Glossary()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            kind = (row.get("kind") or "").strip().lower()
            source = (row.get("source") or "").strip()
            target = (row.get("target") or "").strip()
            if not kind or not source or not target:
                continue
            if kind == "normalize":
                glossary.normalize[source.casefold()] = target
            elif kind == "arabic":
                glossary.arabic[source.casefold()] = target
            elif kind == "inverse":
                glossary.inverse[source] = target
            elif kind in ("word", "phrase"):
                glossary.words[tuple(part.casefold() for part in source.split())] = target
            elif kind == "template":
                glossary.templates[tuple(nfc(part) for part in source.split())] = target
            else:
                raise ValueError(f"Unknown glossary kind {kind!r}")
    return glossary


def demo_lexicon(lexicon: dict, glossary: Glossary) -> dict:
    """Training lexicon plus the reviewed demo spelling rows, for rendering only."""
    return dict(lexicon) | dict(glossary.normalize)


def inverse_lexicon(lexicon: dict, glossary: Glossary | None = None,
                    frequencies: dict[str, int] | None = None) -> dict[str, str]:
    """Pick one Franco form per Arabic target: Latin script, frequency, length, then text."""
    grouped: dict[str, list[str]] = {}
    for source, target in lexicon.items():
        grouped.setdefault(target, []).append(source)
    frequencies = frequencies or {}

    def rank(source: str):
        latin = bool(re.search(r"[A-Za-z]", source))
        return (not latin, -frequencies.get(source, 0), len(source), source)

    inverse = {target: min(sources, key=rank) for target, sources in grouped.items()}
    if glossary is not None:
        inverse.update(glossary.inverse)
    return inverse


def transliterate(value: str) -> str:
    """Lossy Arabic -> Franco fallback used only when no inverse pair exists."""
    pieces = []
    for char in nfc(value):
        if DIACRITICS.fullmatch(char) or char == TATWEEL:
            continue
        pieces.append(LETTERS.get(char, char))
    return "".join(pieces)


def partition(tokens: list[dict], lids: list[str | None] | None = None) -> list[str]:
    """Derive the four display groups from LID + script.

    The model has no ARABIZI class: Arabizi is AR language written in Latin script.
    """
    groups = []
    for index, token in enumerate(tokens):
        lid = lids[index] if lids is not None else token.get("lid")
        kind = token.get("script") or script(token["surface"])
        if lid == "AR":
            groups.append("arabic" if kind == "arabic" else
                          "arabizi" if kind == "latin" else "other")
        elif lid == "EN":
            groups.append("english")
        else:
            groups.append("other")
    return groups


def arabic_items(tokens: list[dict], groups: list[str], values: list[str],
                 glossary: Glossary, with_glossary: bool) -> list[str]:
    items = []
    for token, group, value in zip(tokens, groups, values, strict=True):
        if group in ("arabic", "arabizi"):
            items.append(value)
        elif group == "english" and with_glossary:
            items.append(glossary.arabic.get(token["surface"].casefold(), token["surface"]))
        else:
            items.append(token["surface"])
    return items


def arabizi_items(tokens: list[dict], groups: list[str], values: list[str],
                  inverse: dict[str, str], glossary: Glossary) -> list[str]:
    items = []
    for token, group, value in zip(tokens, groups, values, strict=True):
        if group in ("arabic", "arabizi"):
            items.append(inverse.get(value, transliterate(value)))
        elif group == "english":
            target = glossary.arabic.get(token["surface"].casefold())
            items.append(inverse.get(target, token["surface"]) if target else token["surface"])
        else:
            items.append(token["surface"])
    return items


def english_items(tokens: list[dict], groups: list[str], values: list[str],
                  glossary: Glossary) -> list[str]:
    canonical = tuple(
        value.casefold() if group in ("arabic", "arabizi") else token["surface"].casefold()
        for token, group, value in zip(tokens, groups, values, strict=True)
    )
    template = glossary.templates.get(canonical)
    if template is not None:
        return template.split()
    phrases = sorted((key for key in glossary.words if len(key) > 1),
                     key=len, reverse=True)
    items = []
    index = 0
    while index < len(canonical):
        matched = None
        for phrase in phrases:
            if canonical[index:index + len(phrase)] == phrase:
                matched = phrase
                break
        if matched is not None:
            items.append(glossary.words[matched])
            index += len(matched)
        else:
            word = canonical[index]
            items.append(glossary.words.get((word,), word))
            index += 1
    return items


def detokenize(items: list[str]) -> str:
    text = " ".join(item for item in items if item)
    text = SPACE_AFTER_OPEN.sub(r"\1", text)
    text = SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def views(tokens: list[dict], lids: list[str | None], lexicon: dict,
          glossary: Glossary, inverse: dict[str, str] | None = None) -> dict[str, str]:
    """Return the four deterministic views used by the Streamlit demo."""
    groups = partition(tokens, lids)
    values = view(tokens, lexicon, True)
    inverse = inverse or inverse_lexicon(lexicon, glossary)
    return {
        "arabic_lexicon_only": detokenize(
            arabic_items(tokens, groups, values, glossary, with_glossary=False)),
        "arabic_with_glossary": detokenize(
            arabic_items(tokens, groups, values, glossary, with_glossary=True)),
        "arabizi": detokenize(arabizi_items(tokens, groups, values, inverse, glossary)),
        "english_glossary": detokenize(english_items(tokens, groups, values, glossary)),
    }
