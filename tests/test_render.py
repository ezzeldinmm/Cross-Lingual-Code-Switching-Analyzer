"""The deterministic multilingual views from PLAN.md §18."""
import json
from pathlib import Path

import pytest

from codeswitch.render import (Glossary, demo_lexicon, inverse_lexicon, load_glossary,
                               partition, transliterate, views)
from codeswitch.text import tokenize

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "data/lexicon/render_glossary.csv"


def golden():
    text = "انا lesa shayf movie helwa جدآ"
    tokens = tokenize(text)
    lids = ["AR", "AR", "AR", "EN", "AR", "AR"]
    for token, lid in zip(tokens, lids, strict=True):
        token["lid"] = lid
    return text, tokens


def test_golden_example_has_all_four_views():
    _, tokens = golden()
    glossary = load_glossary(GLOSSARY)
    lexicon = json.loads((ROOT / "data/prepared_final/lexicon.json").read_text())
    result = views(tokens, [t["lid"] for t in tokens], demo_lexicon(lexicon, glossary), glossary)
    assert result == {
        "arabic_lexicon_only": "أنا لسه شايف movie حلوة جدًا",
        "arabic_with_glossary": "أنا لسه شايف فيلم حلوة جدًا",
        "arabizi": "ana lesa shayf film helwa gedan",
        "english_glossary": "I just saw a very nice movie.",
    }


def test_demo_glossary_does_not_touch_training_lexicon():
    glossary = load_glossary(GLOSSARY)
    lexicon = {"ana": "أنا"}
    merged = demo_lexicon(lexicon, glossary)
    assert merged["lesa"] == "لسه" and merged is not lexicon
    assert lexicon == {"ana": "أنا"}


def test_partition_has_no_arabizi_class():
    # Arabizi is AR language in Latin script; the model has no separate label for it.
    tokens = tokenize("انا movie 7aga كانت")
    lids = ["AR", "EN", "AR", "AR"]
    assert partition(tokens, lids) == ["arabic", "english", "arabizi", "arabic"]
    assert partition(tokens, [None] * len(tokens)) == ["other"] * len(tokens)


def test_transliteration_is_a_lossy_fallback():
    assert transliterate("حلوة") == "7lwa"
    assert transliterate("جدًا") == "gda"


def test_inverse_lexicon_prefers_latin_frequent_forms():
    inverse = inverse_lexicon({"ana": "أنا", "2ana": "أنا", "أنـا": "أنا", "gedan": "جدًا"},
                              frequencies={"ana": 4, "2ana": 9, "أنـا": 99})
    # Latin beats Arabic script, then frequency, then length, then text.
    assert inverse == {"أنا": "2ana", "جدًا": "gedan"}


def test_unknown_glossary_kind_fails_loudly(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("kind,source,target\nmystery,one,two\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_glossary(path)


def test_english_falls_back_to_word_glossary():
    glossary = Glossary(words={("مرحبا",): "hello", ("يا", "صاحبي"): "my friend"},
                        templates={})
    tokens = tokenize("مرحبا يا صاحبي")
    for token in tokens:
        token["lid"] = "AR"
    result = views(tokens, [t["lid"] for t in tokens], {"مرحبا": "مرحبا"}, glossary)
    assert result["english_glossary"] == "hello my friend"
