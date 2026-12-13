from pathlib import Path
import json
import os

import pytest
import torch

from codeswitch.annotation import compare, seed_posts
from codeswitch.attention import ScratchTransformer
from codeswitch.data import import_astd, link_and_split, read_lines, write_lines
from codeswitch.encoding import collate, encode_post, load_tokenizer, vocabularies
from codeswitch.metrics import evaluate_lid
from codeswitch.models import AnalyzerModel
from codeswitch.text import render, script, tokenize, view
from codeswitch.train import epoch_batches, predict, task_step

torch.set_num_threads(1)

def example(text="el movie كانت gamda gedan 👩🏽‍💻. بدها موفي!"):
    tokens = tokenize(text)
    for t in tokens:
        t["lid"] = "EN" if t["surface"] in ("movie", "موفي") else "AR"
    return dict(id="fixture", source="team", split="train", group_id="group", sentiment="POS",
                raw_text=text, dialect="egyptian", tokens=tokens)

def test_original_word_offsets_normalization_and_scripts():
    r = example()
    assert [t["surface"] for t in r["tokens"][:5]] == ["el", "movie", "كانت", "gamda", "gedan"]
    assert "👩🏽‍💻" in [t["surface"] for t in r["tokens"]]
    assert all(r["raw_text"][t["start"]:t["end"]] == t["surface"] for t in r["tokens"])
    assert script("7aga") == "latin" and script("موفي") == "arabic"
    assert tokenize("7aga!")[0]["surface"] == "7aga"
    assert "كانت جامدة" in render(r["raw_text"], r["tokens"], view(r["tokens"], {"gamda": "جامدة"}, True))
    assert [t["sentence_id"] for t in tokenize("جميل. great")] == [0, 0, 1]

def test_duplicates_never_cross_fixed_split_boundaries():
    a = example("I really like the movie so much")
    b = dict(a, id="public", source="astd", split="test", group_id="other")
    from collections import Counter
    rows, links = link_and_split([a, b], Counter())
    assert len(links) == 1
    assert [r["id"] for r in rows] == ["public"]

def test_annotation_tool_records_disagreement_without_changing_offsets(tmp_path):
    posts = tmp_path/"posts.jsonl"
    write_lines(posts, [dict(id="1", text="gamda movie", group_id="g", source_url="https://example.com/post",
                             stratum="franco_english")])
    seed_posts(posts, tmp_path)
    for annotator, first in (("left", "AR"), ("right", "OTHER"), ("final", "AR")):
        rows = read_lines(tmp_path/"template.jsonl")
        rows[0]["tokens"][0].update(lid=first, gold_normalization=["جامدة"])
        rows[0]["tokens"][1].update(lid="EN", gold_normalization=["movie"])
        rows[0]["sentiment"] = "POS"
        write_lines(tmp_path/(annotator+".jsonl"), rows)
    compare(*(tmp_path/f for f in ("template.jsonl","left.jsonl","right.jsonl","final.jsonl")), tmp_path)
    assert len(read_lines(tmp_path/"adjudication_log.jsonl")) == 1

def test_masks_and_decoder_causality():
    model = ScratchTransformer(32, 0, ff_dim=256, dropout=0).eval()
    s, t = torch.tensor([[7, 8, 0]]), torch.tensor([[1, 2, 3]])
    logits = model(s, t, s.ne(0))
    t[0, -1] = 19
    torch.testing.assert_close(logits[:, :2], model(s[:, :2], t, s[:, :2].ne(0))[:, :2])
    banned = (torch.nn.Transformer, torch.nn.TransformerEncoder, torch.nn.TransformerDecoder, torch.nn.MultiheadAttention)
    assert all(not isinstance(layer, banned) for layer in model.modules())

def test_joint_backprop_and_original_word_scoring():
    spec = dict(architecture="xlmr", task="joint", characters=False, normalized=False)
    cfg = dict(vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
               intermediate_size=48, pad_token_id=0)
    r = example()
    v = vocabularies([r], {}, False)
    data = encode_post(r, {}, False, vocab=v, limit=4)
    # Small random XLM-R config tests pipeline mechanics, split/window heads and gradients.
    for ids, _, _ in data["windows"]:
        assert max(ids) < 64
    model = AnalyzerModel(spec, xlmr_config=cfg)
    # Pretrained batches have no scratch character tensor.
    data["windows"] = [(ids, indexes, None) for ids, indexes, _ in data["windows"]]
    for task in ("lid", "sentiment"):
        task_step(model, task, [data], 1, 0, "cpu", .5)
    assert model.lid.weight.grad.abs().sum() > 0
    assert model.sentiment.weight.grad.abs().sum() > 0
    assert model.encoder.base.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    result, predictions, _ = predict(model, spec, {t:[data] for t in ("lid","sentiment")}, 0, "cpu")
    assert result["lid"]["all"]["count"] == len(r["tokens"])
    assert result["sentiment"]["all"]["count"] == 1
    assert len(predictions["lid"][0]["lid_predictions"]) == len(r["tokens"])
    scored = evaluate_lid([dict(r, lid_predictions=[t["lid"] for t in r["tokens"]])])
    assert scored["all"]["micro_f1"] == 1

def test_pinned_real_tokenizer_alignment():
    path = Path(os.getenv("OPTION1_TOKENIZER", "data/raw/xlmr"))
    if not path.exists():
        pytest.skip("Pinned tokenizer snapshot is optional for offline unit tests")
    tokenizer = load_tokenizer(path)
    r = example("3ayez 7aga كانت موفي movie")
    encoded = encode_post(r, {}, False, tokenizer=tokenizer, limit=9)
    batch = collate([encoded], tokenizer.pad_token_id)
    assert [position for _, _, _, position in batch["word_positions"]] == list(range(5))
    assert batch["lid"].ne(-100).sum().item() == 5
    assert len(encoded["windows"]) > 1

def test_astd_official_split_indices():
    directory = Path("data/raw/astd/data")
    if not directory.exists():
        pytest.skip("ASTD is optional for offline unit tests")
    from collections import Counter
    rows = import_astd(directory, Counter())
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["split"] for r in rows} == {"train", "dev", "test"}
    assert {r["sentiment"] for r in rows} == {"POS", "NEG", "NEU"}

def test_manual_entrypoint_checkpoint_reload_and_demo(tmp_path):
    from types import SimpleNamespace
    from codeswitch.data import digest, save_json
    from codeswitch.train import run
    from codeswitch.evaluate import analyze, score

    data = tmp_path/"fixture"
    data.mkdir()
    for split in ("train", "dev", "test"):
        rows = [dict(example(t), id=f"{split}-{i}", split=split) for i, t in enumerate(
            ("el movie كانت gamda gedan", "7aga bad مش حلوة"))]
        write_lines(data/f"{split}.jsonl", rows)
    save_json(data/"lexicon.json", {})
    save_json(data/"manifest.json", {"split_hashes": {p.name: digest(p) for p in data.glob("*")}})
    run(SimpleNamespace(data=data, architecture="scratch", task="joint", view="raw", characters=True,
        seed=42, lr=.0003, epochs=1, patience=2, batch=2, micro=1, limit_posts=None, paired=False,
        device="cpu", output=tmp_path/"run", resume=False))
    output = tmp_path/"run"/"best.pt"
    assert output.exists()
    result = analyze("el movie كانت gamda gedan", [output])
    assert len(result["lid"]) == 5 and result["sentiment"] in ("POS","NEG","NEU")
    metrics = score(output, data, "dev", tmp_path/"eval", "cpu")
    assert metrics["metrics"]["lid"]["all"]["count"] == 9
    assert metrics["metrics"]["sentiment"]["all"]["count"] == 2


def test_contextual_normalizer_uses_only_training_annotations():
    from codeswitch.text import make_lexicon
    train = example("el movie كانت gamda gedan")
    test = dict(example("مش bad"), split="test")
    train["tokens"][3].update(gold_normalization=["جامدة"], normalization_contextual=True)
    test["tokens"][1]["gold_normalization"] = ["سيئ"]
    lexicon = make_lexicon([train, test])
    assert lexicon == {"كانت|gamda|gedan": "جامدة"}
    assert "جامدة" in view(train["tokens"], lexicon, True)
    assert view(tokenize("gamda"), lexicon, True) == ["gamda"]
