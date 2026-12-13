"""Demo contract tests: registry, inference parity, and a no-checkpoint boot."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from codeswitch.encoding import vocabularies  # noqa: E402
from codeswitch.evaluate import analyze  # noqa: E402
from codeswitch.models import AnalyzerModel  # noqa: E402
from codeswitch.text import tokenize  # noqa: E402
from inference import ModelEntry, Runner, load_registry  # noqa: E402


def train_row():
    text = "el movie كانت gamda gedan"
    tokens = tokenize(text)
    for token in tokens:
        token["lid"] = "EN" if token["surface"] == "movie" else "AR"
    return dict(id="app-fixture", group_id="app-fixture", source="team", split="train",
                raw_text=text, sentiment="POS", tokens=tokens)


def test_registry_template_has_the_three_cards():
    entries = {entry.key: entry for entry in load_registry(ROOT / "app/registry.json")}
    assert list(entries) == ["scratch", "xlmr_separate", "xlmr_joint"]
    assert len(entries["scratch"].checkpoints) == 1
    assert len(entries["xlmr_separate"].checkpoints) == 2
    assert len(entries["xlmr_joint"].checkpoints) == 1


def test_runner_matches_evaluate_labels(tmp_path):
    row = train_row()
    lexicon = {"gamda": "جامدة"}
    vocab = vocabularies([row], lexicon, True)
    spec = dict(architecture="scratch", task="joint", normalized=True, characters=False)
    model = AnalyzerModel(spec, vocab)
    checkpoint = tmp_path / "best.pt"
    torch.save(dict(spec=spec, vocab=vocab, lexicon=lexicon, xlmr_config=None,
                    model=model.state_dict()), checkpoint)

    entry = ModelEntry(key="solo", label="Solo", checkpoints=(checkpoint,))
    runner = Runner(entry, device="cpu")
    result = runner.predict(row["raw_text"], normalized=True)
    reference = analyze(row["raw_text"], [checkpoint], device="cpu")

    assert [token["lid"] for token in result["tokens"]] == [token["lid"] for token in reference["lid"]]
    assert result["sentiment"] == reference["sentiment"]
    assert result["input_view"] == "normalized"
    assert abs(sum(result["sentiment_probabilities"].values()) - 1.0) < 1e-5
    assert result["normalized_text"] == reference["normalized_text"]
    assert len(result["tokens"]) == 5

    raw = runner.predict(row["raw_text"], normalized=False)
    assert raw["input_view"] == "raw"
    assert raw["normalized_text"] == row["raw_text"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_streamlit_app_boots_and_shows_card_errors_without_checkpoints():
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value.startswith("🌍")

    app.chat_input[0].set_value("el movie كانت gamda gedan").run()
    assert not app.exception
    assert any("Missing checkpoint" in error.value for error in app.error)
