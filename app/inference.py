"""Checkpoint loading and single-post inference for the Streamlit demo.

The demo is deliberately thin: it reuses the exact training/evaluation code path
(``encode_post`` + ``collate`` + ``AnalyzerModel``) so the cards cannot drift from the
reported test numbers. See PLAN.md §17.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from codeswitch.data import read_lines  # noqa: E402
from codeswitch.encoding import collate, encode_post  # noqa: E402
from codeswitch.evaluate import load_run  # noqa: E402
from codeswitch.render import (demo_lexicon, inverse_lexicon, load_glossary,  # noqa: E402
                               views)
from codeswitch.text import LID, SENTIMENT, nfc, render, tokenize, view  # noqa: E402
from codeswitch.train import tasks_for, to_device  # noqa: E402

SENTIMENT_LABELS = {"POS": "Positive", "NEG": "Negative", "NEU": "Neutral"}
LID_LABELS = {"AR": "Arabic", "EN": "English", "NE": "Name/entity", "OTHER": "Other"}


@dataclass(frozen=True)
class ModelEntry:
    key: str
    label: str
    checkpoints: tuple[Path, ...]
    architecture: str = ""
    description: str = ""


def _resolve(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (ROOT / candidate)


def registry_path(app_dir: str | Path | None = None) -> Path:
    """Prefer an explicit env var, then registry.local.json, then the committed template."""
    override = os.environ.get("CODESWITCH_REGISTRY")
    if override:
        return Path(override).expanduser()
    directory = Path(app_dir) if app_dir else ROOT / "app"
    local = directory / "registry.local.json"
    return local if local.exists() else directory / "registry.json"


def load_registry(path: str | Path) -> list[ModelEntry]:
    """Read the mapping schema documented in PLAN.md §17.2."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = []
    for key, row in payload.items():
        paths = []
        if row.get("checkpoint"):
            paths.append(_resolve(row["checkpoint"]))
        for field in ("lid_checkpoint", "sentiment_checkpoint"):
            if row.get(field):
                paths.append(_resolve(row[field]))
        if not paths:
            raise ValueError(f"Registry entry {key!r} has no checkpoint")
        entries.append(ModelEntry(
            key=key,
            label=row.get("label", key),
            checkpoints=tuple(paths),
            architecture=row.get("architecture", ""),
            description=row.get("description", ""),
        ))
    if not entries:
        raise ValueError("Registry has no models")
    return entries


def load_frequencies(data: str | Path | None) -> dict[str, int]:
    """Raw token frequencies, used to choose one Franco form per Arabic target."""
    if data is None:
        return {}
    train = Path(data) / "train.jsonl"
    if not train.exists():
        return {}
    counts: dict[str, int] = {}
    for row in read_lines(train):
        for token in row["tokens"]:
            key = nfc(token["surface"]).casefold()
            counts[key] = counts.get(key, 0) + 1
    return counts


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Runner:
    """One demo card: a joint checkpoint or a separate LID + sentiment pair."""

    def __init__(self, entry: ModelEntry, device: str = "cpu",
                 tokenizer: str | Path | None = None,
                 glossary: str | Path | None = None,
                 frequencies: dict[str, int] | None = None):
        missing = [str(path) for path in entry.checkpoints if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing checkpoint(s): " + ", ".join(missing) +
                ". Train them first (see app/README.md) or edit app/registry.json."
            )
        self.entry = entry
        self.device = torch.device(device)
        self.runs = [load_run(path, self.device, tokenizer) for path in entry.checkpoints]
        self.lexicon = self.runs[0][2]
        self.glossary = load_glossary(glossary) if glossary else None
        self.frequencies = frequencies or {}
        self.tasks = {task for _, spec, _, _, _ in self.runs for task in tasks_for(spec)}
        self.parameters = sum(sum(p.numel() for p in model.parameters())
                              for model, _, _, _, _ in self.runs)

    @property
    def label(self) -> str:
        return self.entry.label

    def _lexicon_for_rendering(self) -> dict:
        if self.glossary is None:
            return self.lexicon
        return demo_lexicon(self.lexicon, self.glossary)

    def _inverse(self) -> dict[str, str]:
        return inverse_lexicon(self.lexicon, self.glossary, self.frequencies)

    @torch.inference_mode()
    def predict(self, text: str, normalized: bool | None = None) -> dict:
        started = time.perf_counter()
        tokens = tokenize(text)
        if not tokens:
            raise ValueError("Enter a post with at least one word.")
        row = dict(raw_text=text, tokens=tokens, sentiment=None)
        lids: list[str | None] = [None] * len(tokens)
        confidence = [0.0] * len(tokens)
        sentiment: str | None = None
        probabilities: dict[str, float] | None = None

        for model, spec, lexicon, vocab, tokenizer in self.runs:
            model.eval()
            use_normalized = spec["normalized"] if normalized is None else normalized
            encoded = encode_post(row, lexicon, use_normalized, vocab, tokenizer)
            pad = tokenizer.pad_token_id if tokenizer else 0
            batch = to_device(collate([encoded], pad), self.device)
            for task in tasks_for(spec):
                logits = model(batch, task)
                if task == "lid":
                    probs = logits.softmax(-1)
                    for window, position, _, word in batch["word_positions"]:
                        score, guess = probs[window, position].max(-1)
                        lids[word] = LID[int(guess)]
                        confidence[word] = float(score)
                else:
                    probs = logits.softmax(-1)[0]
                    index = int(probs.argmax())
                    sentiment = SENTIMENT[index]
                    probabilities = {label: float(probs[i]) for i, label in enumerate(SENTIMENT)}

        use_normalized = (self.runs[0][1]["normalized"]
                          if normalized is None else normalized)
        display = view(tokens, self.lexicon, use_normalized)
        normalized_text = render(text, tokens, display)
        tagged = [dict(token, lid=lids[i], normalized=display[i],
                       changed=nfc(display[i]) != nfc(token["surface"]),
                       confidence=round(confidence[i], 4))
                  for i, token in enumerate(tokens)]
        rendered = (views(tagged, lids, self._lexicon_for_rendering(), self.glossary, self._inverse())
                    if self.glossary else {})
        return dict(
            key=self.entry.key,
            label=self.entry.label,
            architecture=self.entry.architecture,
            parameters=self.parameters,
            description=self.entry.description,
            tokens=tagged,
            input_view="normalized" if use_normalized else "raw",
            normalized_text=normalized_text,
            sentiment=sentiment,
            sentiment_probabilities=probabilities,
            views=rendered,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )


def load_runners(registry: str | Path | None = None, device: str | None = None,
                 glossary: str | Path | None = None,
                 data: str | Path | None = None) -> list[Runner]:
    device = device or best_device()
    frequencies = load_frequencies(data)
    path = registry or registry_path()
    return [Runner(entry, device=device, glossary=glossary, frequencies=frequencies)
            for entry in load_registry(path)]
