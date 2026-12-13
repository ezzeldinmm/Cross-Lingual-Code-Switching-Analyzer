# Streamlit demo — three models, one post

The final "test the outputs" UI from `PLAN.md` §17. Type a post once and see the three
required systems side by side:

| Card | Checkpoint(s) | What it shows |
|---|---|---|
| Scratch Transformer | one joint `best.pt` | LID chips + sentiment |
| XLM-R (separate) | LID `best.pt` + sentiment `best.pt` | two independent fine-tunes in one card |
| XLM-R (shared encoder) | one joint `best.pt` | both heads from one encoder |

Each card renders the word-level LID chips, the input view, the sentiment badge with
three-class probability bars, latency/device, and a **Language views** expander.

## Run

From the project root (the directory that contains `app/`, `src/`, and `data/`):

```sh
pip install -r requirements-demo.txt
streamlit run app/streamlit_app.py
```

On Colab, after copying the trained `runs/` back into the project:

```sh
!streamlit run app/streamlit_app.py --server.port 8501 &
# expose port 8501 with cloudflared or ngrok, then open the printed URL
```

Weights are never committed. The committed `registry.json` is a template; point it at your
own checkpoints with either:

- a local `app/registry.local.json` (takes precedence; ignored by git), or
- `CODESWITCH_REGISTRY=/path/to/registry.json`.

## Registry schema

`app/registry.json` is the mapping schema from `PLAN.md` §17.2:

```json
{
  "scratch": {
    "label": "Scratch Transformer",
    "architecture": "scratch",
    "task": "joint",
    "checkpoint": "runs/scratch_joint_aug/best.pt"
  },
  "xlmr_separate": {
    "label": "XLM-R (separate)",
    "architecture": "xlmr",
    "lid_checkpoint": "runs/xlmr_lid_aug/best.pt",
    "sentiment_checkpoint": "runs/xlmr_sent_aug/best.pt"
  },
  "xlmr_joint": {
    "label": "XLM-R (shared encoder)",
    "architecture": "xlmr",
    "task": "joint",
    "checkpoint": "runs/xlmr_joint_aug/best.pt"
  }
}
```

Relative paths resolve against the project root. A missing checkpoint turns the sidebar
status red and shows the error inside that card; the other cards keep working.

## Behaviour

- **Input view** toggle (sidebar) applies to all three cards at once. *Normalized* is the
  main-matrix setting; *Raw* uses NFC surfaces and is a distribution-shift diagnostic, not a
  headline configuration.
- **Samples** cover Egyptian EESA, Haifa Franco, Sabty mixed, and Lebanese Arabizi.
- **Language views** are deterministic post-processing from `codeswitch.render`, not models:
  Arabic = frozen lexicon (+ optional demo glossary), Arabizi = inverse lexicon with a
  transliteration fallback, English = a small illustrative glossary/template. The English row
  is explicitly labelled as illustrative and makes no BLEU/translation claim.
- **Label decoding** reuses `codeswitch.encoding.encode_post`, `collate`, and
  `AnalyzerModel`; `app/inference.py` does not re-implement tokenization or label mapping.
- Posts longer than 128 tokens are windowed exactly as in evaluation. Empty input is rejected;
  emoji-only and URL-only posts are handled by the shared tokenizer.

## Tests

```sh
PYTHONPATH=src pytest tests/test_app.py tests/test_render.py -q
```

- `tests/test_app.py` checks the registry shape, compares `Runner.predict` labels/text against
  `codeswitch.evaluate.analyze` for a fixed checkpoint (parity), and boots the Streamlit app
  with missing checkpoints to confirm errors stay inside the cards.
- `tests/test_render.py` pins the golden sentence from `PLAN.md` §17.6:

```text
انا lesa shayf movie helwa جدآ
→ Arabic (lexicon):   أنا لسه شايف movie حلوة جدًا
→ Arabic (+glossary): أنا لسه شايف فيلم حلوة جدًا
→ Arabizi:            ana lesa shayf film helwa gedan
→ English (glossary): I just saw a very nice movie.
```

The demo glossary is `data/lexicon/render_glossary.csv`; it is a **separate demo file** and
never changes the frozen training lexicon (`data/prepared_final*/lexicon.json`).
