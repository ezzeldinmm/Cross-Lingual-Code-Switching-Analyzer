# Option 1 — Cross-Lingual Code-Switching Analyzer: Execution Plan

> **Master plan:** `../PLAN.md`. This file is kept as the long-form reference (data details,
> verified statistics, full experiment matrix). If the two disagree, `PLAN.md` wins.

Status: Phase 0 data, converters, and demo scaffolding complete. The frozen manifests in
`data/prepared_final*/` are authoritative; see `PLAN.md` §3–§4 for the final state.

## 0. What we are building

A system that takes a social-media post and returns:

1. a language tag for every original word (`AR`, `EN`, `NE`, `OTHER`);
2. a normalized spelling for every word (Franco/Arabizi → Arabic script);
3. one sentiment label for the post (`POS`, `NEU`, `NEG`).

We must implement and compare **three required approaches**:

| # | Approach | What "from scratch" means |
|---|---|---|
| A | Transformer encoder from scratch | own MHA/encoder blocks, no `nn.Transformer*`, no `nn.MultiheadAttention`, own vocab, no pretrained weights |
| B | Fine-tuned XLM-R, separate models | one XLM-R for LID, a second XLM-R for sentiment, XLM-R tokenizer |
| C | Shared-encoder multitask | one XLM-R encoder with LID and sentiment heads trained jointly |

Plus two supporting references required by the run matrix: TF-IDF + logistic regression
(sentiment) and a BiLSTM (LID).

Required ablations: **raw vs Franco-normalized input**, **character features on/off**.
Required error analysis: switch point (within vs between sentence), script (Arabic vs Franco),
dialect where available, quantitative table + qualitative examples.

Graded deliverables: code, experiments/evaluation, clean repository, presentation, individual
discussion (Project 20), and the final report (Report 10) — see `../PLAN.md` §16 for the
simple layout (Data, Preprocessing, What we did, Tests and results, Charts, Steps) that still
covers the eight required topics.

## 1. Current state (verified)

| Item | Status |
|---|---|
| Source corpora downloaded and revision-pinned | done |
| `data/source_splits/{train,dev,test}.jsonl` | done (Haifa + Sabty) |
| `data/eesa/{train,dev}.jsonl` | done (EESA train/dev) |
| `data/prepared_franco750` | pre-freeze builder, kept for lexicon/audit history |
| `data/prepared_final` + `data/prepared_final_aug` | **done, frozen** (shared dev/test) |
| `data/external/arabizi_lebanese.jsonl` | **done, frozen** (3,196 rows) |
| Data analysis report + CSVs | done for the frozen splits (`reports/data_analysis/final/`) |
| Models, training loop, metrics, evaluate, baselines, audit | done |
| Tests | 21 pass + 1 optional tokenizer-snapshot skip locally |
| Final 3-way split | **done** (`scripts/build_final.py`) |
| EESA CSV → JSONL script | **done** (`scripts/import_eesa.py`, byte-identical rebuild) |
| Team annotation sample | **empty** (`data/annotation/`) |
| Trained checkpoints / test results | **none** |
| Colab notebook | not written (only `kaggle/01_OPTION1_MANUAL.ipynb`) |

Phase 0 fixes already landed: both conditions are frozen with manifests; defaults point at
`data/prepared_final_aug`; the scratch vocabulary is padded to 40,002/2,050; the audit plot uses
the new manifest schema; `requirements-colab.txt`, `requirements-demo.txt`, and `.gitignore`
exist; `scripts/import_eesa.py` rebuilds EESA byte-for-byte; the Streamlit demo and deterministic
render layer are scaffolded with tests. Remaining: the team annotation sample and the first
Colab pilot. See PLAN.md §3 for the authoritative state.

## 2. Data: what we have and what we must understand

### 2.1 Sources

| Source | Task | Posts train/dev/test | Notes |
|---|---|---|---|
| HaifaCLG Arabizi | word LID | 2,055 / 255 / 255 | Arabizi/Franco, 6 original labels, `Shared`/`Arabizi`/`French` mapped into our 4 tags |
| CSabty Arabic–English | word LID | 1,947 / 245 / 249 | Arabic + English + intra-word switches (`AR EN`), `NE.AR`/`NE.EN` |
| EESA | post sentiment | 2,461 / 818 / — | Egyptian Arabic, 3 classes; no LID labels |
| Kaggle Lebanese Arabizi (Raïdy & Harmanani, 2023) | sentiment (train + test) | 3,196 (union) | CC0; Lebanese Franco + English/French; no LID labels; 2-agreement |

### 2.2 Verified statistics (current prepared split)

| Split | Posts | Tokens | LID labels | Sentiment |
|---|---:|---:|---|---|
| train | 6,463 | 84,027 | AR 20,745 · EN 18,295 · OTHER 8,257 · NE 436 | POS 1,091 · NEU 776 · NEG 594 |
| dev | 1,318 | 17,509 | AR 2,763 · EN 2,207 · OTHER 960 · NE 43 | POS 363 · NEU 258 · NEG 197 |

- Scripts, train: latin 39,022 · arabic 32,299 · other 12,572 · mixed 134.
- Lengths (tokens): Haifa p50 9 / max 166 · Sabty p50 7 / max 203 · EESA p50 11 / max 190.
  Only 3 Haifa, 6 Sabty, 2 EESA posts exceed 128 tokens → windowing handles them.
- Switch points, train: Haifa 491 posts with AR+EN, 1,046 within-sentence, 16 between;
  Sabty 836 posts with AR+EN, 2,623 within-sentence, no document-boundary info.
- Dev OOV token rate: Haifa 25.9 % · Sabty 28.7 % · EESA 21.9 %.
- Lexicon: 750 Franco candidates → 734 included, 3 short/ambiguous, 13 English/name
  collisions; 318 keys contain digits. Changed occurrences train: Haifa 391 · Sabty 1,321 ·
  EESA 10.
- Near-duplicate EESA train/dev pairs (sim 0.83–0.92): `eesa-train-1402, 1586, 1622, 1684,
  2211, 2440` → remove train side before freezing test.
- Quality flags: emoji (Haifa 306, Sabty 541, EESA 819), Arabic diacritics, tatweel,
  elongation 3+, direction controls. Kept but reported; no silent deletion.

### 2.3 Analysis we present in the report

Regenerate `scripts/analyze_final.py` on the **frozen** split and keep:

1. Table: posts/tokens/vocab per source and split.
2. Label balance: LID per class, sentiment per class, per source (stacked bars).
3. Script distribution: arabic / latin / other / mixed per source.
4. Length histograms (tokens and characters), p50/p90/p99/max.
5. Switch statistics: posts containing AR+EN, within-sentence vs between-sentence counts.
6. OOV and vocabulary coverage (train-fitted vocab vs dev/test tokens; UNK counts).
7. Franco normalization coverage: tokens changed per source; dictionary key coverage.
8. Duplicate audit: exact duplicates removed, near-duplicates listed with similarity.
9. Quality-flag counts and examples.
10. Frequency list: top-50 tokens per script; French tokens (Haifa label 2 → OTHER).
11. Arabizi pool: label/script distribution, token lengths, lexicon coverage, OOV rate,
    `highlight` (sarcasm/joke/foul language) counts, and the 70/15/15 split balance.

Deliverable: `reports/data_analysis/analysis.json` + CSVs + `dataset_overview.png`, plus 2–3
extra figures used directly in the report.

## 3. Preprocessing

### 3.1 Core principles

- **One coordinate system.** Every word is the unit, and we keep `surface`, `start`, `end`,
  `sentence_id`, `script`. Predictions and gold are compared on the original word index, never
  on subwords.
- **No destructive cleaning.** We do not delete emoji, diacritics, mentions, or URLs. We
  normalize Unicode (NFC) and expose the raw surface; cleaning would erase the code-switching
  signal the project is about.
- **Two text views.** `raw` = NFC surface forms; `normalized` = same tokens with the project
  lexicon applied (`view()`), so alignment is unchanged and normalization cannot move labels.
- **Train-only fitting.** Vocabulary, lexicon decisions, and hyperparameters are fit on train;
  dev selects; test is touched once.

### 3.2 Pipeline steps

1. Fetch pinned corpora (`data.fetch`, revisions recorded in manifests).
2. Source adapters → unified JSONL: Haifa (`0→AR, 1→EN, 2→OTHER[French], 3→AR,
   4→OTHER[Shared], 5→OTHER`), Sabty (`AR`/`EN`/`OTHER`, mixed tags → `OTHER` +
   `intra_word=True`, `NE.*` → `NE`), EESA (post text + sentiment, tokens unlabeled).
3. Tokenize with the project regex: URLs, @mentions/#hashtags, letters+marks+digits+`_`,
   inner apostrophes, sentence boundaries (`.!?؟…。！`). Record offsets and sentence IDs.
4. NFC; compute `script` per token (arabic/latin/other/mixed).
5. Build splits with deduplication and grouping (Section 4).
6. Fit lexical vocab on **train only**: 20,000 words + 2,048 characters, `<PAD>=0`,
   `<UNK>=1`; words truncated to 32 characters for the character CNN.
7. Encode for models:
   - scratch/BiLSTM: word ids, optional char ids, windows of 128 words;
   - XLM-R: word list → subwords (`is_split_into_words=True`), label on the **first
     subword**, other subwords `-100`; windows of 128 subwords including `<s>/</s>`;
     pathological words (>126 pieces) → `<unk>`.
8. Collate: pad ids with PAD, mask, char tensor, per-post owner index for sentiment pooling,
   `IGNORE=-100` for missing labels.
9. Post-level sentiment comes from mean-pooling the token states of all windows of a post.

### 3.3 Normalization lexicon

- Input: `data/lexicon/Option1_Words.xlsx` (750 candidates) → `lexicon.json` (734 applied).
- The dictionary was AI-assisted; **team review is mandatory** before final numbers. Priority
  fixes: 6 non-Arabic rewrites (`fady→فاضي`, `seif→صيف`, `ana→أنا`, …), 3 short ambiguous
  keys, 13 English/name collisions, 318 digit-containing keys.
- Keep `franco_pairs.csv` as the auditable decision log (included/excluded + reason).
- Normalization is evaluated only on team-annotated words with `gold_normalization`.

## 4. Final split design (freeze this)

Two sentiment conditions sharing the **same dev and test files**; only the sentiment training
data differs:

- **Core (EESA only)** — the in-domain ablation.
- **Augmented (EESA + Lebanese Arabizi)** — the **primary** sentiment condition, per the
  request to use the Kaggle dataset together with our data.

Sharing dev and test means a core vs augmented difference is attributable to the added
training data, not to different selection data or different evaluation posts.

**Core condition (`data/prepared_final`)**

| Split | LID data | Sentiment data | Posts | Tokens |
|---|---|---|---:|---:|
| train | Haifa 2,055 + Sabty 1,947 | EESA 2,461 − 6 near-dups − 245 internal dev = 2,210 | 6,212 | 80,236 |
| dev | Haifa 255 + Sabty 245 | internal EESA dev 245 + Arabizi dev 479 | 1,224 | 14,963 |
| test | Haifa 255 + Sabty 249 | EESA official dev 818 + Arabizi test 480 | 1,802 | 22,928 |

**Augmented condition (`data/prepared_final_aug`)** — same dev and test

| Split | Sentiment data | Posts | Tokens |
|---|---|---:|---:|
| train | EESA 2,210 + Arabizi train 2,237 = 4,447 | 8,449 | 105,949 |
| dev | EESA 245 + Arabizi dev 479 = 724 | 1,224 | 14,963 |
| test | EESA 818 + Arabizi test 480 = 1,298 | 1,802 | 22,928 |

Label support:

- LID train: AR 20,745 · EN 18,295 · OTHER 8,257 · NE 436 — test: AR 2,537 · EN 2,125 ·
  OTHER 1,011 · NE 83.
- Sentiment train: core 981 POS / 694 NEU / 535 NEG; augmented **1,452 POS / 1,127 NEU /
  1,868 NEG**.
- Sentiment dev: **210 POS / 170 NEU / 344 NEG** in both conditions.
- Sentiment test: EESA 363/258/197 + Arabizi 101 POS / 93 NEU / 286 NEG = **464 POS /
  351 NEU / 483 NEG**.

Rules:

- **Group-aware split**: no `group_id`, exact normalized text, or near-duplicate group shared
  across splits. Near-duplicates are clustered with TF-IDF cosine ≥ 0.9 + union-find before
  splitting.
- The 6 near-duplicate EESA train rows are dropped so test is clean.
- Team-annotated sample (240 posts) is **external test only** (`source="team"`), appended to
  test for LID/sentiment/normalization scoring; never trained on.
- Freeze `manifest.json` for both conditions with input hashes, split hashes, counts, and
  exclusion lists; all runs record `split_manifest_sha256`.
- Re-run `scripts/analyze_final.py` and the full test suite on both conditions; verify
  `build_final.py` / `import_arabizi.py` reproducibility byte-for-byte.
- Main sentiment runs use `prepared_final_aug`; the selected configuration is repeated on
  `prepared_final` to measure the effect of adding Arabizi. LID runs use
  `prepared_final_aug` (the extra sentiment rows are filtered out, so the LID training set is
  unchanged).

Artifacts: `data/prepared_final{,_aug}/{train,dev,test}.jsonl`, `lexicon.json`, `manifest.json`,
`normalization_train.jsonl`, `franco_pairs.csv`, `data/external/arabizi_lebanese.jsonl`.

### 4.1 Lebanese Arabizi source and split

Source: Kaggle `mariajmraidy/datasets-for-sentiment-analysis-of-arabizi`, CC0, paper Raïdy &
Harmanani (2023), *A Deep Learning Approach for Sentiment and Emotional Analysis of Lebanese
Arabizi Twitter Data* (ITNG 2023). Downloaded files (verified): `unbalanced` 3,134 rows,
`3-class` 1,799 rows (1,756 unique), `2-class` 1,200 rows (1,176 unique). The 2-class set is a
subset of the 3-class set; labels agree 100 %.

Build the pool as the **union of the unbalanced and 3-class files, deduplicated to 3,196
unique texts** (1,904 NEG / 673 POS / 619 NEU). The two files are different snapshots: 62
unique texts appear only in the 3-class file; overlapping texts have **zero label conflicts**.
Label map: `Positive→POS`, `Negative→NEG`, `Neutral→NEU`.

Split the pool **70/15/15, stratified by sentiment, seed 42, group-aware**:

| Arabizi split | Posts | Tokens | Labels |
|---|---:|---:|---|
| train | 2,237 | 25,927 | 1,333 NEG / 471 POS / 433 NEU |
| dev | 479 | 5,313 | 285 NEG / 101 POS / 93 NEU |
| test | 480 | 5,405 | 286 NEG / 101 POS / 93 NEU |

Why it matters:

- It is almost entirely **Latin-script Franco** (31,407 latin / 19 arabic / 5,219 other
  tokens), i.e. the script the project must handle.
- The project lexicon changes **1,122 tokens (3.06 %) in 881 posts (27.6 %)** — compared with
  only 10 changed tokens in the whole EESA train split. This makes the normalization ablation
  measurable on sentiment.
- OOV against the current train vocabulary is **47.4 %** before augmentation, so it stresses
  character features and the scratch model's `<UNK>` handling; after augmentation the scratch
  vocabulary covers the Arabizi training types.
- Zero exact-text overlap with Haifa/Sabty/EESA (one trivial `hahahaha`).

Rules:

- `train` and `dev` are merged into `prepared_final_aug`; `test` is held out in both
  conditions. Core models see the Arabizi test as a **zero-shot external** set; augmented
  models see it as **in-domain**.
- Report EESA and Arabizi test results separately, plus the combined macro-F1 as a secondary
  number. Never merge them into one headline number.
- Store the pool as `data/external/arabizi_lebanese.jsonl` with `source="arabizi_le"`,
  `dialect="lebanese"`, sentiment labels, `highlight` metadata, no LID; add a manifest with
  the Kaggle version, file hashes, and the split assignment.
- The Arabizi rows have `lid=None`; the trainer's `labeled()` filter excludes them from LID
  supervision automatically.
- Report the `highlight` column slices (sarcasm, joke, foul language) in the error analysis.

## 5. Models and training configuration

All models share `AnalyzerModel` heads: LID linear over word positions, sentiment linear over
post-pooled states. Loss = cross-entropy with `-100` ignored; joint loss = mean of task losses
with equal task weights and balanced step counts.

| Model | Architecture | Key hyperparameters |
|---|---|---|
| Scratch Transformer | word emb 128, sinusoidal positions, 2 encoder blocks, 4 heads, FFN 256, dropout 0.1, mean pool; optional char CNN (24→48, k=3, max-pool) | AdamW, lr {3e-4, 1e-3}, weight decay 0.01, batch 16, grad clip 1.0, ≤10 epochs, early stop patience 2–3 on dev macro-F1 |
| BiLSTM reference | word emb 128 → BiLSTM 64, mean pool | lr 3e-4, batch 16, same schedule |
| XLM-R separate | `FacebookAI/xlm-roberta-base` @ pinned revision, word-aligned LID head / mean-pooled sentiment head | AdamW, lr {1e-5, 2e-5}, wd 0.01, batch 8–16, ≤5 epochs, warmup ~10 %, clip 1.0 |
| XLM-R joint | same encoder, two heads, paired task batches | same as separate; select on mean dev macro-F1 |
| TF-IDF + LR | word 1–2 grams, min_df 2, LR max_iter 500 | fixed |

Vocabulary note: the scratch vocabulary is capped at 20,000 words. Arabizi adds many new
word types, so **both** conditions use a **40,000-word cap** (2,048 chars unchanged) to avoid
evicting LID-relevant words and to keep the core vs augmented comparison free of a vocabulary
confound. The core condition simply has fewer observed types; the embedding size is the same.
Record the realized vocabulary size in every run. This is a small parameter increase (~2.5M)
and must be stated in the report.

Reproducibility: seed 42 for the matrix; best configs repeated with seeds 43/44 if time.
Deterministic batch order and atomic `best.pt`/`latest.pt` checkpoints; `--resume` only with
identical spec/seed/data. Every run writes `history` (train/dev loss, dev F1, examples seen,
optimizer updates, elapsed seconds, GPU name, peak memory).

Selection rule: dev macro-F1 per task. For sentiment, use the **mean of the per-source dev
macro-F1** (EESA dev and Arabizi dev weighted equally) so the larger Arabizi dev does not
dominate; for joint, average that sentiment score with LID dev macro-F1. Ties → earlier
checkpoint, and across learning rates → smaller LR. **Test is scored once after configuration
freeze.**

## 6. Experiment matrix

Main matrix on `prepared_final_aug` (EESA + Arabizi), normalized view unless stated:

| Run ID | Arch | Task | Data | View | Chars | LR |
|---|---|---|---|---|---|---|
| scratch_lid_norm | scratch | lid | aug | normalized | off | 3e-4 / 1e-3 |
| scratch_sent_norm | scratch | sentiment | aug | normalized | off | 3e-4 / 1e-3 |
| scratch_lid_char | scratch | lid | aug | normalized | **on** | selected |
| scratch_sent_char | scratch | sentiment | aug | normalized | **on** | selected |
| scratch_lid_raw | scratch | lid | aug | **raw** | off/on | selected |
| scratch_sent_raw | scratch | sentiment | aug | **raw** | off/on | selected |
| xlmr_lid | xlmr | lid | aug | normalized | — | 1e-5 / 2e-5 (`--paired`) |
| xlmr_sent | xlmr | sentiment | aug | normalized | — | 1e-5 / 2e-5 (`--paired`) |
| xlmr_joint | xlmr | joint | aug | normalized | — | 1e-5 / 2e-5 |
| xlmr_lid_raw | xlmr | lid | aug | **raw** | — | selected |
| xlmr_joint_raw | xlmr | joint | aug | **raw** | — | selected |
| bilstm_lid | bilstm | lid | aug | normalized | off | 3e-4 |
| tfidf_sent | tfidf | sentiment | aug | raw | — | fixed |
| scratch_sent_core | scratch | sentiment | **core** | normalized | off | selected |
| xlmr_sent_core | xlmr | sentiment | **core** | normalized | — | selected |
| xlmr_joint_core | xlmr | joint | **core** | normalized | — | selected |

Notes:

- The three `*_core` runs repeat the selected configuration with EESA-only sentiment training
  to measure the contribution of the Lebanese Arabizi data. They are the core ablation, not
  extra hyperparameter search.
- The scratch factorial (2 views × chars on/off) is the required ablation; raw/normalized is
  also checked on the best pretrained model to show whether normalization still helps after
  pretraining. With Arabizi in training, the normalized view changes many more tokens, so this
  ablation is finally meaningful.
- `--paired` only equalizes step counts with the joint schedule; single-task runs still train
  one task. Report total task exposure and compute so the comparison is honest.
- Add a 24-post memorization sanity run and a 256-post-per-task pilot before the full matrix.
- Every sentiment run is scored on both test sources: EESA (in-domain for all) and Lebanese
  Arabizi (zero-shot for `*_core`, in-domain for `*_aug`). Report the two columns separately.
- The augmented sentiment train is NEG-heavy (1,868 / 4,447). If a model over-predicts NEG,
  try inverse-frequency class weights as a documented hyperparameter; select on dev macro-F1.
- Budget: ~8–13 T4 GPU-hours for the augmented matrix, ~14–18 with the core ablations and
  extra seeds; each XLM-R run is ~2–4 min/epoch on a T4, scratch ~1 min/epoch. Record
  measured times, do not trust estimates in the report.

## 7. Evaluation

### 7.1 Metrics

| Task | Primary | Secondary |
|---|---|---|
| LID | token-level macro-F1 (and micro-F1) | per-class P/R/F1, confusion matrix, accuracy |
| Sentiment | post-level macro-F1 (in-domain + external) | per-class P/R/F1, confusion matrix, accuracy, dialect/script slices |
| Normalization | exact-match on gold-normalized words | coverage (fraction changed), character error rate, incorrect changes to already-correct inputs |
| Joint | mean of LID and sentiment dev macro-F1 | both tasks reported separately |

Existing `metrics.py` already produces slices: `all`, `source/*`, `script/*`, `lexical`,
`script/franco`, `script/english_in_arabic`, `dialect/*`, `switch/{within,between,none}`.
Add: `intra_word` slice, sentiment slice by script mix / presence of switches, and per-source
normalization.

### 7.2 Error analysis (report-ready)

- **Switch point**: token F1 for switches within a sentence vs between sentences vs no switch.
- **Script**: Arabic-script tokens vs Franco (Latin-script Arabic) vs English-in-Arabic.
- **Dialect**: Egyptian (EESA) vs unknown (Haifa/Sabty); Sabty has no dialect gold.
- **Direction**: Arabic→English vs English→Arabic confusion pairs.
- **Intra-word**: Sabty `AR EN` tokens vs normal words.
- **Normalization**: top error types (digit substitutions, vowel choices, short-word
  ambiguity, name/English collisions), with before/after examples.
- **Sentiment**: negation, sarcasm, mixed-script posts, emoji-driven positives, EESA vs
  Franco coverage.
- **Cross-dialect transfer**: core (EESA-only) vs augmented (EESA + Arabizi) models on the
  Arabizi test — report the zero-shot vs in-domain gap, per-class results, and the effect of
  the normalization view (this is where raw vs normalized actually changes many tokens). For
  `*_core` runs the Arabizi test is external; for `*_aug` runs it is in-domain.
- **Qualitative**: 2–3 correct and 2–3 failing examples per error category, with the raw post,
  gold tags, predicted tags.
- **Robustness**: dev/test OOV rate and performance on OOV vs in-vocab tokens.

### 7.3 Comparison and reporting

- One table per task: model, params, dev F1, test F1 (macro/micro), runtime/epoch, GPU, peak
  memory, epochs selected.
- Ablation table: raw vs normalized × chars on/off, plus XLM-R raw/normalized check.
- Joint vs separate table: per-task test F1, mean, total compute, exposure.
- Cross-dialect table: EESA test vs Lebanese Arabizi test, per model and per view
  (raw/normalized), for both core and augmented conditions, with the zero-shot vs in-domain
  gap called out.
- Statistical note: report mean ± std over seeds where available; otherwise state single-seed
  limitation.
- Save all predictions (`*_predictions.jsonl`) and `metrics.json` per run for auditability.

## 8. Team annotation (240 posts)

- Sample ~80 posts per stratum: `arabic_english`, `franco_english`, `multiple_scripts`,
  drawn from public posts with `id`, `text`, `source_url`, `group_id`, `stratum`.
- Two annotators label independently: LID per word (`AR/EN/NE/OTHER`), `intra_word`,
  normalization alternatives per word, post sentiment, dialect.
- Third member adjudicates disagreements; keep both passes and the adjudicated file.
- Report Cohen's κ for LID, sentiment, and normalization; rectify shortages before freezing.
- Use `codeswitch.annotation` (`seed` → template → `collect` → `adjudicate` → `agreement`).
- Result: `data/annotation/` gold file merged into test as `source="team"`; this is the only
  source of normalization gold and the external generalization check.
- Start this in parallel with Phase 0; it is the long-lead item.

## 9. Google Drive layout

```
MyDrive/NLP_Option1/
  code/            option1.zip (code + docs + tests, no raw corpora)
  data/            prepared_final/, prepared_final_aug/, source_splits/, eesa/, lexicon/, annotation/, external/
  raw/             haifa/, sabty/, eesa/, astd/        (private, not submitted)
  cache/hf/        HF_HOME (XLM-R weights + tokenizer)
  runs/            one directory per run (best.pt, latest.pt, history, predictions)
  reports/         analysis, figures, final report, slides
  releases/        final zip for submission
```

- Drive is the single source of truth; Colab `/content` is scratch space.
- Never edit data on Drive during a run; freeze the split, then train.
- Raw corpora stay private (Haifa/EESA declare no license); submit only derived splits and
  code.

## 10. Google Colab runbook

1. **Mount and sync**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !cp /content/drive/MyDrive/NLP_Option1/code/option1.zip /content/
   !cd /content && unzip -q option1.zip
   ```
2. **Verify environment**
   ```python
   !python -V
   !nvidia-smi
   import torch; print(torch.__version__, torch.cuda.get_device_name(0))
   ```
   Keep Colab's preinstalled torch (do not install the pinned `torch==2.6.0`; it is not
   available for every local Python, and Colab's CUDA build is already correct). Install only
   the other requirements (`transformers`, `scikit-learn`, `matplotlib`, `regex`, `openpyxl`,
   `pytest`), or use a `requirements-colab.txt` without torch.
3. **Cache the model on Drive**
   ```python
   import os
   os.environ['HF_HOME'] = '/content/drive/MyDrive/NLP_Option1/cache/hf'
   ```
   Pre-download `FacebookAI/xlm-roberta-base` at the pinned revision once; later sessions load
   from Drive.
4. **Data**: copy `prepared_final` from Drive to `/content/option1/data/` (fast local I/O),
   keep `manifest.json` with it; verify hashes before training.
5. **Smoke test**: run pytest, a 24-post memorization run, and a 256-post pilot; inspect dev
   predictions.
6. **Train**: run experiments sequentially into `/content/option1/runs/<run_id>`, then
   `rsync`/`cp -r` each finished run (at least `best.pt`, `latest.pt`, `history`, `metrics`)
   to Drive. Keep `latest.pt` so `--resume` works after a disconnect.
7. **Resume**: re-mount, re-copy code/data, keep the same run directory and spec, run the same
   command with `--resume`; the trainer validates data/spec/seed hashes.
8. **Evaluate**: score dev during training; after freezing choices, score test once:
   ```sh
   python -m codeswitch.evaluate runs/<run>/best.pt --data data/prepared_final \
     --split test --output runs/<run>/test
   ```
9. **Archive**: copy `runs/`, `reports/`, `docs/` to Drive; build the final release zip from
   Drive, excluding raw corpora and HF cache.

Session hygiene: free Colab disconnects after idle time and has a ~12 h ceiling; write
checkpoints every epoch (already atomic), never keep the only copy in `/content`, and record
GPU name + wall-clock per run for the compute table.

## 11. Execution timeline

| Phase | Days | Work | Exit criterion |
|---|---:|---|---|
| 0. Repo + data fixes | 2–3 | default paths, audit fix, EESA converter, `build_final`, manifest, tests | `prepared_final` frozen, tests pass, analysis regenerated |
| 1. Annotation | 4–7 (parallel) | guidelines, 240-post sample, double annotation, adjudication, κ | gold file + κ reported |
| 2. Pilots | 1 | 24-post memorization, 256-post pilot, compute measurement | losses finite, predictions inspected |
| 3. Scratch matrix | 3–4 | LID/sentiment × raw/normalized × chars, LR selection | best scratch configs selected on dev |
| 4. XLM-R matrix | 3–4 | separate LID/sentiment, joint, raw/normalized check | best pretrained configs selected on dev |
| 5. References | 1 | BiLSTM LID, TF-IDF sentiment | dev scores recorded |
| 6. Freeze + test | 1 | configuration freeze, test scoring, bootstrap/seed repeats | one test table per task |
| 7. Analysis + report | 3–4 | error analysis, all charts, simple report, slides, demo | report + slides + demo complete |
| 8. Package | 1 | release zip, README, AI disclosure | submission ready |

Spare capacity: repeat best configs with seeds 43/44 and add the raw-vs-normalized check for
the best pretrained model.

## 12. Team roles (4 members)

Four members, each owning a model/experiment area and a report part. See `../PLAN.md` §11 for
the full contribution rules and report mapping.

| Member | Owns |
|---|---|
| Data + annotation lead | final split, Arabizi import, lexicon review, annotation workflow, IAA, data section |
| Scratch + LID lead | `attention.py`/`models.py` scratch path, ablation matrix, decoder demo, LID analysis |
| Pretrained + joint lead | XLM-R separate + joint runs, tokenizer alignment checks, core runs, compute table |
| Evaluation + infra/demo lead | metrics, slices, error analysis, normalization gold, comparison tables, Drive/Colab, checkpoints/resume, demo notebook, release packaging |

Everyone contributes to experiments, evaluation, and the report; individual discussion is
graded, so each member must be able to explain their runs.

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No team annotations yet | start now; normalization metrics and external test depend on it |
| Dictionary is AI-authored | team review before freezing; report excluded/ambiguous entries |
| EESA official dev used as test | internal stratified dev from train; never tune on test |
| Near-duplicate leakage | drop the 6 EESA train rows; group-aware split check |
| Class imbalance (NE 436, OTHER-heavy EESA) | macro-F1, per-class reporting; no oversampling by default |
| Domain mismatch (Lebanese Arabizi vs Egyptian EESA, Haifa/Sabty unknown) | report per-source slices; core vs augmented ablation; team external test |
| Colab disconnects / 12 h limit | checkpoint each epoch to Drive, `--resume`, sequential runs |
| Torch pin vs Colab | keep Colab torch; use `requirements-colab.txt` |
| Licensing (Haifa/EESA no license) | keep raw corpora private; submit derived data + code only |
| Single seed noise | repeat best configs if time; report mean ± std or state limitation |

## 14. Deliverables checklist

- [ ] `data/prepared_final` frozen with manifest, `analysis.json`, figures.
- [ ] Scratch Transformer from scratch (no `nn.Transformer*`/`nn.MultiheadAttention`).
- [ ] Fine-tuned XLM-R LID + sentiment (separate) and shared-encoder joint model.
- [ ] BiLSTM LID and TF-IDF sentiment references.
- [ ] Raw/normalized and char on/off ablations complete.
- [ ] Dev selection logs, test metrics, predictions, confusion matrices, error slices.
- [ ] Team annotation gold + Cohen's κ + normalization accuracy.
- [ ] Lebanese Arabizi pool (3,196 union+dedup) split 70/15/15; train/dev merged into
      `prepared_final_aug`, test held out.
- [ ] Core (EESA-only) vs augmented (EESA + Arabizi) sentiment ablation on both test sources,
      raw vs normalized.
- [ ] Simple final report (Data, Preprocessing, What we did, Tests and results, Charts,
      Steps) with figures and qualitative examples; covers the eight required topics.
- [ ] Slides, demo notebook, selected weights, README, AI-use disclosure.
- [ ] Clean release zip (no raw corpora, no cache).

## 15. Immediate next actions (Phase 0)

1. Write `scripts/build_final.py`: EESA conversion, 6-row near-dup removal, 10 % internal dev,
   test assembly, team-gold merge hook, manifest + hashes.
2. Write `scripts/import_arabizi.py`: BOM strip, NFC, union+dedupe, label map, near-duplicate
   clustering, 70/15/15 stratified split, pinned Kaggle version + hash,
   `data/external/arabizi_lebanese.jsonl` (3,196 rows with `split`), `source=arabizi_le`,
   `dialect=lebanese`, no LID.
3. Extend `scripts/build_final.py` to emit `prepared_final_aug` by merging the Arabizi
   train/dev rows into the sentiment splits; keep the test file identical in both conditions.
4. Point `train.py` wrapper, `evaluate.py`, `baseline.py`, `audit.py` at
   `data/prepared_final_aug` (primary); keep `--data data/prepared_final` for the core runs.
5. Make the scratch vocabulary cap configurable (use 40k for both core and augmented) instead
   of the hardcoded 20,000 in `encoding.py`.
6. Fix `audit.plot_data` for the current manifest schema.
7. Regenerate `reports/data_analysis/` on both conditions (including the Arabizi pool);
   verify byte-identical `build_final.py` / `import_arabizi.py` reruns.
8. Run the full test suite; freeze both splits; start the annotation sample and the Colab
   notebook (`colab/01_OPTION1.ipynb`) while the first pilot trains.
