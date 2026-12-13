# PLAN — Option 1: Cross-Lingual Code-Switching Analyzer

**Status:** Phase 0 data, converters, and demo scaffolding complete; the team annotation sample and first Colab pilot are next.
**Team:** 4 members.
**Training environment:** Google Colab (GPU), code hosted on GitHub.
**This file is the master plan.** It contains the full project plan, the data design, the
experiment matrix, the evaluation plan, the Colab/GitHub workflow, and the final report plan.
`docs/PROJECT_PLAN.md` is kept only as the long-form reference; if the two disagree, **this
file wins**.

> **The frozen manifests are the authority.** §4.3 is generated from
> `data/prepared_final/` and `data/prepared_final_aug/` by `scripts/analyze_final.py`; the
> pre-freeze analysis in `reports/data_analysis/planned/` is kept only for comparison. Any new
> corpus or split change must re-freeze both manifests and re-run the analysis before the
> report.

---

## Contents

0. [Project identity and links](#0-project-identity-and-links)
1. [Assignment requirements](#1-assignment-requirements)
2. [What we are building](#2-what-we-are-building)
3. [Current state (verified)](#3-current-state-verified)
4. [Data](#4-data)
5. [Preprocessing](#5-preprocessing)
6. [Final split design (freeze this)](#6-final-split-design-freeze-this)
7. [Models: layers, parameters, and rationale](#7-models-layers-parameters-and-rationale)
8. [Experiment matrix](#8-experiment-matrix)
9. [Evaluation](#9-evaluation)
10. [Team annotation (240 posts)](#10-team-annotation-240-posts)
11. [Team roles (4 members)](#11-team-roles-4-members)
12. [Repository and GitHub workflow](#12-repository-and-github-workflow)
13. [Google Drive layout](#13-google-drive-layout)
14. [Google Colab runbook](#14-google-colab-runbook)
15. [Execution timeline / project steps](#15-execution-timeline--project-steps)
16. [Final report (simple, written last)](#16-final-report-simple-written-last)
17. [Streamlit chat demo (final test UI)](#17-streamlit-chat-demo-final-test-ui)
18. [Multilingual rendering layer (Arabic / Arabizi / English)](#18-multilingual-rendering-layer-arabic--arabizi--english)
19. [Risks and mitigations](#19-risks-and-mitigations)
20. [Deliverables checklist](#20-deliverables-checklist)
21. [Decisions log](#21-decisions-log)
22. [Immediate next actions (Phase 0)](#22-immediate-next-actions-phase-0)

---

## 0. Project identity and links

| Item | Value |
|---|---|
| Course project | NLP final project — **Option 1** |
| Project name | Cross-Lingual Code-Switching Analyzer |
| GitHub repository | https://github.com/ezzeldinmm/Cross-Lingual-Code-Switching-Analyzer |
| Repo state at planning time | public, 1 commit, only `README.md`; code is still local in `option1/` |
| Repository root convention | treat the local `option1/` directory as the repository root |
| Compute | Google Colab (T4 GPU); code cloned from GitHub, data + checkpoints on Google Drive |
| Local machine note | local Python 3.14 is incompatible with pinned `torch==2.6.0` → **all training on Colab** |
| Assignment PDF | `NLP_Final_Project.pdf` (course handout, Option 1) |

The GitHub repository is the single source of truth for **code and docs**. Google Drive is the
single source of truth for **data, checkpoints, and run artifacts**. Raw corpora and model
weights are never committed to git.

---

## 1. Assignment requirements

### 1.1 Required approaches (all three must be implemented and compared)

| # | Approach | What "from scratch" means |
|---|---|---|
| A | Transformer encoder from scratch | own multi-head attention and encoder blocks; **no** `nn.Transformer*`, **no** `nn.MultiheadAttention`; own vocabulary; no pretrained weights |
| B | Fine-tuned XLM-R, separate models | one XLM-R for LID, a second XLM-R for sentiment; XLM-R tokenizer |
| C | Shared-encoder multitask | one XLM-R encoder with LID and sentiment heads trained jointly |

Plus two supporting references required by the run matrix:

- TF-IDF + logistic regression for sentiment;
- a BiLSTM for LID.

### 1.2 Required ablations

- **raw vs Franco-normalized** input;
- **character features on/off**.

### 1.3 Required error analysis

- switch point: within-sentence vs between-sentence vs no switch;
- script: Arabic vs Franco vs English-in-Arabic;
- dialect where available;
- quantitative table **plus** qualitative examples.

### 1.4 Assignment notes

- The assignment also asks for a **decoder**: the repo already has `DecoderBlock` /
  `ScratchTransformer`, but the taggers are encoder-only because they predict labels, not
  sequences. We therefore include a small **normalization seq2seq / decoder demonstration**
  (causal masked self-attention + encoder cross-attention) so the requirement is visibly met
  without changing the main tasks. Architecture, layer count (2 encoder + 2 decoder blocks), and
  exact parameters (**11,206,210**) are in §7.2.
- **Contribution rule:** no member may claim only "visualization", "evaluation", or
  "writing/presentation". Every member must own model/experiment work (see Section 11).
- Graded items: code, experiments/evaluation, clean repository, presentation, individual
  discussion, final report.
- **AI-use disclosure** is required and must describe actual AI assistance.
- The final report must cover the required topics (see Sections 15–16 for the simple layout
  that still maps onto the required eight headings).

---

## 2. What we are building

A system that takes a social-media post and returns:

1. a language tag for every original word (`AR`, `EN`, `NE`, `OTHER`);
2. a normalized spelling for every word (Franco/Arabizi → Arabic script);
3. one sentiment label for the post (`POS`, `NEU`, `NEG`);
4. **in the demo only**, three deterministic “full wording” views of the same post — Arabic
   script, Arabizi, and English — from the LID + normalization outputs plus a small glossary
   (see §18). These are **views, not model outputs**; the three-model comparison is unchanged.

Design principles:

- predictions are made on the **original word index**, never on subwords;
- the same model can be scored on LID, sentiment, and normalization without re-tokenizing;
- three architectures and two references are compared on identical splits;
- test sets are touched **once**, after configuration freeze.

---

## 3. Current state (verified)

| Item | Status |
|---|---|
| Source corpora downloaded and revision-pinned | done |
| `data/source_splits/{train,dev,test}.jsonl` | done (Haifa + Sabty) |
| `data/eesa/{train,dev}.jsonl` | done (EESA train/dev) |
| `data/prepared_franco750` | pre-freeze builder; kept for the lexicon and audit history |
| `data/prepared_final` + `data/prepared_final_aug` | **done, frozen** (shared dev/test) |
| `data/external/arabizi_lebanese.jsonl` | **done, frozen** (3,196 rows, group-aware split) |
| Data analysis report + CSVs | done for the frozen splits (`reports/data_analysis/final/`) |
| Models, training loop, metrics, evaluate, baselines, audit | done |
| Tests | 21 pass + 1 optional tokenizer-snapshot skip locally |
| Final 3-way split | **done** (`build_final.py`, both conditions) |
| EESA CSV → JSONL script | **done** (`scripts/import_eesa.py`, byte-identical rebuild) |
| Team annotation sample | **empty** (`data/annotation/`) |
| Trained checkpoints / test results | **none** |
| Colab notebook | not written (only `kaggle/01_OPTION1_MANUAL.ipynb`) |
| Local training | blocked by Python 3.14 vs pinned torch 2.6.0 → Colab only |
| `docs/REPORT.md` | **stale**: references ASTD and has no EESA; rewrite from final results |
| `docs/EXPERIMENTS.md` | companion doc, but predates core/augmented conditions; update |

Phase 0 fixes completed:

1. `train.py`, `evaluate.py`, `baseline.py`, `audit.py` now default to
   `data/prepared_final_aug`; `--data data/prepared_final` runs the core condition.
2. `audit.plot_data` works with the new manifests (they keep the `counts[source][split]`
   schema).
3. `encoding.py` now pads the 40,002-word / 2,050-character tables instead of the old 20,000
   cap, so scratch parameters are identical in both conditions.
4. `scripts/import_arabizi.py` and `scripts/build_final.py` freeze both conditions with
   manifests and hashes.
5. `requirements-colab.txt`, `requirements-demo.txt`, and `.gitignore` added.

Remaining Phase 0 items: the team annotation sample and the first Colab pilot. Local training
stays blocked (Python 3.14 vs pinned torch), so training runs on Colab; the converters, frozen
splits, Streamlit/render code, and their tests are complete.

---

## 4. Data

### 4.1 Sources

| Source | Task | Posts train/dev/test | Notes |
|---|---|---|---|
| HaifaCLG Arabizi | word LID | 2,055 / 255 / 255 | Arabizi/Franco, 6 original labels; `Shared`/`Arabizi`/`French` mapped into our 4 tags |
| CSabty Arabic–English | word LID | 1,947 / 245 / 249 | Arabic + English + intra-word switches (`AR EN`), `NE.AR` / `NE.EN` |
| EESA | post sentiment | 2,461 / 818 / — | Egyptian Arabic, 3 classes; no LID labels |
| Kaggle Lebanese Arabizi (Raïdy & Harmanani, 2023) | sentiment (train + test) | 3,196 (union) | CC0; Lebanese Franco + English/French; no LID labels; 2-agreement |

Licensing notes:

- Sabty corpus: MIT.
- ASTD: GPL-2.0 (no longer the main sentiment source).
- Haifa and EESA: no license declared → keep raw corpora private and submit only derived
  splits + code.
- Kaggle Lebanese Arabizi: CC0; raw tweets are still third-party content, so keep raw text out
  of any public release if we want to be conservative.

### 4.2 Verified statistics (current `data/prepared_franco750`, pre-final)

These are the numbers of the split that exists today, kept for continuity. They will be
replaced by the frozen `prepared_final*` manifests; the planned final numbers are in §4.3.

| Split | Posts | Tokens | LID labels | Sentiment |
|---|---:|---:|---|---|
| train | 6,463 | 84,027 | AR 20,745 · EN 18,295 · OTHER 8,257 · NE 436 | POS 1,091 · NEU 776 · NEG 594 |
| dev | 1,318 | 17,509 | AR 2,763 · EN 2,207 · OTHER 960 · NE 43 | POS 363 · NEU 258 · NEG 197 |

- Scripts, train: latin 39,022 · arabic 32,299 · other 12,572 · mixed 134.
- Lengths (tokens): Haifa p50 9 / max 166 · Sabty p50 7 / max 203 · EESA p50 11 / max 190.
  Only 3 Haifa, 6 Sabty, 2 EESA posts exceed 128 tokens → windowing handles them.
- Switch points, train: Haifa 491 posts with AR+EN, 1,046 within-sentence, 16 between;
  Sabty 836 posts with AR+EN, 2,623 within-sentence, no document-boundary information.
- Dev OOV token rate: Haifa 25.9 % · Sabty 28.7 % · EESA 21.9 %.
- Lexicon: 750 Franco candidates → 734 included, 3 short/ambiguous, 13 English/name
  collisions; 318 keys contain digits. Changed occurrences train: Haifa 391 · Sabty 1,321 ·
  EESA 10.
- Near-duplicate EESA train/dev pairs (sim 0.83–0.92): `eesa-train-1402, 1586, 1622, 1684,
  2211, 2440` → remove the train side before freezing test.
- Quality flags: emoji (Haifa 306, Sabty 541, EESA 819), Arabic diacritics, tatweel,
  elongation 3+, direction controls. Kept but reported; no silent deletion.

### 4.3 Frozen final splits — computed statistics

These numbers were produced by `scripts/analyze_final.py` **from the frozen manifests** in
`data/prepared_final` and `data/prepared_final_aug`, after `scripts/import_arabizi.py` and
`scripts/build_final.py` ran. Output: `reports/data_analysis/final/analysis.json` + CSVs +
`dataset_overview.png`. The provisional pre-freeze analysis is kept in
`reports/data_analysis/planned/` for comparison; it is not used in the report.

The post counts, label counts, and core-train token totals match the plan exactly. The
group-aware Arabizi split reassigns 40 near-duplicate rows, so the Arabizi train/dev/test token
totals (and therefore the augmented-train and shared dev/test token totals) differ slightly from
the provisional row-level split. Post counts and label counts do not move.

**Totals per condition**

| Condition | Split | Posts | Tokens | Word types (casefold, raw) | Sentiment POS·NEU·NEG | LID AR·EN·OTHER·NE |
|---|---|---:|---:|---:|---|---|
| Core (EESA only) | train | 6,212 | 80,236 | 22,459 | 981 · 694 · 535 | 20,745 · 18,295 · 8,257 · 436 |
| Core | dev | 1,224 | 14,963 | 6,770 | 210 · 170 · 344 | 2,763 · 2,207 · 960 · 43 |
| Core | test | 1,802 | 22,928 | 9,303 | 464 · 351 · 483 | 2,537 · 2,125 · 1,011 · 83 |
| Augmented (EESA+Arabizi) | train | 8,449 | 105,949 | 29,508 | 1,452 · 1,127 · 1,868 | same LID |
| Augmented | dev | 1,224 | 14,963 | 6,770 | identical to core dev | identical |
| Augmented | test | 1,802 | 22,928 | 9,303 | identical to core test | identical |

**LID sources** (`OOV` = casefold dev/test tokens missing from the train vocabulary)

| Split | Source | Posts | Tokens | Types | AR | EN | OTHER | NE | OOV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | Haifa | 2,055 | 23,809 | 7,560 | 5,834 | 13,356 | 4,619 | 0 | — |
| train | Sabty | 1,947 | 23,924 | 9,036 | 14,911 | 4,939 | 3,638 | 436 | — |
| dev | Haifa | 255 | 3,328 | 1,717 | 1,033 | 1,727 | 568 | 0 | 19.5 % |
| dev | Sabty | 245 | 2,645 | 1,621 | 1,730 | 480 | 392 | 43 | 23.3 % |
| test | Haifa | 255 | 2,605 | 1,349 | 660 | 1,435 | 510 | 0 | 19.6 % |
| test | Sabty | 249 | 3,151 | 1,860 | 1,877 | 690 | 501 | 83 | 23.3 % |

**Sentiment sources** (`changed` = tokens rewritten by the Franco→Arabic lexicon)

| Condition | Split | Source | Posts | Tokens | POS | NEU | NEG | changed |
|---|---|---|---|---:|---:|---:|---:|---:|
| Core / Aug | train | EESA | 2,210 | 32,503 | 981 | 694 | 535 | 9 |
| Aug only | train | Arabizi | 2,237 | 25,713 | 471 | 433 | 1,333 | 788 |
| both | dev | EESA | 245 | 3,694 | 109 | 77 | 59 | 1 |
| both | dev | Arabizi | 479 | 5,296 | 101 | 93 | 285 | 161 |
| both | test | EESA | 818 | 11,536 | 363 | 258 | 197 | 5 |
| both | test | Arabizi | 480 | 5,636 | 101 | 93 | 286 | 173 |

**Lebanese Arabizi pool**

| Split | Posts | Tokens | POS | NEU | NEG | changed | p50 / p90 / p99 / max tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 2,237 | 25,713 | 471 | 433 | 1,333 | 788 (616 posts) | 9 / 23 / 44 / 84 |
| dev | 479 | 5,296 | 101 | 93 | 285 | 161 (128 posts) | 8 / 21 / 44 / 53 |
| test | 480 | 5,636 | 101 | 93 | 286 | 173 (137 posts) | 10 / 22 / 37 / 59 |
| pool | 3,196 | 36,645 | 673 | 619 | 1,904 | 1,122 (881 posts, 27.6 %) | 9 / 22 / … / 84 |

**Vocabulary, scripts, normalization, length**

| Item | Core | Augmented |
|---|---:|---:|
| Fitted word vocabulary (normalized, exact strings) | **23,442** | **31,094** |
| Fitted word vocabulary (normalized, casefold) | 22,332 | 29,352 |
| Character vocabulary | **495** | **557** |
| Table capacity (parameter parity) | 40,002 words / 2,050 chars | same tables |
| Exact-case dev / test OOV | 29.3 % / 27.3 % | **21.9 % / 21.9 %** |
| Train scripts: latin / arabic / other / mixed | 38,360 / 29,808 / 11,937 / 131 | 60,452 / 29,822 / 15,544 / 131 |
| Lexicon-changed tokens (train) | 1,721 (2.14 %) in 979 posts | 2,509 (2.37 %) in 1,595 posts |
| Token length p50 / p90 / p99 / max | 9 / 26 / 67 / 203 | 9 / 26 / 67 / 203 |

**Switch structure**

| Split | Posts with AR+EN | Within-sentence switches | Between-sentence switches | Haifa between-post AR↔EN transitions |
|---|---:|---:|---:|---:|
| train | 1,327 | 3,669 | 16 | 264 |
| dev | 171 | 426 | 1 | 35 |
| test | 165 | 423 | 0 | 38 |

- Haifa is the only source with multiple sentences: 40 train / 4 dev / 1 test multi-sentence
  posts. Sabty is one sentence per record and has no document-boundary information.
- Between-sentence test support is **0**, so the between-sentence slice cannot be a headline
  number. We add the **Haifa between-post transition** slice (264/35/38) instead.

**Quality flags (train posts)**

| Flag | Core | Augmented |
|---|---:|---:|
| Emoji | 1,600 | 1,948 |
| Arabic diacritics | 80 | 80 |
| Tatweel | 25 | 25 |
| Elongation (3+ repeats) | 760 | 1,193 |
| Direction controls | 73 | 73 |

**Arabizi `highlight` metadata** (one label per post; sums to 3,196): `None` 2,684 ·
Foul language 117 · Sarcasm 114 · Joke 114 · Bullying 61 · Saying 34 · Courtesy words 34 ·
Known fact 21 · Sectarianism 14 · Sexism 2 · Racism 1. Slices with fewer than 30 posts are
reported qualitatively only.

### 4.4 What the analysis tells us (and what it changes)

1. **Augmentation changes sentiment only.** Arabizi rows have `lid=None`, so LID stays
   4,002/500/504 train/dev/test. Every core-vs-augmented difference is therefore a sentiment
   training-data effect, which is exactly the ablation we want.
2. **Sentiment is NEG-heavy after augmentation.** NEG is 24.2 % of core train, 42.0 % of
   augmented train, and 37.2 % of test. This is why selection uses macro-F1 averaged over
   sources and why we pre-commit to one inverse-frequency variant.
3. **Augmentation closes the OOV gap.** Exact-case dev/test OOV falls from 29.3 %/27.3 %
   (core) to 21.9 %/21.9 % (augmented). Character features should therefore matter most in the
   core condition; we expect the char-on/off gap to be larger for core than for augmented.
4. **Normalization finally has signal.** The lexicon changes only 9 EESA train tokens but 788
   Arabizi train tokens (1,122 over the pool). Raw-vs-normalized is no longer a no-op for
   sentiment, and the effect should be larger for augmented than for core.
5. **Arabizi is overwhelmingly Latin-script.** 85.7 % of pool tokens are Latin (31,407 of
   36,645), with only 19 Arabic-script tokens. The model must handle Franco digits (`2/3/5/7/9`)
   and transliteration, not just Arabic script.
6. **Switch statistics are thin at the between-sentence level.** Within-sentence support is
   healthy (3,669 train / 423 test), but between-sentence test support is 0. We keep the slice
   for the train/dev analysis and report the between-post Haifa slice (264/35/38) as the
   reportable between-context number, with support counts and confidence intervals.
7. **Length is bounded.** p99 is 67 tokens and only ~11 posts exceed 128 tokens, so the
   128-word window covers almost everything and windowing is a safety net rather than a design
   choice.
8. **Quality flags are content, not noise.** Emoji appear in 1,948 augmented train posts and
   elongation in 1,193; we keep them (no destructive cleaning) and report their effect on
   sentiment slices.
9. **Leakage risk is low.** Six EESA train rows are removed as near-duplicates. The Arabizi
   near-duplicate audit finds 12 non-singleton clusters (40 rows, 135 pairs), all same-label;
   the group-aware split is exactly 2,237/479/480 with zero cluster crossings. The only
   cross-split exact text is the trivial `hahahaha` (Haifa train vs Arabizi dev), recorded in
   the manifest and excluded from any claim.
10. **Error slices are feasible.** Sarcasm, joke, and foul-language have 114/114/117 posts,
    enough for per-slice reporting; racism/sexism/sectarianism are too rare for metrics and are
    used only as qualitative examples.

### 4.5 Report charts to regenerate

Regenerate `scripts/analyze_final.py` on the **frozen** splits and keep:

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

---

## 5. Preprocessing

### 5.1 Core principles

- **One coordinate system.** Every word is the unit; we keep `surface`, `start`, `end`,
  `sentence_id`, `script`. Predictions and gold are compared on the original word index, never
  on subwords.
- **No destructive cleaning.** We do not delete emoji, diacritics, mentions, or URLs. We
  normalize Unicode (NFC) and expose the raw surface; cleaning would erase the code-switching
  signal the project is about.
- **Two text views.** `raw` = NFC surface forms; `normalized` = same tokens with the project
  lexicon applied (`view()`), so alignment is unchanged and normalization cannot move labels.
- **Train-only fitting.** Vocabulary, lexicon decisions, and hyperparameters are fit on train;
  dev selects; test is touched once.

### 5.2 Pipeline steps

1. Fetch pinned corpora (`data.fetch`, revisions recorded in manifests).
2. Source adapters → unified JSONL:
   - Haifa: `0→AR, 1→EN, 2→OTHER[French], 3→AR, 4→OTHER[Shared], 5→OTHER`;
   - Sabty: `AR` / `EN` / `OTHER`; mixed tags → `OTHER` + `intra_word=True`; `NE.*` → `NE`;
   - EESA: post text + sentiment, tokens unlabeled;
   - Arabizi: post text + sentiment + `highlight`, tokens unlabeled.
3. Tokenize with the project regex: URLs, @mentions/#hashtags, letters+marks+digits+`_`,
   inner apostrophes, sentence boundaries (`.!?؟…。！`). Record offsets and sentence IDs.
4. NFC; compute `script` per token (arabic/latin/other/mixed).
5. Build splits with deduplication and grouping (Section 6).
6. Fit lexical vocab on **train only**: 40,000 real words → 40,002 rows with `<PAD>=0` and
   `<UNK>=1`; 2,048 real characters → 2,050 rows; words truncated to 32 characters for the
   character CNN. Realized vocabularies are far below the cap (23,442/31,094 words, 495/557
   chars), so the table is padded and identical in both conditions.
7. Encode for models:
   - scratch/BiLSTM: word ids, optional char ids, windows of 128 words;
   - XLM-R: word list → subwords (`is_split_into_words=True`), label on the **first
     subword**, other subwords `-100`; windows of 128 subwords including `<s>`/`</s>`;
     pathological words (>126 pieces) → `<unk>`.
8. Collate: pad ids with PAD, mask, char tensor, per-post owner index for sentiment pooling,
   `IGNORE=-100` for missing labels.
9. Post-level sentiment comes from mean-pooling the token states of all windows of a post.

### 5.3 Normalization lexicon

- Input: `data/lexicon/Option1_Words.xlsx` (750 candidates) → `lexicon.json` (734 applied).
- The dictionary was AI-assisted; **team review is mandatory** before final numbers. Priority
  fixes: 6 non-Arabic rewrites (`fady→فاضي`, `seif→صيف`, `ana→أنا`, …), 3 short ambiguous
  keys, 13 English/name collisions, 318 digit-containing keys.
- Keep `franco_pairs.csv` as the auditable decision log (included/excluded + reason).
- Normalization is evaluated only on team-annotated words with `gold_normalization`.

---

## 6. Final split design (freeze this)

Two sentiment conditions share the **same dev and test files**; only the sentiment training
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
- Re-run `scripts/build_final.py` and `scripts/analyze_final.py` and the full test suite on both
  conditions; verify byte-identical reruns from the frozen inputs.
- Main sentiment runs use `prepared_final_aug`; the selected configuration is repeated on
  `prepared_final` to measure the effect of adding Arabizi. LID runs use
  `prepared_final_aug` (the extra sentiment rows are filtered out, so the LID training set is
  unchanged).

Artifacts: `data/prepared_final{,_aug}/{train,dev,test}.jsonl`, `lexicon.json`, `manifest.json`,
`normalization_train.jsonl`, `franco_pairs.csv`, `data/external/arabizi_lebanese.jsonl`.

### 6.1 Lebanese Arabizi source and split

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
| train | 2,237 | 25,713 | 1,333 NEG / 471 POS / 433 NEU |
| dev | 479 | 5,296 | 285 NEG / 101 POS / 93 NEU |
| test | 480 | 5,636 | 286 NEG / 101 POS / 93 NEU |

Why it matters:

- It is almost entirely **Latin-script Franco** (31,407 latin / 19 arabic / 5,219 other
  tokens), i.e. the script the project must handle.
- The project lexicon changes **1,122 tokens (3.06 %) in 881 posts (27.6 %)** — compared with
  only 10 changed tokens in the whole EESA train split. This makes the normalization ablation
  measurable on sentiment.
- OOV against the core train vocabulary is **44.1 % dev / 44.8 % test** before augmentation, so
  it stresses character features and the scratch model's `<UNK>` handling; after augmentation
  the scratch vocabulary covers the Arabizi training types.
- One trivial cross-source exact text (`hahahaha`) appears in Haifa train and Arabizi dev; it is
  recorded in the manifest and excluded from any claim.

Rules:

- `train` and `dev` are merged into `prepared_final_aug`; `test` is held out in both
  conditions. Core models see the Arabizi test as a **zero-shot external** set; augmented
  models see it as a **held-out in-domain** set.
- Report EESA and Arabizi test results separately, plus the combined macro-F1 as a secondary
  number. Never merge them into one headline number.
- Store the pool as `data/external/arabizi_lebanese.jsonl` with `source="arabizi_le"`,
  `dialect="lebanese"`, sentiment labels, `highlight` metadata, no LID; add a manifest with
  the Kaggle version, file hashes, and the split assignment.
- The Arabizi rows have `lid=None`; the trainer's `labeled()` filter excludes them from LID
  supervision automatically.
- Report the `highlight` column slices (sarcasm, joke, foul language) in the error analysis.

Verification already performed on this pool:

- union+dedupe = 3,196 unique texts, zero label conflicts;
- 36,645 tokens, p50 9 / p90 22 / max 84 tokens per post;
- 14.9 % of tokens contain Arabizi digits (`2/3/5/7/9`); 1,441 mentions, 280 hashtags, 8 URLs;
  emoji appear in 1,809 posts;
- a TF-IDF cosine ≥ 0.9 near-duplicate dry run found only 23 pairs / 19 groups / 41 rows, so
  group-aware splitting moves the 70/15/15 totals by < 1 % (≈ 2,237 / 483 / 476). The exact
  counts will be regenerated by `scripts/import_arabizi.py`.

---

## 7. Models: layers, parameters, and rationale

All models share the same `AnalyzerModel` output design:

- **LID** is a linear classifier over every word position (`4` classes: AR, EN, NE, OTHER).
- **Sentiment** is a linear classifier over a post-level vector (`3` classes: POS, NEG, NEU).
- Loss is cross-entropy with `-100` ignored for missing labels. The joint loss is the mean of
  the two task losses with equal task weights and balanced step counts.
- Only the sentiment task is trained on EESA/Arabizi, and only the LID task on Haifa/Sabty;
  each source contributes where it has labels.

### 7.1 Model A — scratch Transformer (LID, sentiment, joint)

Implementation: `src/codeswitch/attention.py` (`MultiHeadAttention`, `PositionEncoding`,
`EncoderBlock`) and `src/codeswitch/models.py` (`ScratchEncoder`, `AnalyzerModel`). **No**
`nn.Transformer*`, **no** `nn.MultiheadAttention`, **no** pretrained weights.

| # | Component | Configuration | Parameters |
|---|---|---|---:|
| 1 | Word embedding | 40,002 × 128, `padding_idx=0` | 5,120,256 |
| 2 | Positional encoding | sinusoidal, limit 128, added to embeddings | 0 |
| 3 | Encoder block 1 | 4-head self-attention (4 × 128×128) + FFN 128→256→128 + 2 LayerNorm, post-LN, ReLU, dropout 0.1 | 132,480 |
| 4 | Encoder block 2 | identical | 132,480 |
| 5 | LID head | Linear 128→4 | 516 |
| 6 | Sentiment head | Linear 128→3 | 387 |
| 7 | Char CNN (optional) | 2,050×24 embedding → Conv1d(24→48, k=3) → ReLU → max-pool → Linear 48→128 (no bias) | 58,848 |

Block breakdown: attention `4×(128×128+128)=66,048`; FFN `(128×256+256)+(256×128+128)=65,920`;
two LayerNorms `512` → **132,480**. Positional encoding is parameter-free.

| Variant | LID | Sentiment | Joint |
|---|---:|---:|---:|
| Scratch | 5,385,732 | 5,385,603 | **5,386,119** |
| Scratch + char | 5,444,580 | 5,444,451 | **5,444,967** |

### 7.2 Model A′ — scratch Transformer encoder–decoder (normalization demo)

The assignment mentions a decoder, but LID and sentiment are **labeling** tasks: they map a
sequence to word tags or one post label, so the main models use only the encoder. To show the
decoder explicitly, we add a small sequence-to-sequence **normalization demo**: source = raw
Franco/Arabizi word sequence, target = normalized Arabic word sequence. It is a demonstration,
not a headline result, and it is not used by the LID/sentiment models.

Implementation: `ScratchTransformer` in `src/codeswitch/attention.py` (own `DecoderBlock` with
masked self-attention + encoder cross-attention; no `nn.Transformer*`).

| # | Component | Configuration | Parameters |
|---|---|---|---:|
| 1 | Shared token embedding | 40,002 × 128, `padding_idx=0` (source and target) | 5,120,256 |
| 2 | Positional encoding | sinusoidal, limit 512, added to embeddings | 0 |
| 3 | Encoder block ×2 | 4-head self-attention + FFN 128→512→128 + 2 LayerNorm | 198,272 each → 396,544 |
| 4 | Decoder block ×2 | masked self-attention + cross-attention + FFN 128→512→128 + 3 LayerNorm | 264,576 each → 529,152 |
| 5 | Output projection | Linear 128→40,002 | 5,160,258 |
| | **Total** | | **11,206,210** |

Block breakdown: self-attention `4×(128×128+128)=66,048`; cross-attention `66,048`; FFN
`(128×512+512)+(512×128+128)=131,712`; encoder norms `512`, decoder norms `768`. With FFN 256
(the tagger width) the total is 10,943,042; the demo keeps 512 because generation benefits from
more capacity.

Forward pass:

1. `memory = encoder(source)` — bidirectional self-attention over the raw word sequence.
2. Decoder input = target shifted right; mask = lower-triangular **and** target padding.
3. Each decoder block does masked self-attention → cross-attention over `memory` (source mask)
   → FFN, all with residual + LayerNorm.
4. Output projection → softmax over the vocabulary at every target position.

Training and evaluation:

- Pairs come from the frozen lexicon plus team-normalized words: `(raw tokens, normalized
  tokens)`, with identity pairs for already-correct tokens (teaches copying).
- Token cross-entropy with `-100` on padding; teacher forcing; AdamW lr 3e-4; batch 16;
  ≤20 epochs; early stop on dev exact-match.
- Report token accuracy, exact-match on held-out pairs, character error rate, and the rate of
  incorrect changes to already-correct tokens.
- The data is small, so this is reported as a **decoder demonstration**; the lexicon remains the
  normalization view used by all analyzers and the Streamlit demo.

### 7.3 Reference A2 — BiLSTM (LID)

The required recurrent reference. Same word embedding and heads; the encoder is one
bidirectional LSTM layer (hidden 64 per direction → 128 output) with no position encoding.

| # | Component | Configuration | Parameters |
|---|---|---|---:|
| 1 | Word embedding | 40,002 × 128 | 5,120,256 |
| 2 | BiLSTM | input 128, hidden 64/direction, 1 layer, packed sequences | 99,328 |
| 3 | LID head / sentiment head | Linear 128→4 / 128→3 | 516 / 387 |
| 4 | Char CNN (optional) | same as the scratch model | 58,848 |

| Variant | LID | Sentiment | Joint |
|---|---:|---:|---:|
| BiLSTM | 5,220,100 | 5,219,971 | **5,220,487** |
| BiLSTM + char | 5,278,948 | 5,278,819 | **5,279,335** |

### 7.4 Model B — fine-tuned XLM-R, separate models (LID and sentiment)

`FacebookAI/xlm-roberta-base` at pinned revision
`e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`. One full model for LID, a **second** full model for
sentiment. LID is word-aligned: one label per original word on its first subword, `-100` on the
remaining subwords.

| # | Component | Configuration | Parameters |
|---|---|---|---:|
| 1 | Word embeddings | 250,002 × 768 | 192,001,536 |
| 2 | Position embeddings | 514 × 768 | 394,752 |
| 3 | Token-type embeddings + LayerNorm | 2 × 768 + 768×2 | 3,072 |
| 4 | Encoder layers ×12 | 12-head self-attention (head dim 64) + FFN 768→3,072→768 + 2 LayerNorm | 7,087,872 each → 85,054,464 |
| 5 | LID head | Linear 768→4 | 3,076 |
| 6 | Sentiment head | Linear 768→3 | 2,307 |

| Variant | Parameters |
|---|---:|
| XLM-R encoder (no task head) | 277,453,824 |
| XLM-R + LID head | 277,456,900 |
| XLM-R + sentiment head | 277,456,131 |
| **Separate pair (two checkpoints)** | **554,913,031** |

### 7.5 Model C — shared-encoder multitask (LID + sentiment)

One XLM-R encoder, both heads, trained jointly with paired task batches. Encoder and heads are
identical to §7.4; only one copy of the encoder is stored.

| Component | Parameters |
|---|---:|
| XLM-R encoder | 277,453,824 |
| LID head | 3,076 |
| Sentiment head | 2,307 |
| **Joint model total** | **277,459,207** |

### 7.6 Reference — TF-IDF + logistic regression (sentiment)

Word 1–2 grams, `min_df=2`, `LogisticRegression(max_iter=500, random_state=42)`. Trained on the
raw word surface joined with spaces (no normalization).

| Condition | TF-IDF features | Parameters (features × 3 classes + 3 biases) |
|---|---:|---:|
| Core | 3,899 | 11,700 |
| Augmented | 6,815 | 20,448 |

### 7.7 Parameter and memory budget

Train state is a conservative estimate: fp32 weights + gradients + Adam first/second moments
(≈ 4 × parameters × 4 bytes). The T4 has 16 GB.

| Model | Parameters | fp32 weights | Approx. train state |
|---|---:|---:|---:|
| Scratch (joint) | 5,386,119 | 21.5 MB | ~65 MB |
| Scratch + char (joint) | 5,444,967 | 21.8 MB | ~65 MB |
| Scratch encoder–decoder (normalization demo) | 11,206,210 | 44.8 MB | ~134 MB |
| BiLSTM (joint) | 5,220,487 | 20.9 MB | ~63 MB |
| XLM-R (joint) | 277,459,207 | 1.11 GB | ~3.3 GB |
| XLM-R separate (2 checkpoints) | 554,913,031 | 2.22 GB | ~6.7 GB total (~3.3 GB per run) |
| TF-IDF + LR | 11,700 / 20,448 | < 0.1 MB | negligible |

### 7.8 Why these design choices

- **Scratch width 128, 2 blocks, 4 heads, FFN 256, dropout 0.1.** This is ~5.4M parameters and
  trains in about one minute per epoch on a T4, so the full ablation matrix is affordable. Two
  blocks give two rounds of cross-token mixing, which is enough for token tagging and short-post
  sentiment; head dim 32 keeps attention cheap. FFN 256 is 2× the width, the usual ratio.
- **Post-LN blocks with ReLU.** The simplest textbook residual block; stable here with dropout
  0.1 and gradient clipping at 1.0.
- **Sinusoidal positions.** Zero parameters, nothing extra to overfit, and exactly covers the
  128-word window. Learned positions would add a table and another thing to tune.
- **Char CNN only 59k parameters.** Franco/Arabizi words are productive and OOV-heavy
  (22–29 % exact-case OOV), and digits encode Arabic letters (`7`≈ح, `3`≈ع, `9`≈ص). A 3-gram
  character view generalizes to unseen spellings. Because it is small, the char-on/off ablation
  isolates the feature instead of confounding it with capacity.
- **BiLSTM as the recurrent reference.** Same embedding and heads as the scratch model, so the
  only difference is ordered recurrence vs self-attention. It answers whether attention is
  actually needed for LID.
- **Encoder-only for the analyzers, encoder–decoder only for the demo.** LID and sentiment
  predict labels, so a decoder would add cost without changing the output. The normalization
  demo is the one place where generation is the task, and it uses the full encoder–decoder to
  show masked self-attention and cross-attention explicitly.
- **XLM-R base, not large.** 278M parameters, 12 layers, 768 hidden, 12 heads, 3,072 FFN, 250k
  SentencePiece vocabulary covering Arabic, Latin, and Franco subwords. It fits a T4 in fp32
  with batch 8–16 and ~3.3 GB train state; XLM-R large (~560M) would roughly double memory and
  compute for 8k short posts with no clear benefit.
- **Separate vs shared encoder.** Separate models are an upper bound: two full encoders,
  554.9M parameters, double compute. The shared model stores one encoder and two 3k heads.
  Comparing them tests whether parameter sharing regularizes the tasks or causes interference.
- **Word-aligned LID.** One label per original word on the first subword, `-100` on later
  subwords. This keeps scoring on the original word index and prevents one word from being
  counted several times.
- **Sentiment pooling.** Scratch/BiLSTM mean-pool the word states in each window. XLM-R uses the
  `<s>` start-token state of each window and averages windows of the same post. This is the
  standard XLM-R fine-tuning recipe and is exactly what `AnalyzerModel` implements.
- **Fixed 40,002-word / 2,050-char tables in both conditions.** This keeps parameter counts
  identical between core and augmented, so the core-vs-augmented difference cannot come from a
  larger embedding. Realized vocabularies are 23,442/31,094 words and 495/557 chars, so the cap
  does not bind; the table is padded with unused rows. Record the realized sizes in every run.
- **TF-IDF + LR.** A cheap lexical floor; it shows how much context and subword structure the
  neural models actually add.

### 7.9 Training configuration and selection

| Setting | Scratch / BiLSTM | XLM-R |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning-rate grid | 3e-4, 1e-3 | 1e-5, 2e-5 |
| Weight decay | 0.01 | 0.01 |
| Batch size | 16 | 8–16 |
| Max epochs | 10 | 5 |
| Warmup | — | ~10 % |
| Gradient clip | 1.0 | 1.0 |
| Early stopping | patience 2–3 on dev macro-F1 | patience 1–2 on dev macro-F1 |
| Max length | 128 words | 128 subwords |

Reproducibility: seed 42 for the matrix; best configs repeated with seeds 43/44 if time.
Deterministic batch order and atomic `best.pt`/`latest.pt` checkpoints; `--resume` only with
identical spec/seed/data. Every run writes `history` (train/dev loss, dev F1, examples seen,
optimizer updates, elapsed seconds, GPU name, peak memory).

Selection rule: dev macro-F1 per task. For sentiment, use the **mean of the per-source dev
macro-F1** (EESA dev and Arabizi dev weighted equally) so the larger Arabizi dev does not
dominate; for joint, average that sentiment score with LID dev macro-F1. Ties → earlier
checkpoint, and across learning rates → smaller LR. **Test is scored once after configuration
freeze.**

Class-imbalance policy (frozen now, not chosen post-hoc): the main matrix is unweighted. If a
model over-predicts `NEG`, we run **one** documented inverse-frequency class-weight variant of
the selected augmented configuration and select it on dev macro-F1.

---

## 8. Experiment matrix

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
- Budget: ~8–13 T4 GPU-hours for the augmented matrix, ~14–18 with the core ablations and
  extra seeds; each XLM-R run is ~2–4 min/epoch on a T4, scratch ~1 min/epoch. Record
  measured times, do not trust estimates in the report.

---

## 9. Evaluation

### 9.1 Metrics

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

### 9.2 Error analysis (report-ready)

- **Switch point**: token F1 for switches within a sentence vs between sentences vs no switch.
- **Script**: Arabic-script tokens vs Franco (Latin-script Arabic) vs English-in-Arabic.
- **Dialect**: Egyptian (EESA) vs Lebanese (Arabizi) vs unknown (Haifa/Sabty); Sabty has no
  dialect gold.
- **Direction**: Arabic→English vs English→Arabic confusion pairs.
- **Intra-word**: Sabty `AR EN` tokens vs normal words.
- **Normalization**: top error types (digit substitutions, vowel choices, short-word
  ambiguity, name/English collisions), with before/after examples.
- **Sentiment**: negation, sarcasm, mixed-script posts, emoji-driven positives, EESA vs
  Franco coverage, and the Arabizi `highlight` categories.
- **Cross-dialect transfer**: core (EESA-only) vs augmented (EESA + Arabizi) models on the
  Arabizi test — report the zero-shot vs in-domain gap, per-class results, and the effect of
  the normalization view (this is where raw vs normalized actually changes many tokens). For
  `*_core` runs the Arabizi test is external; for `*_aug` runs it is in-domain.
- **Qualitative**: 2–3 correct and 2–3 failing examples per error category, with the raw post,
  gold tags, and predicted tags.
- **Robustness**: dev/test OOV rate and performance on OOV vs in-vocab tokens.

### 9.3 Comparison and reporting

- One table per task: model, params, dev F1, test F1 (macro/micro), runtime/epoch, GPU, peak
  memory, epochs selected.
- Ablation table: raw vs normalized × chars on/off, plus XLM-R raw/normalized check.
- Joint vs separate table: per-task test F1, mean, total compute, exposure.
- Cross-dialect table: EESA test vs Lebanese Arabizi test, per model and per view
  (raw/normalized), for both core and augmented conditions, with the zero-shot vs in-domain
  gap called out.
- Statistical note: report mean ± std over seeds where available; otherwise state the
  single-seed limitation.
- Save all predictions (`*_predictions.jsonl`) and `metrics.json` per run for auditability.

---

## 10. Team annotation (240 posts)

- Sample ~80 posts per stratum: `arabic_english`, `franco_english`, `multiple_scripts`,
  drawn from public posts with `id`, `text`, `source_url`, `group_id`, `stratum`.
- Two annotators label independently: LID per word (`AR/EN/NE/OTHER`), `intra_word`,
  normalization alternatives per word, post sentiment, dialect.
- Third member adjudicates disagreements; keep both passes and the adjudicated file.
- Report Cohen's κ for LID, sentiment, and normalization; rectify shortages before freezing.
- Use `codeswitch.annotation` (`seed` → template → `collect` → `adjudicate` → `agreement`).
- Result: `data/annotation/` gold file merged into test as `source="team"`; this is the only
  source of normalization gold and the only truly external generalization check.
- Start this in parallel with Phase 0; it is the long-lead item.

---

## 11. Team roles (4 members)

Four members, each owning a model/experiment area **and** a slice of the report. Names are
filled in when the group confirms them; the duties are fixed.

| Member | Owns (model/experiment) | Report part |
|---|---|---|
| **M1 — Data + annotation lead** | final splits (core/aug), Arabizi import, lexicon review, annotation workflow, IAA/κ | Data, Preprocessing |
| **M2 — Scratch + LID lead** | `attention.py`/`models.py` scratch path, scratch ablation matrix, decoder demo notebook, LID error analysis | What we did (scratch), LID results |
| **M3 — Pretrained + joint lead** | XLM-R separate + joint runs, tokenizer alignment checks, core vs augmented runs, compute table | What we did (XLM-R), training |
| **M4 — Evaluation + infra/demo lead** | metrics, slices, error analysis, normalization gold, comparison tables, GitHub/Drive/Colab runbook, checkpoints/resume, demo, packaging | Tests and results, charts, steps |

Rules for contributions:

- Everyone contributes to experiments, evaluation, and the report; the individual discussion
  is graded, so each member must be able to explain their own runs.
- No member lists only visualization, evaluation, or writing — every member has a model or
  experiment ownership above.
- Keep a contribution log in the repo (`docs/CONTRIBUTIONS.md`) with commits, runs, and
  report sections per member.

---

## 12. Repository and GitHub workflow

Repository: https://github.com/ezzeldinmm/Cross-Lingual-Code-Switching-Analyzer

Current state: public repo with a single `README.md` commit. The `option1/` directory is the
code that will become the repository root.

### 12.1 First push (Phase 0)

```sh
cd option1
git init
git remote add origin https://github.com/ezzeldinmm/Cross-Lingual-Code-Switching-Analyzer.git
git add .
git commit -m "chore: import Option 1 codebase, docs, and master plan"
git branch -M main
git push -u origin main
```

If the remote already has a README commit, pull/rebase first:

```sh
git pull --rebase origin main
git push -u origin main
```

### 12.2 What is committed vs ignored

**Commit:** source code (`src/`), the `app/` demo (code + `registry.json` template), scripts,
tests, docs/PLAN, notebooks (cleared outputs or small outputs), `requirements*.txt`, manifests
**without** raw text, figures, report, slides.

**Never commit:**

- `data/raw/` and any downloaded corpus;
- `data/prepared_*` JSONL with raw post text (keep on Drive; commit only manifests/hashes);
- `runs/` checkpoints (`*.pt`), `cache/`, `__pycache__/`, `.ipynb_checkpoints/`;
- `app/registry.local.json` (machine-specific checkpoint paths);
- API tokens, Kaggle keys, HF tokens.

`.gitignore` must include:

```gitignore
__pycache__/
*.pyc
.ipynb_checkpoints/
runs/
cache/
*.pt
*.zip
data/raw/
data/prepared*/
data/source_splits/*.jsonl
data/eesa/*.jsonl
data/external/*.jsonl
app/registry.local.json
.env
```

### 12.3 Working conventions

- Small team → short-lived branches per task (`feat/arabizi-import`, `exp/scratch-ablation`,
  `docs/report`), merge to `main` with a PR or a fast-forward.
- Commit prefixes: `feat:`, `fix:`, `data:`, `exp:`, `docs:`, `chore:`.
- Every experiment commit records the run ID and the exact command in `docs/EXPERIMENTS.md`.
- Tag the submission: `git tag -a v1.0 -m "Final submission"` and push tags.
- Code on GitHub is the source of truth; Drive keeps data/checkpoints; Colab clones GitHub.

---

## 13. Google Drive layout

```
MyDrive/NLP_Option1/
  data/            prepared_final/, prepared_final_aug/, source_splits/, eesa/,
                   lexicon/, annotation/, external/
  raw/             haifa/, sabty/, eesa/, astd/        (private, not submitted)
  cache/hf/        HF_HOME (XLM-R weights + tokenizer)
  runs/            one directory per run (best.pt, latest.pt, history, predictions)
  reports/         analysis, figures, final report, slides
  backups/         optional code/release zips (GitHub is primary for code)
  releases/        final zip for submission
```

- Drive is the single source of truth for data and runs; Colab `/content` is scratch space.
- Never edit data on Drive during a run; freeze the split, then train.
- Raw corpora stay private (Haifa/EESA declare no license); submit only derived splits and
  code.
- Keep `manifest.json` next to each prepared split and verify hashes before training.

---

## 14. Google Colab runbook

### 14.1 One-time setup

1. **Mount Drive**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **Clone the repo** (public repo; for a private repo use a PAT in the URL)
   ```sh
   !git clone https://github.com/ezzeldinmm/Cross-Lingual-Code-Switching-Analyzer.git /content/option1
   %cd /content/option1
   ```
   Fallback if GitHub is unavailable: copy `option1.zip` from Drive and unzip to `/content`.
3. **Verify environment**
   ```python
   !python -V
   !nvidia-smi
   import torch; print(torch.__version__, torch.cuda.get_device_name(0))
   ```
   Keep Colab's preinstalled torch (do **not** install the pinned `torch==2.6.0`; it is not
   available for every local Python, and Colab's CUDA build is already correct). Install only
   the other requirements (`transformers`, `scikit-learn`, `matplotlib`, `regex`, `openpyxl`,
   `pytest`) via `requirements-colab.txt` (no torch line).
4. **Cache the model on Drive**
   ```python
   import os
   os.environ['HF_HOME'] = '/content/drive/MyDrive/NLP_Option1/cache/hf'
   ```
   Pre-download `FacebookAI/xlm-roberta-base` at revision
   `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` once; later sessions load from Drive.
5. **Data**: copy `data/prepared_final_aug` (and `data/prepared_final` for core runs) from
   Drive to `/content/option1/data/`, keep `manifest.json` with them, and verify hashes before
   training.

### 14.2 Per-session workflow

6. **Smoke test**: run `pytest`, a 24-post memorization run, and a 256-post pilot; inspect dev
   predictions.
7. **Train**: run experiments sequentially into `/content/option1/runs/<run_id>`, then copy
   each finished run (at least `best.pt`, `latest.pt`, `history`, `metrics`) to Drive. Keep
   `latest.pt` so `--resume` works after a disconnect.
8. **Resume**: re-mount, re-clone/re-pull the repo, keep the same run directory and spec, run
   the same command with `--resume`; the trainer validates data/spec/seed hashes.
9. **Evaluate**: score dev during training; after freezing choices, score test once:
   ```sh
   python -m codeswitch.evaluate runs/<run>/best.pt --data data/prepared_final_aug \
     --split test --output runs/<run>/test
   ```
10. **Archive**: copy `runs/`, `reports/`, `docs/` to Drive; commit only code/docs/figures to
    GitHub; build the final release zip from Drive, excluding raw corpora and HF cache.

Session hygiene: free Colab disconnects after idle time and has a ~12 h ceiling; write
checkpoints every epoch (already atomic), never keep the only copy in `/content`, and record
GPU name + wall-clock per run for the compute table. Run `git status` before closing to make
sure no experiment script is left uncommitted.

---

## 15. Execution timeline / project steps

Simple sequence of the project (this is also the "steps of the project" section of the
report):

| Phase | Days | Work | Exit criterion |
|---|---:|---|---|
| 0. Repo + data fixes | 2–3 | default paths, audit fix, EESA converter, `build_final`, `import_arabizi`, manifests, tests, first git push | `prepared_final` + `prepared_final_aug` frozen, tests pass, analysis regenerated |
| 1. Annotation | 4–7 (parallel) | guidelines, 240-post sample, double annotation, adjudication, κ | gold file + κ reported |
| 2. Pilots | 1 | 24-post memorization, 256-post pilot, compute measurement | losses finite, predictions inspected |
| 3. Scratch matrix | 3–4 | LID/sentiment × raw/normalized × chars, LR selection | best scratch configs selected on dev |
| 4. XLM-R matrix | 3–4 | separate LID/sentiment, joint, raw/normalized check, core runs | best pretrained configs selected on dev |
| 5. References | 1 | BiLSTM LID, TF-IDF sentiment | dev scores recorded |
| 6. Freeze + test | 1 | configuration freeze, test scoring, bootstrap/seed repeats | one test table per task |
| 7. Analysis + report + demo | 3–4 | error analysis, all charts, simple report, slides, Streamlit chat demo, three language views | report + slides + demo pass acceptance tests |
| 8. Package | 1 | release zip, README, AI disclosure, `requirements-demo.txt`, git tag | submission ready |

Spare capacity: repeat best configs with seeds 43/44 and add the raw-vs-normalized check for
the best pretrained model.

---

## 16. Final report (simple, written last)

The report is intentionally **simple and written after all experiments finish**, from frozen
artifacts — never from memory or stale drafts. It is organized in the team's requested order:

1. **Data** — sources, sizes, licenses, label balance, splits (core vs augmented), what was
   removed and why. Use the computed tables and the ten findings in §4.3–§4.4; regenerate every
   number from the frozen manifest, never retype them.
2. **Preprocessing** — tokenization, NFC, script tags, raw vs normalized views, lexicon,
   train-only fitting, encoding/windowing.
3. **What we did** — the three architectures, the two references, the ablations, the training
   setup, and the run matrix (with exact commands and run IDs). The layer tables, exact parameter
   counts, memory budget, and design rationale in §7 are the source for this section.
4. **Tests and results** — dev selection and one final test table per task: LID token F1,
   sentiment macro-F1 (EESA + Arabizi separately), normalization exact match, ablations,
   core vs augmented, joint vs separate, compute.
5. **Charts of everything** — a figure gallery (list below), each with one sentence of
   interpretation, plus a Streamlit demo screenshot of the three models side by side and one of
   the Arabic/Arabizi/English views (labeled as views, not translation).
6. **Steps of the project** — the timeline above, what went wrong, what was changed, and the
   final conclusion.

Mapping to the required eight report headings:

| Required heading | Covered by |
|---|---|
| Introduction | short opening in **Data** / **What we did** |
| Dataset | **Data** |
| Preprocessing | **Preprocessing** |
| Model Architectures | **What we did** |
| Training | **What we did** + **Steps** |
| Evaluation | **Tests and results** + **Charts** |
| Comparison | **Tests and results** (comparison tables) |
| Conclusion | closing paragraph of **Tests and results** / **Steps** |

### 16.1 Chart list ("charts of everything")

Data charts:

- `dataset_overview.png` (posts/tokens per source and split);
- label distribution: LID classes, sentiment classes, per source (stacked bars);
- script distribution: arabic / latin / other / mixed;
- length histograms (tokens and characters) with p50/p90/p99/max;
- switch statistics: AR+EN posts, within-sentence vs between-sentence;
- OOV / vocabulary coverage per split and source;
- normalization coverage: tokens changed per source;
- duplicate audit and quality-flag counts;
- top-50 token frequency per script;
- Arabizi pool: labels, scripts, token lengths, `highlight` categories, split balance.

Training charts (one set per run):

- train/dev loss curves;
- dev macro-F1 vs epoch (LID and sentiment, separate panels);
- learning-rate / step schedule where relevant;
- runtime and peak memory per run.

Results charts:

- confusion matrices for LID and sentiment (per source);
- per-source / per-script / per-switch F1 bars;
- ablation bars: raw vs normalized, characters on/off;
- core vs augmented bars (EESA and Arabizi side by side);
- joint vs separate comparison;
- compute comparison (GPU-hours, params, peak memory);
- error-category gallery with example posts.

Minimum for the report: 2–3 figures per section; the full gallery goes in the appendix.

### 16.2 Writing rules

- Every number must be regenerated from `runs/*/metrics.json`; no hand-copied values.
- Report mean ± std over seeds when available; otherwise state the single-seed limitation.
- Always keep EESA and Arabizi test columns separate; never merge them into one headline
  number.
- Include the AI-use disclosure, citations (Haifa/Sabty, EESA, Arabizi, XLM-R), and the
  contribution log.
- Slides: 5–7 minutes + live demo backed by saved checkpoints.

---

## 17. Streamlit chat demo (final test UI)

Goal: one local/Colab web page where a user types a post in a chat box and sees the **three
required models side by side** on the same input, so outputs can be tested by hand after
training. This is the final "test the outputs" step of the project and the live demo.

### 17.1 What the screen shows

- A chat history (user posts + analysis cards) and one input box (`st.chat_input`).
- Three columns/cards, one per model:
  1. **Scratch Transformer**
  2. **XLM-R separate** (LID model + sentiment model)
  3. **XLM-R shared-encoder multitask**
- Each card shows:
  - model name, architecture, parameter count, checkpoint tag;
  - word-level LID as colored chips (AR / EN / NE / OTHER);
  - the normalized text (Franco→Arabic), inline or in a "Normalized" expander;
  - the sentiment badge (POS / NEG / NEU) with the 3-class probability bars;
  - per-card latency (ms) and device;
  - the input view used (raw or normalized).
- Sidebar:
  - a **raw vs normalized** toggle (default normalized, matching the main matrix);
  - sample buttons (EESA Egyptian, Haifa Franco, Sabty mixed, Arabizi Lebanese);
  - checkpoint availability status (green/red) for each of the three models;
  - a clear-chat button.
- Errors are shown inside the card (e.g. "checkpoint not found"), never as a crash.

### 17.2 Files and contract

```text
app/
  streamlit_app.py     # UI only: chat, columns, chips, probability bars
  inference.py         # load registry, tokenize, run model, decode labels
  registry.json        # display name -> checkpoint dir + architecture + task + view
  README.md            # how to run + screenshots
```

`registry.json` template:

```json
{
  "scratch": {"label": "Scratch Transformer", "architecture": "scratch",
               "task": "joint", "characters": false,
               "checkpoint": "runs/scratch_joint_aug/best.pt"},
  "xlmr_separate": {"label": "XLM-R (separate)", "architecture": "xlmr",
               "lid_checkpoint": "runs/xlmr_lid_aug/best.pt",
               "sentiment_checkpoint": "runs/xlmr_sent_aug/best.pt"},
  "xlmr_joint": {"label": "XLM-R (shared encoder)", "architecture": "xlmr",
               "task": "joint", "checkpoint": "runs/xlmr_joint_aug/best.pt"}
}
```

- Paths can be overridden by `registry.local.json` or an env var so local/Colab/Drive each point
  at their own checkpoints; the committed `registry.json` is only a template.
- `inference.py` reuses `codeswitch.text.tokenize`, `codeswitch.encoding`, and
  `codeswitch.models.AnalyzerModel`; it must not reimplement tokenization or label decoding.
- Models are cached with `st.cache_resource`; device is `cuda` if available, else `mps`, else
  `cpu`.
- The `normalized` view applies the frozen `lexicon.json`; the `raw` view uses NFC surfaces.
  The toggle applies to all three cards at once so the comparison stays fair.

### 17.3 What "the three outputs" means

- **Scratch**: LID chips + sentiment from the joint checkpoint (or the two single-task
  checkpoints if joint is not selected).
- **XLM-R separate**: LID from the LID checkpoint and sentiment from the sentiment checkpoint,
  shown together in one card (two independent models).
- **XLM-R joint**: both heads from the single shared-encoder checkpoint.
- Normalization is not a learned model in this demo: it is the frozen lexicon view, shown
  consistently under each card and used by the raw/normalized toggle.

### 17.4 Run and deploy

Local:

```sh
pip install -r requirements-demo.txt      # streamlit, torch, transformers, regex
streamlit run app/streamlit_app.py
```

Colab (after training):

```sh
!streamlit run app/streamlit_app.py --server.port 8501 &
# expose with cloudflared/ngrok and open the printed URL
```

- Weights stay on Drive/local disk and are **never** committed.
- Streamlit Community Cloud is optional only if checkpoints are hosted with Git LFS or an
  external download step; the default demo is local or Colab, so the 1.1 GB XLM-R weights do
  not have to live in git.
- The demo backs the live presentation and the report's demo screenshot.

### 17.5 Acceptance tests for the demo

1. The same post through `app/inference.py` and
   `python -m codeswitch.evaluate ... --split test` gives identical labels and probabilities for a
   fixed checkpoint (parity test).
2. Empty input, emoji-only, URL-only, and >128-token posts do not crash; windowing is applied.
3. A missing checkpoint shows a clear red status in the sidebar and a card error, not a traceback.
4. Raw vs normalized toggle changes the chips/normalized text consistently across all cards.
5. Latency is displayed per card and is < 1 s per short post on GPU after warm-up.
6. All three cards render one chip per original word.
7. Screenshots of one Arabic, one Franco, and one mixed post go into the report's demo section.
8. The golden sentence in §17.6 renders the exact expected Arabic/Arabizi/English views, with one
   view item per original token and no token dropped.

### 17.6 Language views (Arabic / Arabizi / English)

Below the three model cards, each card gets a **“Language views”** expander built by
`codeswitch.render` (§18):

- **Arabic view (lexicon)** — Arabic kept, Arabizi normalized to Arabic script, English kept
  (plus an optional “with glossary” mode);
- **Arabizi view (inverse lexicon)** — Arabic mapped back to Franco, English kept;
- **English view (glossary, illustrative)** — only known glossary words are mapped; it is
  **not** a translation model and is labeled as illustrative.

The view uses **that card’s LID** and the frozen lexicon, so the three cards can legitimately
differ. The golden example is:

```text
انا lesa shayf movie helwa جدآ
→ Arabic (lexicon):   أنا لسه شايف movie حلوة جدًا
→ Arabizi:            ana lesa shayf film helwa gedan
→ English (glossary): I just saw a very nice movie.
```

Add `streamlit` to a new `requirements-demo.txt`; do not add it to the training requirements.

---

## 18. Multilingual rendering layer (Arabic / Arabizi / English)

Purpose: in the demo, show the same post as three “full wording” views, built deterministically
from the LID and normalization outputs. **No new trained model and no change to the three-model
comparison.** The views are post-processing, clearly labeled as such.

### 18.1 How tokens are partitioned

The LID label set has no `ARABIZI` class. Arabizi is Arabic written in Latin script, so the
display language is derived from two signals:

| LID | Script | Display group | Example |
|---|---|---|---|
| `AR` | arabic | Arabic | انا, جدا |
| `AR` | latin | **Arabizi** | lesa, shayf, helwa |
| `EN` | latin | English | movie |
| `NE` / `OTHER` | any | keep surface, mark as entity/other | names, French |

Worked example:

```text
انا[AR/arabic] lesa[AR/latin] shayf[AR/latin] movie[EN/latin] helwa[AR/latin] جدا[AR/arabic]
```

### 18.2 The three views

| View | Transformation | Example output |
|---|---|---|
| **Arabic** | Arabic tokens kept; Arabizi tokens normalized with `view()`; English kept or mapped through the glossary | `أنا لسه شايف فيلم حلوة جدًا` |
| **Arabizi** | Arabic tokens mapped by the inverse lexicon (fallback: deterministic Arabic→Franco transliteration); Arabizi/English kept | `ana lesa shayf film helwa gedan` |
| **English** | glossary/template over known words; **illustrative, not general translation** | `I just saw a very nice movie.` |

Rules:

- The **Arabic** view is exact for Arabic/Arabizi tokens: it uses the frozen normalization
  lexicon, so it cannot silently change alignment.
- `movie` stays `movie` in the Arabic view unless the glossary explicitly maps `movie → فيلم`.
  We show both modes: “lexicon only” (honest code-switching) and “with glossary”.
- The lexicon may also contain **reviewed Arabic spelling entries** (`انا→أنا`, `جدآ→جدًا`);
  without an entry, an Arabic token passes through unchanged. The example assumes those two
  entries exist; they are part of the team’s lexicon review, not an automatic spell-checker.
- The **Arabizi** view is inverse lexicon + transliteration fallback. It is lossy for Arabic
  words not in the pairs; the UI labels it “inverse-lexicon view”.
- The **English** view is a **glossary view**, not an MT system. It never claims BLEU or general
  translation quality. If real translation is added later, it gets its own section and evaluation.

### 18.3 Files and data

```text
src/codeswitch/render.py          # partition(), to_arabic(), to_arabizi(), to_english(), views()
data/lexicon/render_glossary.csv  # small, hand-checked en↔ar demo glossary (committed)
```

- `render.py` reuses `codeswitch.text.tokenize`, `view()`, and `nfc()`; it never re-tokenizes.
- The inverse lexicon is built from the **accepted** pairs in `franco_pairs.csv` at load time.
  When one Arabic word has several Franco forms, pick the most frequent, then the shortest.
- Arabic→Franco transliteration fallback is a small documented letter table
  (`ا→a, ب→b, ت→t, ث→th, ج→g, ح→7, خ→kh, د→d, ذ→z, ر→r, ز→z, س→s, ش→sh, ص→9, ض→d, ط→t,
  ظ→z, ع→3, غ→gh, ف→f, ق→2, ك→k, ل→l, م→m, ن→n, ه→h, و→w, ي→y, ة→a, ى→a, ء→2`).
- The glossary is **not** used in training and contains only demo vocabulary; adding a word is a
  reviewed commit.

### 18.4 Output contract

```json
{
  "text": "انا lesa shayf movie helwa جدآ",
  "tokens": [
    {"i": 0, "surface": "انا",   "script": "arabic", "lid": "AR", "p": 0.99, "normalized": "أنا"},
    {"i": 1, "surface": "lesa",  "script": "latin",  "lid": "AR", "p": 0.97, "normalized": "لسه"},
    {"i": 2, "surface": "shayf", "script": "latin",  "lid": "AR", "p": 0.96, "normalized": "شايف"},
    {"i": 3, "surface": "movie", "script": "latin",  "lid": "EN", "p": 0.98, "normalized": "movie"},
    {"i": 4, "surface": "helwa", "script": "latin",  "lid": "AR", "p": 0.95, "normalized": "حلوة"},
    {"i": 5, "surface": "جدآ",   "script": "arabic", "lid": "AR", "p": 0.99, "normalized": "جدًا"}
  ],
  "views": {
    "arabic_lexicon_only": "أنا لسه شايف movie حلوة جدًا",
    "arabic_with_glossary": "أنا لسه شايف فيلم حلوة جدًا",
    "arabizi": "ana lesa shayf film helwa gedan",
    "english_glossary": "I just saw a very nice movie."
  },
  "sentiment": {"label": "POS", "probabilities": {"POS": 0.91, "NEG": 0.04, "NEU": 0.05}}
}
```

### 18.5 Honesty and evaluation

- **Arabic view**: score exact match against team-normalized gold for Arabic/Arabizi tokens when
  available; report coverage (fraction of tokens changed by the lexicon).
- **Arabizi view**: round-trip exact match on accepted lexicon pairs; report fallback rate
  (tokens rendered by transliteration rather than a known pair).
- **English view**: report **glossary coverage only** (fraction of content words mapped). No BLEU,
  no “translation accuracy”, because it is not a translation model.
- The **Arabic** and **Arabizi** views keep exactly one rendered item per original token, in
  order; no token may be dropped. The **English** view is word-aligned when no template matches,
  but a reviewed template may reorder/merge words (as in the golden example); the UI labels it
  illustrative.
- UI labels: “Arabic view (lexicon)”, “Arabizi view (inverse lexicon)”, “English view
  (glossary, illustrative)”.

### 18.6 Tests (`tests/test_render.py`, 10 tests)

1. The worked example above is a golden test for all four views.
2. `movie` stays `movie` in the lexicon-only Arabic view.
3. The glossary changes only listed words; everything else is untouched.
4. Arabic/Arabizi views keep one item per token and preserve OOV surfaces.
5. Accepted lexicon pairs round-trip (`Arabic → Arabizi → Arabic`).
6. `partition()` maps `AR` + Latin script to Arabizi (there is no `ARABIZI` LID class).
7. Transliteration is deterministic and used only when no inverse pair exists.
8. Inverse-lexicon ranking prefers Latin, then frequency, length, and text.
9. The demo glossary is merged into a copy; the training lexicon is never mutated.
10. Unknown glossary kinds fail loudly instead of being silently ignored.

### 18.7 Cost

- 0.5–1 person-day; no GPU, no training, no new checkpoint.
- Runtime is negligible (< 1 ms for a short post).
- The only maintenance is reviewing glossary additions.

---

## 19. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No team annotations yet | start now; normalization metrics and the external test depend on it |
| Dictionary is AI-authored | team review before freezing; report excluded/ambiguous entries |
| EESA official dev used as test | internal stratified dev from train; never tune on test |
| Near-duplicate leakage | drop the 6 EESA train rows; group-aware split check |
| Class imbalance (NE 436, OTHER-heavy EESA, NEG-heavy Arabizi) | macro-F1, per-class reporting; no oversampling by default; one documented class-weight variant |
| Domain mismatch (Lebanese Arabizi vs Egyptian EESA, Haifa/Sabty unknown) | report per-source slices; core vs augmented ablation; team external test |
| No untouched Arabizi external set once it is in training | use core runs for zero-shot numbers; the 240 team posts are the only truly external set |
| Small Arabizi test (480 posts) | report per-class support and wide CIs; repeat seeds if time |
| Colab disconnects / 12 h limit | checkpoint each epoch to Drive, `--resume`, sequential runs |
| Torch pin vs Colab | keep Colab torch; use `requirements-colab.txt` without torch |
| Licensing (Haifa/EESA no license) | keep raw corpora private; submit derived data + code only |
| Single seed noise | repeat best configs if time; report mean ± std or state limitation |
| Repo/code drift between members | GitHub `main` is the source of truth; pull before each session; tag release |
| Demo checkpoint paths differ per machine | `app/registry.json` template + `registry.local.json`/env override; sidebar shows missing checkpoints |
| Demo preprocessing drifts from training | `app/inference.py` imports the training tokenizer/encoder; parity test against `evaluate.py` |
| Free Streamlit Cloud cannot host 1.1 GB weights | default demo is local or Colab; cloud deploy only with LFS/external download |
| English glossary mistaken for translation | label it “glossary view, illustrative”; no BLEU/translation claim; Arabic/Arabizi views use the frozen lexicon |
| Inverse lexicon ambiguity for Arabic→Arabizi | pick the most frequent accepted pair, then shortest; label transliteration fallback and report its rate |

---

## 20. Deliverables checklist

- [x] `data/prepared_final` and `data/prepared_final_aug` frozen with manifests, `analysis.json`, figures.
- [x] `scripts/import_arabizi.py`, `scripts/build_final.py`, and `scripts/analyze_final.py` written.
- [ ] Scratch Transformer from scratch (no `nn.Transformer*` / `nn.MultiheadAttention`).
- [ ] Fine-tuned XLM-R LID + sentiment (separate) and shared-encoder joint model.
- [ ] BiLSTM LID and TF-IDF sentiment references.
- [ ] Raw/normalized and char on/off ablations complete.
- [ ] Dev selection logs, test metrics, predictions, confusion matrices, error slices.
- [ ] Team annotation gold + Cohen's κ + normalization accuracy.
- [x] Lebanese Arabizi pool (3,196 union+dedup) split 70/15/15; train/dev merged into
      `prepared_final_aug`, test held out.
- [ ] Core (EESA-only) vs augmented (EESA + Arabizi) sentiment ablation on both test sources,
      raw vs normalized.
- [ ] Decoder / normalization seq2seq demonstration notebook.
- [ ] Simple final report (Data, Preprocessing, What we did, Tests and results, Charts,
      Steps) with figures, qualitative examples, citations, and AI-use disclosure.
- [ ] Slides (5–7 min) + live demo backed by saved checkpoints.
- [ ] Streamlit chat demo: `app/streamlit_app.py`, `app/inference.py`, `app/registry.json`,
      `app/README.md`; three side-by-side cards; parity test vs `evaluate.py` (code and parity test
      done; screenshots wait for trained checkpoints).
- [x] Multilingual rendering: `src/codeswitch/render.py` + `data/lexicon/render_glossary.csv`;
      Arabic/Arabizi/English views; golden test; labels say “view/glossary, not translation”.
- [x] `requirements-demo.txt` (streamlit + torch + transformers + regex) and demo acceptance tests pass.
- [ ] GitHub repository pushed: code, tests, docs, notebooks, `PLAN.md`, `requirements-colab.txt`.
- [ ] Selected weights archived on Drive (not committed).
- [ ] Clean release zip (no raw corpora, no cache) + `v1.0` tag.
- [ ] `docs/CONTRIBUTIONS.md` with per-member ownership and evidence.

---

## 21. Decisions log

Decisions already made and frozen for this plan:

1. **Submission is Option 1** (Cross-Lingual Code-Switching Analyzer).
2. **Kaggle Lebanese Arabizi is used both with our data and as held-out test** — augmented
   training is the primary sentiment condition; core is the ablation.
3. **Arabizi split is 70/15/15**, stratified, seed 42, group-aware. 80/10/10 was rejected
   because the test set would drop to ~321 posts with only ~62 neutral examples.
4. **Core and augmented share dev and test**; only the sentiment train differs.
5. **One shared configuration**, selected on combined dev and repeated on core; no separate
   tuning per condition. This keeps the ablation clean.
6. **Selection metric for sentiment = mean of per-source dev macro-F1** (EESA + Arabizi
   equally weighted), so the larger Arabizi dev does not dominate.
7. **Class weights are off in the main matrix**; at most one documented inverse-frequency
   variant, selected on dev.
8. **Vocabulary cap = 40,000 words in both conditions** (no vocabulary confound).
9. **Arabizi test wording**: zero-shot external for core, held-out in-domain for augmented.
   EESA and Arabizi test columns are always reported separately.
10. **`highlight` metadata is stored and used** for sarcasm / joke / foul-language error
    slices.
11. **Team size = 4**, with merged roles as in Section 11.
12. **Report is simple and written last**, in the order: Data, Preprocessing, What we did,
    Tests and results, Charts, Steps.
13. **Code lives on GitHub**, data/checkpoints on Google Drive, training on Colab; raw corpora
    and weights are never committed.
14. **LID data is unchanged** by the Arabizi addition because Arabizi rows have `lid=None`.
15. **Near-duplicate clustering uses TF-IDF cosine ≥ 0.9 + union-find**. The frozen split keeps
    exactly 2,237/479/480 posts with zero cross-split clusters; only token totals move slightly
    because 40 near-duplicate rows change split.
16. **The final test UI is a Streamlit chat demo** with the three models side by side on the same
    post; normalization there is the frozen lexicon view, not a learned model.
17. **XLM-R sentiment reads the `<s>` start-token state** of each window, averaged over the
    post's windows; this matches `XLMEncoder` in the code (not mean-pooling over subwords).
18. **All §4.3 numbers come from the frozen manifests** (`scripts/analyze_final.py`); the
    pre-freeze `reports/data_analysis/planned/` numbers are retained only for comparison and
    must not appear in the report.
19. **The three “full wording” views are deterministic post-processing, not models**: Arabic =
    lexicon normalization, Arabizi = inverse lexicon + transliteration fallback, English = a
    small glossary labeled illustrative. No MT model, no BLEU claim, no change to the
    three-model comparison.
20. **The assignment PDF's AI/LLM-only branch is explicitly not followed.** That branch points
    to a different dataset and says to ignore the main functionality; per the team's instruction
    we ignore that branch and build the normal Option 1 analyzer with EESA + Haifa/Sabty +
    Lebanese Arabizi. No data, loader, or code from that branch is used anywhere in this
    repository.

---

## 22. Immediate next actions (Phase 0)

Done:

1. ✅ `scripts/build_final.py`: EESA conversion, 6-row near-dup removal, stratified 10 % internal
   dev, test assembly, both conditions, manifests + hashes. EESA official dev is the test set.
2. ✅ `scripts/import_arabizi.py`: BOM strip, NFC, union+dedupe, label map, near-duplicate
   clustering, exact 70/15/15 group-aware split, `data/external/arabizi_lebanese.jsonl`
   (3,196 rows with `split`, `source=arabizi_le`, `dialect=lebanese`, no LID).
3. ✅ `scripts/build_final.py` emits `prepared_final` and `prepared_final_aug`; dev/test are
   byte-identical (hash-checked), only sentiment train differs.
4. ✅ `train.py` wrapper, `evaluate.py`, `baseline.py`, `audit.py` default to
   `data/prepared_final_aug`; `--data data/prepared_final` runs the core condition.
5. ✅ `encoding.py` pads fixed 40,002-word / 2,050-character tables in both conditions;
   scratch parameters are identical across conditions (5,386,119 joint).
6. ✅ `audit.plot_data` works with the frozen `summarize()` manifest schema.
7. ✅ `requirements-colab.txt`, `requirements-demo.txt`, and `.gitignore` added.
8. ✅ `app/` scaffolded with `streamlit_app.py`, `inference.py`, `registry.json`, `README.md`,
   and a parity test against `codeswitch.evaluate`; three cards, raw/normalized toggle,
   language views, per-card errors and latency.
9. ✅ `src/codeswitch/render.py` + `data/lexicon/render_glossary.csv`; functions are
   `partition`, `views`, `demo_lexicon`, `inverse_lexicon`, `transliterate`; the golden example
   and ten tests pass (`tests/test_render.py`).
10. ✅ `scripts/analyze_final.py` regenerated `reports/data_analysis/final/` from both frozen
    manifests; `build_final.py` reruns are byte-identical.

Next:

11. ⬜ Commit and push Phase 0 to GitHub (code, tests, docs, `PLAN.md`, requirements; no raw
    corpora and no checkpoints).
12. ✅ `scripts/import_eesa.py` rebuilds `data/eesa/{train,dev}.jsonl` byte-for-byte from the
    pinned EESA CSVs (NFC + casefold + whitespace dedupe; ids are CSV line numbers).
13. ⬜ Build the team annotation sample (`data/annotation/`) and start dual annotation.
14. ⬜ Write `colab/01_OPTION1.ipynb` and run the first scratch/joint pilot (limit_posts) to
    verify the Colab budget and resume path.
15. ⬜ Train the main matrix, then add checkpoint paths to `app/registry.json` and capture the
    demo screenshots.
