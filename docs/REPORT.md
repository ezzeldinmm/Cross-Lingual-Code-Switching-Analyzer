# Cross-Lingual Code-Switching Analyzer — report draft

> **STALE (pre-EESA).** This draft predates the frozen EESA + Arabizi splits and still
> mentions ASTD. Rewrite it from `reports/data_analysis/final/` and `runs/*/metrics.json`
> after training; `PLAN.md` is the source of truth.

## 1. Introduction

The analyzer receives social-media text and returns word-level language tags, normalized spellings, and one post sentiment. The experiments measure whether joint training helps both tasks and what normalization and character features contribute.

## 2. Dataset Description

| Public source | Train | Dev | Test |
|---|---:|---:|---:|
| Sabty Arabic–English | 1,947 | 245 | 249 |
| HaifaCLG manually annotated Arabizi | 2,055 | 255 | 255 |
| ASTD sentiment | 5,393 | 1,806 | 1,833 |

ASTD is skewed toward objective posts. HaifaCLG lacks explicit named-entity annotations. Between-sentence switches are sparse, and the Sabty records do not establish original document boundaries. Include the frozen manifest exclusions, the data charts, and the team’s annotation results after collection.

## 3. Data Preprocessing

Original tokens and offsets provide scoring coordinates. Vocabulary fitting uses train data. The pinned XLM-R tokenizer splits 3ayez into ▁3, aye, z and 7aga into ▁7, aga. Each original word contributes one LID target. See the saved tokenizer trace. Cite Lecture 2 and Section 1.

## 4. Model Architectures

```text
words → scratch embeddings → custom encoder → LID tags
                                         ↳ masked pooling → sentiment in a separate run
words → XLM-R tokenizer → encoder A → LID tags
                        → encoder B → sentiment
words → XLM-R tokenizer → shared encoder → LID tags + sentiment
```

The scratch decoder is demonstrated in the architecture notebook. Its causal self-attention and encoder cross-attention use PyTorch tensor operations. Use Lecture 7 and Section 8 v2 for these components, Lecture 8 for pretrained heads, and Sections 3 and 6 for the feature and recurrent references.

## 5. Model Training

Insert selected hyperparameters, best epoch, GPU, runtime, peak memory, and loss curves from the run artifacts. Describe observed training difficulties. Full Kaggle runs are pending.

## 6. Model Evaluation

Report LID F1 on original words, sentiment macro-F1 per post, and normalization exact match, coverage, character error rate, and incorrect rewrites. Show switch, script, and available dialect slices with support. Provide confusion matrices and examples from saved test predictions. These results await selected checkpoints and gold data.

## 7. Model Comparison

Compare the three approaches and the two supporting references on common splits. Present the normalization × character feature ablation. Include quantitative results, example errors, and compute differences.

## 8. Conclusion

Summarize measured findings after the experiments. Explain what the data supports and where ambiguity, class imbalance, or sparse slices limit conclusions.

### Sources and disclosure

- Course handout, Option 1 and §§4, 6, 7. Lecture 2 and Sections 1, 3, 6, 8 v2, Lectures 7 and 8.
- [Sabty et al.](https://github.com/CSabty/Arabic-English-Intra-Word-Code-Switching-Corpus), [Shehadi & Wintner](https://aclanthology.org/2022.wanlp-1.18/), [ASTD](https://aclanthology.org/D15-1299/), and [XLM-R](https://huggingface.co/FacebookAI/xlm-roberta-base).
- The scratch Transformer primitives are reused from the previous project. AI assistance was used for planning, code drafting, tests, and documentation. Complete this statement with the team’s actual use and review before submission.

### Presentation preparation

Cover the task with one example, data and annotation, architectures, quantitative comparison, ablations and errors, and conclusions. Follow with the checkpoint-backed notebook demo. Assign each team member a technical contribution and prepare everyone to explain boundaries, masking, losses, evaluation, and one failure case.
