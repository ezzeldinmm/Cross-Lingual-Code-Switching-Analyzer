# Team annotation guide

Collect 240 natural public posts that can be used for the course project. Aim for 80 each in Arabic-script plus English, Franco plus English, and multiple-script posts. Include between-sentence switches, names, English in Arabic script, negation, and emoji. Keep related posts and variants under one group. Record source URLs and anonymize identifying details before defining offsets.

The collection file is JSONL. This line illustrates its schema:

```json
{"id":"team-local-001","text":"example text","source_url":"https://example.com/post","group_id":"thread-a","stratum":"arabic_english"}
```

Run from the project root with PYTHONPATH=src:

```sh
python -m codeswitch.annotation template data/annotation/posts.jsonl data/annotation
python -m codeswitch.annotation adjudicate data/annotation/template.jsonl data/annotation/annotator_a.jsonl data/annotation/annotator_b.jsonl data/annotation/adjudicated.jsonl data/annotation/reviewed
python -m codeswitch.data --team data/annotation/reviewed/gold.jsonl
```

The template groups related posts into an approximately 120/60/60 split and fixes token offsets. Two people copy it independently and label it. A third teammate resolves disagreements in the adjudicated file. Keep the agreement and adjudication outputs. Review support in each split and rectify shortages before freezing the final sample.

| Item | Rule |
|---|---|
| Language | AR covers Arabic in any script, EN covers English in any script, NE marks explicit names, and OTHER covers punctuation, symbols, standalone numbers, other languages, and inseparable mixed words. |
| Intra-word mixing | Set intra_word=true for inseparable components from different languages, even when project LID is OTHER. |
| Script and boundaries | Keep the precomputed original script, character offsets and sentence IDs. |
| Dialect | Use a specific dialect where the context supplies evidence. Use unknown otherwise. |
| Normalization | Enter a list of acceptable forms. Use a list containing the original when already correct. Use null for an unresolved reading. Preserve negation and dialect meaning. |
| Sentiment | Label the full post POS, NEG, or NEU. Use null for genuinely mixed or indeterminate polarity. |

7aga is AR and may normalize to حاجة. In a film discussion موفي may be EN and normalize to movie. A brand is NE when used as a name. A digit in 3ayez stays in the word. A standalone digit is OTHER.

The normalizer uses unambiguous mappings from the adjudicated train split. Mark normalization_contextual=true when an approved form should apply only with the same preceding and following words. The builder learns these exceptions from train annotations and suppresses unconditional rewriting for that surface form. Keep test records sealed until configurations are selected. Review source terms before redistributing post text.
