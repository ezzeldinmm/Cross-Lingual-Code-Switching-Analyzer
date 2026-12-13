# Manual run order and evidence

> **PARTIALLY STALE.** The command names are still useful, but run IDs must follow the frozen
> `prepared_final` / `prepared_final_aug` conditions and the matrix in `PLAN.md` §9–§10.

Start with the public scratch LID sanity run on 24 posts. Review the latest checkpoint's predictions on that train subset in `memorization_lid.jsonl`. Record the development scores separately, then repeat the checks for the other approaches. Use the 256-post-per-task pilot to inspect development predictions before the main experiments. Include team gold before the normalization and robustness experiments.

| Experiment | Architecture | Task | Text | Character features | Rates |
|---|---|---|---|---|---|
| Main scratch | scratch | lid, sentiment separately | normalized | off | 3e-4 and 1e-3 per task |
| Separate pretrained | xlmr | lid, sentiment separately | normalized | off | 1e-5 and 2e-5 per task |
| Joint pretrained | xlmr | joint | normalized | off | 1e-5 and 2e-5 |
| Factorial ablation | scratch | lid, sentiment separately | raw and normalized | off and on | selected scratch LR for each task |
| Recurrent reference | bilstm | lid | normalized | off | 3e-4 |
| Feature reference | TF-IDF + logistic regression | sentiment | raw | off | fixed |

Use dev F1 to select models. The normalized/characters-off scratch run at the selected rate also counts toward the factorial experiment. The earlier checkpoint wins a tie within a run. Choose the smaller LR on a tie across rates. Single-task runs select by task dev macro-F1. Joint training selects by their mean. Report both tasks separately for the joint model.

The separate XLM-R controls use the same per-task schedule per epoch as joint XLM-R. The shorter stream repeats deterministically. Selected epoch can differ with early stopping, so report total task exposure and resource use.

CLI examples with PYTHONPATH=src:

```sh
python -m codeswitch.train --architecture scratch --task lid --lr 0.0003 --epochs 2 --limit-posts 256 --output runs/scratch_lid_pilot
python -m codeswitch.train --architecture xlmr --task lid --paired --view normalized --lr 0.00002 --output runs/xlmr_lid
python -m codeswitch.train --architecture xlmr --task sentiment --paired --view normalized --lr 0.00002 --output runs/xlmr_sent
python -m codeswitch.train --architecture xlmr --task joint --view normalized --lr 0.00002 --output runs/xlmr_joint
python -m codeswitch.baseline --split dev
python -m codeswitch.evaluate runs/xlmr_joint/best.pt --split dev --output runs/xlmr_joint/dev
python -m codeswitch.audit --runs runs
```

The character branch adds --characters. Change the text view between raw and normalized to complete each pair. Freeze configuration choices before evaluating test. For a comparable test table, keep the same split and original-token scoring. Use the demo notebook to load selected models.
