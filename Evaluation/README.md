# Evaluation

Cross-method analyses that read the saved per-claim scores of every method. Nothing here reruns a model or makes a new test evaluation, so the test-once rule (Experiment Card Field 5) is untouched.

## Precision-recall on RAGBench (`precision_recall.py`)

The professor's feedback (Dec 2026): errors are rare (1–2% of RAGBench claims), so AUROC alone hides the false-alarm cost. For every method and subset, this script reports:

1. **AUPRC** next to the base rate, which is what a random ranking scores, with a 95% answer-level bootstrap interval.
2. **Precision at recall 0.80**, with the threshold chosen on **validation** and applied unchanged to **test**, with 95% bootstrap intervals and "flags per error caught". The older number in the results files chose the threshold on test; it is kept only as a reference column.
3. **PR curves** on test.

```bash
.venv/bin/pip install -r Evaluation/requirements.txt
.venv/bin/python Evaluation/precision_recall.py     # about 10 seconds
.venv/bin/python -m unittest discover Evaluation/tests
```

Outputs go to `outputs/`:

| File | Contents |
|---|---|
| `pr_summary.md` | Both tables and the notes, ready for the report |
| `pr_curves.png` | PR curves for FinQA and TAT-QA test |
| `pr_metrics.json` | Every number, plus provenance (git commit, input SHA256s, bootstrap settings) |

**DeBERTa.** Its per-claim score files (`DeBERTa/outputs/ragbench_{finqa,tatqa}_{validation,test}_scores_seed{0,1,2}.csv`) are written by `DeBERTa/run_ragbench.py` but are not in git. Until they are copied in:
- the script reports DeBERTa's test AUPRC from `DeBERTa/results/ragbench_metrics_test.json`;
- its precision-at-recall rows say "needs per-claim scores";
- its curves are not drawn.

Copy the twelve files into `DeBERTa/outputs/` and rerun to fill them in.

**Method notes.**
- **Positive class:** Unsupported. Risk is `1 − score` for the baseline and DeBERTa, and `p_unsupported` for Classical.
- **Bootstrap:** resamples whole answers (2,000 draws, seed 42), because the claims in one answer share a passage.
- **Threshold rule:** the threshold is picked with the same rule as `metrics.precision_at_recall`, the best precision among thresholds with validation recall ≥ 0.80.
- **Decision rule:** the Week 7 decision rule is unchanged. These metrics are additions.
