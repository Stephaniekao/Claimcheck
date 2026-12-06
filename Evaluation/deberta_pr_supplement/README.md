# Saved-prediction PR supplement

Completed three-method results are in [recorded_results](recorded_results/): AUPRC/base rate, answer-bootstrap intervals, validation-selected recall-0.80 operating points, test precision/actual recall, and PR curves. DeBERTa seeds 0/1/2 are individual models, not an ensemble.

**Label policy:** original saved historical labels, including the known sentence-key formatting limitation. These are not corrected-label results. They are post-hoc supplemental statistics, not model selection or deployment-threshold changes.

No model inference/training or original dataset loading was performed. The 18 allowlisted prediction files are unchanged. Existing shared Evaluation/outputs files were not overwritten.

## Statistics (only when a repeat is explicitly intended)

Install Evaluation/requirements.txt in the chosen analysis environment alongside NumPy/pandas:

    python -B Evaluation/deberta_pr_supplement/run_saved_pr.py

The supplemental threshold is selected on validation, then applied unchanged to saved test scores; test recall need not equal 0.80. A COMPLETE marker prevents an accidental repeat in the same output directory. No script publishes to GitHub.

The statistics were computed from a local working tree before publication. Actual evaluator/wrapper hashes, input SHA256s and package versions are recorded. Archived executed sources are provided for provenance; the publication commit is not claimed to be the original training/run commit.

## Re-render derived points without reading predictions

    python Evaluation/deberta_pr_supplement/render_recorded_curves.py

Only recorded metrics and PR-point CSVs are read. Full-range and low-precision views are shown; seed 1 is solid and seeds 0/2 are faint. Each panel has its own random-ranking base rate.
