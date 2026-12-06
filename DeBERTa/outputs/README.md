# Original saved DeBERTa score files

These 12 CSV files are the original saved validation/test predictions from the
frozen three-seed DeBERTa release (seeds 0, 1, 2; FinQA and TATQA).
They are not predictions from the later corrected-label seed-0 experiment.
No training, inference, threshold selection or evaluation was performed to publish them.

The filenames match the inputs expected by `Evaluation/precision_recall.py`.
`score` is support probability; Unsupported risk is `1 - score`.
Each CSV also retains the selected evidence window. These files support saved-case
and metric displays; they are not model checkpoints for scoring new UI inputs.

## Historical label limitation

The files are preserved byte-for-byte, including their original `label` column.
The historical loader compared sentence references literally, so keys such as
`b` and `b.` could fail to match and some annotated Unsupported claims were read
as Supported. This affects claim-level gold labels; the saved predictions have
not been edited. It does not change answer-level `adherence_score` gold.

At publication, `Evaluation/precision_recall.py` reads the CSV `label` column
directly. Its outputs therefore use the historical labels unless the evaluator
explicitly applies the sentence-key correction. Label those results accordingly;
do not describe them as corrected-label results. The separate measurement
correction audit must not be used to select a new model.

For supplemental precision at recall 0.80, choose the threshold on validation
and report test precision and actual recall at that unchanged threshold.
Reading saved scores is distinct from rerunning a model; this upload performs neither.

## Integrity

`score_files_manifest.json` records the byte count and SHA256 of every file.
All 12 match the originals recorded in the completed measurement audit.
The scoped `.gitattributes` disables newline conversion for these CSV files.
Only this folder is added by the upload; existing model code, settings and
teammates' files are unchanged.
