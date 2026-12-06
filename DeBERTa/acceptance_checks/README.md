# Acceptance rehearsal checks

These checks use only synthetic development examples and the original frozen seed-1 checkpoint.
They do not read official train/validation/test datasets, blind answers, or saved test predictions.
They do not train, tune thresholds, add preprocessing, update weights, or replace the release.
No code or results are pushed automatically.

## Scope fixed before inference

- Load the real seed-1 model on CUDA; use the saved settings unchanged.
- AC5: one exact contract example (20 billion vs 20,000 million), nine additional equivalent-format examples, two same-format controls, five genuinely wrong controls.
- Technical checks: exact source quotations with Unicode/whitespace, multiple evidence windows, and empty-source behavior.
- Main labels use the existing UI pasted-text/RAGBench profile. Inserted settings are shown separately as a sensitivity check, not selected after seeing results.
- An equivalent example passes the AC5 behavior if it is not labelled Unsupported. Also report whether it is positively Supported; Uncertain is not treated as a correct supported decision.
- Wrong controls report Unsupported/Uncertain/Supported separately; passing format examples alone cannot establish useful error detection.
- AC3 checks literal source membership, not whether the quote is relevant or proves the model's decision. A joined model-input window is not treated as a verbatim quotation.
- No quotes is recorded as NOT_VERIFIED_NO_QUOTES, not a vacuous pass.
- The long-source case also checks max-over-windows aggregation against separately scored windows.
- These are development rehearsals, not originator sign-off or an independent test score. AC1/AC2 remain untouched.

## Run locally

Use the project's existing GPU environment; do not install a second training environment.

    python -B DeBERTa/acceptance_checks/run_model_checks.py --checkpoint PATH_TO_lr1e-05_ep2_seed1

## Check quotations from the actual UI without a GPU

Export its record of the check and save the original pasted passage as UTF-8 text:

    python DeBERTa/acceptance_checks/check_quote_exactness.py --record check.json --source original_source.txt --output quote_audit.json

Exit 0 = all nonempty quotations match exactly; 1 = a mismatch; 2 = no quotations to verify.
An absent quotation is listed separately, so a UI can display “no evidence found.”

Do not use the reserved blind answers to debug this harness. A final visual check of label counts,
warning banner, visible score/reason and highlighting still needs the actual UI.
