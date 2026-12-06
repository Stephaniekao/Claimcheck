# Acceptance and person-with-AI closeout tools

These tools do not train a model or invent acceptance/user-study results. Templates are empty. Store completed gold, blind materials and participant records in a local git-ignored private/ folder.

## AC1/AC2/AC3

A human prepares three reserved blind-error answers and two wholly correct answers. Ten separate error claims must contain two of each type: numbers, reporting_periods, company_names, business_segments, unsupported_conclusions.

Fill showcase_manifest.template.json. Each example needs example_id, group (blind_errors/correct_answers), record_file, answer, source, gold_claims. Each gold claim needs n, text, label; errors also need error_type and preferably relevant_evidence_quotes. Annotate every claim before inference.

Freeze verified material BEFORE the UI run:

    python DeBERTa/acceptance_checks/closeout_tools/grade_showcase.py --manifest private/showcase.json --freeze private/showcase_frozen.json

Place five exports in private/records/:

    python DeBERTa/acceptance_checks/closeout_tools/grade_showcase.py --manifest private/showcase.json --frozen private/showcase_frozen.json --records-dir private/records --output private/acceptance_result.json

AC1 needs at least 9/10 Unsupported or Uncertain with exact, relevant evidence. AC2 allows at most one Unsupported and no more than one-third Uncertain across two correct answers. Missing coverage/relevance is not silently passed. Software cannot certify genuine blindness, semantic gold correctness, or originator sign-off.

## Small person-with-AI walkthrough

This is a proposed minimal plan, not a contractual sample-size requirement: a few consenting volunteers, e.g. 2–3, with anonymous P01/P02 IDs. Each sees eight different single-claim development tasks: four source-only and four source-plus-AI. Never use the reserved blind answers.

Fill study_cases.template.json: sets A and B each have four human-verified tasks, two Supported and two Unsupported. Match length/difficulty before viewing AI outcomes; do not select only cases the model gets right. Hide gold/reference labels.

    python DeBERTa/acceptance_checks/closeout_tools/person_with_ai.py plan --cases private/study_cases.json --participants P01 P02 --output private/assignments.csv

P01 gets source-only A then AI B; P02 gets AI A then source-only B. Each sees each task once. The original card owner can coordinate while the UI owner helps facilitate.

Collect real consent status, judgments and elapsed seconds in the blank CSV templates:

    python DeBERTa/acceptance_checks/closeout_tools/person_with_ai.py analyze --cases private/study_cases.json --assignments private/assignments.csv --participants private/participants.csv --observations private/observations.csv --output private/study_result.json

Outputs: per-person strict accuracy, median time, differences and Uncertain counts. No observations means NOT_RUN; missing data are not imputed. The small walkthrough cannot establish statistical significance or representative analyst performance. For multi-claim answers, do not sum cumulative page timers.

Keep records private and follow the agreed retention/deletion plan.

## FinanceBench readiness

Use financebench_manifest.template.json for 147 non-blind examples plus three reserved IDs. Human-verified sources and claim gold are needed. No model is run:

    python DeBERTa/acceptance_checks/closeout_tools/check_financebench_ready.py --manifest private/financebench.json

All-Supported labels cannot produce AUROC; do not invent errors to obtain it. READY_FOR_REVIEW is not a test result or permission for another held-out evaluation.

## Self-tests

    python -B -m unittest discover DeBERTa/acceptance_checks/closeout_tools

The 21 tests use artificial fixtures, not actual blind-test or participant results.
