# UI checks on the display machine

The recorded rehearsal loaded the real frozen seed 1; it is not browser acceptance or an AC1/AC2 blind test.

1. Make the whole original seed-1 checkpoint available, with its saved settings. Confirm the page actually reports DeBERTa seed 1 rather than the baseline fallback. Score CSVs are not weights.
2. Check labels, support probabilities, reasons, counts, warnings, original-answer positions and highlights. Enable **Show technical details** for scores on the stakeholder page.
3. Development example: claim `Atlas Corp.'s revenue in 2024 was $20 billion.`; source `Atlas Corp.'s revenue in 2024 was $20,000 million.`. The existing pasted-text profile returns Supported.
4. Require nonempty evidence before submission. The existing backend returns Unsupported for empty evidence; the UI can ask for source text and stop before inference, without changing weights or thresholds.
5. Export the actual UI record and separately save the exact original passage as UTF-8. The record's source description is not the full passage.

    python DeBERTa/acceptance_checks/check_quote_exactness.py --record check.json --source original_source.txt --output quote_audit.json

The checker verifies literal source membership, not semantic relevance or faithful internal reasoning. No quotes is NOT_VERIFIED_NO_QUOTES, not a vacuous pass.

See recorded_results for the completed rehearsal and its limits. All ten equivalent-format cases passed under the pasted-text profile; one equivalent-format and one Unicode/multiline technical case were Unsupported under the separate higher Inserted threshold. This is not a blanket pass across profiles.

Use ordinary development cases for integration. Reserved blind material and real participant records stay private. Final browser checks and originator acceptance remain.
