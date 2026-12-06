# Recorded synthetic seed-1 checks

Real original seed 1 on an RTX 3090; synthetic development cases only. Source modules matched the recorded main version. No official datasets, training, threshold fitting or browser tests.

- 19 quotation/splitter unit checks passed.
- All 19 returned nonempty quotations matched the source exactly.
- Ten equivalent-format cases, including 20 billion vs 20,000 million, were Supported under the existing pasted-text profile.
- Five genuinely wrong controls were Unsupported under that profile.
- UI backend labels/scores matched direct inference. Max aggregation matched all three windows in the long-source example.
- Empty source returned no fabricated quote, but its label was Unsupported. The UI should require source text before inference.
- Under the separate higher Inserted threshold, one equivalent-format and one Unicode/multiline technical case were Unsupported. This is not a blanket pass across settings.
- No deterministic numerical normalizer was added. These cases do not establish all-format robustness, semantic explanation correctness, formal blind acceptance or user-study completion.

Full synthetic inputs/outputs are in synthetic_model_checks.json and case_results.csv. Provenance contains hashes; model weights and host-specific paths are not included. The Chinese detail is in REPORT_ZH.md.
