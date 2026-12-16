# Model Card: ClaimCheck, DeBERTa-v3-large (Released Seed 1)

Sections follow Mitchell et al. (2019), *Model Cards for Model Reporting*, Section 4.

Evaluation type: Exploratory (Barocas et al., 2021). This card documents the released model and retains the historical Week 9 baseline evaluation in Appendix A. Results are from the ClaimCheck Final Report, Sections 4–11, Tables 4–6, and Appendix A. RAGBench results use the original recorded labels, which have a known sentence-key mismatch (Section 5 below).

## 1. Model details

- **Team:** Wan Chi Kao, Chengyuan Liu, Sharon Jennifer Justin Devaraj
- **Date:** December 15, 2026 (final model card update; original baseline card: November 10, 2026)
- **Model version:** Fine-tuned DeBERTa-v3-large, seed 1
- **Repository:** https://github.com/Stephaniekao/Claimcheck
- **Evaluation commit:** `53ecda0` (final evaluation documented in the report); demo tag: `week13-demo` (`9c6b3e7`). The rule-based fallback uses Rules 1.3.0 for Inserted v2; its historical RAGBench test used Rules 1.2.0.
- **Model type:** Natural language inference (NLI) verifier for claim–passage pairs.
- **Training algorithm, parameters and features:** Fine-tuned from `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` on RAGBench financial claims. Each claim is compared with evidence windows of up to 512 tokens; the highest window support score becomes the claim score. Training used all Unsupported claims and four Supported claims per Unsupported claim. The selected learning rate was 1e-5 for two epochs. Seeds 0, 1 and 2 were trained separately. Temperature scaling and decision thresholds were selected on validation data, separately for RAGBench and Inserted v2.
- **Release choice:** Seed 1 was chosen after testing using Inserted validation F1. This was a later release choice, not a blind selection.
- **License:** The final report does not specify the repository or checkpoint license. Verify the applicable licenses before redistribution. Dataset licenses are listed in Section 5.
- **Questions to:** ClaimCheck project team.
- **Release status:** Research prototype in shadow mode; not approved for autonomous or general use. When the checkpoint is missing, the deterministic baseline runs with a visible fallback notice.

## 2. Intended use

- **Primary intended uses:** Help people identify financial claims in AI-generated answers that need to be checked against their cited passages. The system splits an answer into sentences, checks each claim, and displays a label, support score, fixed reason and highlighted evidence line for human review.
- **Primary intended users:** Financial analysts, individual investors and finance students who can review the cited evidence. Indirect stakeholders include clients, portfolio managers, loan approval managers and investor relations staff.
- **Out-of-scope uses:** Automatic approval of financial reports, investment or loan decisions, financial advice, full-document retrieval, automatic answer correction, and multilingual verification. The model checks support from the provided passage, not whether a claim is true in the world. It cannot detect a missing fact, an incorrect source, or a misleading but supported statement.
- **Operating conditions:** English text; local inference without a paid API. A five-statement answer takes approximately 12–19 seconds on a laptop CPU. The system is not suited to bulk verification. The feedback log does not update the model, its labels or its thresholds.

## 3. Factors

- **Relevant factors:** Dataset, claim type, numerical reasoning, evidence format, reporting scope, language, document type and users' ability to interpret financial evidence.
- **Evaluation factors:** Dataset and claim type can be identified from the available test data. Inserted v2 additionally allows comparison of general claims and segment-as-total claims (Storyboard B). These are instrumentation factors, not demographic groups. The evaluation data does not contain users' financial knowledge or other demographic information.

| Stakeholder relevance | Factor type | Groups | How identified | n per group |
|---|---|---|---|---|
| Analysts and investors | Instrumentation | RAGBench FinQA / TAT-QA | Official dataset subset | 12,836 / 12,248 |
| Analysts and investors | Instrumentation | FinQA calculation / no number | Claim type | 5,948 / 1,808 |
| Analysts and investors | Instrumentation | TAT-QA calculation / short piece or heading | Claim type | 4,381 / 3,202 |
| Analysts and investors | Instrumentation | Inserted v2 general / segment | Dataset slice | 30 / 50 |
| Intended users | User group (exploratory pilot only) | Some finance exposure / no finance background | Participant background | 1 / 2 people |

Claim-type groups are reported within their dataset; they are not presented as an exhaustive partition. The pilot is too small and includes a team member who knew the system, so no reliable demographic or user-group performance comparison can be made.

## 4. Metrics

- **Positive label:** Unsupported (shown as Not backed in the interface). Supported is shown as Backed.
- **Strict recall:** TP / (TP + FN); only an Unsupported prediction counts as a caught error. Lenient recall also counts Uncertain predictions for methods that can abstain.
- **Precision:** TP / (TP + FP). **F1:** 2TP / (2TP + FP + FN).
- **False-alarm rate (FA):** FP / (FP + TN), the fraction of Supported claims incorrectly flagged.
- **AUROC:** Ranking ability for Unsupported claims. The displayed score represents support, so higher error-ranking scores correspond to lower support scores.
- **Calibration:** Expected calibration error (ECE) with 10 equal-width bins; temperature scaling is fitted on validation data. A calibrated score is not a guarantee that a claim is correct.
- **Decision threshold:** Each seed has saved, dataset-specific settings. Pasted text uses the RAGBench setting; Inserted walkthroughs use the Inserted setting (0.896 in the reported seed 1 example). The two thresholds coincide for released DeBERTa, so it does not abstain through an Uncertain band. RAGBench validation did not achieve the 0.60 precision target; settings maximizing F1 under the one-third Uncertain cap were used instead. Exact settings are in the saved model artifacts, not inferred here.
- **Uncertainty:** Group-level rates below have 95% Wilson intervals and explicit numerators and denominators. Mean ± sample SD across seeds measures seed variation, not a confidence interval over new examples.

## 5. Evaluation data

| Dataset | Source / license | Evaluation size | Label source |
|---|---|---|---|
| RAGBench FinQA | RAGBench, CC BY 4.0 | 12,836 official test claims | Sentence-level GPT-4 annotations from RAGBench |
| RAGBench TAT-QA | RAGBench, CC BY 4.0 | 12,248 official test claims | Sentence-level GPT-4 annotations from RAGBench |
| Inserted Error Set v2 | Team-generated from public SEC 10-K XBRL data | 80 test claims, 40 Supported and 40 Unsupported | Team-generated correct facts and single-error counterparts |
| FinanceBench | CC BY-NC 4.0 | 150 questions (147 test and 3 showcase) | Reference answers from FinanceBench authors; prepared but not evaluated |

Inserted v2 contains 400 claims from 40 companies, split by company into 240 training, 80 validation and 80 test claims. Companies appearing in RAGBench or FinanceBench were excluded from its company pool. The test set includes 15 Supported and 15 Unsupported general claims and 25 Supported and 25 Unsupported segment claims. The seven error types include Small Numerical, Transposed Digits, Flipped Sign, Temporal, Metric Confusion, Unit and Segment vs. Total. The six walkthrough cases were drawn from the Inserted training split; they are illustrative, not independent test cases. The blind AC1/AC2 set was prepared from five other screened companies but has not been evaluated.

**Known label issue:** RAGBench sentence keys such as `b` and `b.` did not match in the original data-reading pipeline, causing some Unsupported claims to be interpreted as Supported. This affected both training and evaluation labels. All RAGBench metrics here retain the original recorded labels; corrected measurements were not archived for this submission, and correcting evaluation alone would not repair the trained weights. Inserted v2 is unaffected. RAGBench also contains potentially incorrect GPT-4 annotations.

**Data provenance:** Inserted v2 source snapshots, locked company split, and output hashes are under `Data/Inserted Error Set/` in `reproducibility_manifest_400.json`, `output_sha256_400.csv`, and `locked_company_split_40.csv`. The final report records the manifest SHA-256 prefix `84182eaf...`; consult the manifest for the full hash. RAGBench downloads are checked by `Baseline/fetch_ragbench.py`. Reference answers and gold labels are not model inputs.

## 6. Training data

- **Dataset and split:** RAGBench FinQA and TAT-QA official training split (163,878 claims) and validation split (21,543 claims). Under the original labels, Unsupported represents approximately 1.8% of training claims and 1.3% of validation claims. Training used every Unsupported claim and sampled four Supported claims per Unsupported claim.
- **Training versus calibration:** DeBERTa was never trained on Inserted v2. Its Inserted validation split was used for dataset-specific calibration and thresholds, and Inserted validation F1 was used for the release choice. FinanceBench was not used for tuning. The blind AC1/AC2 set was kept outside the repository.
- **Hyperparameter selection:** Seed 0 was used to compare learning rates 1e-5 and 2e-5 and one versus two epochs. The best validation AUROC setting (1e-5, two epochs) was reused for seeds 1 and 2. Search and training took 2.74 GPU hours on an RTX 3090.
- **Reproducibility:** See `DeBERTa/README.md`, `DeBERTa/results/`, `.python-version` (Python 3.14.0) and the pinned dependency files. The full multi-model comparison does not have a single completed smoke reproduction command. The 1.74 GB checkpoint is outside version control and no hash check is performed on load (technical debt).
- **Limitations:** The original RAGBench training labels have the sentence-key issue described above. User feedback is not used as training data.

## 7. Quantitative analyses

### Overall test results: released seed 1

Unsupported is positive. Values in the RAGBench rows use the original labels. F1 for the RAGBench rows is calculated from the reported TP, FP and FN counts; these are seed 1 results, not three-seed means.

| Dataset | n | Strict recall | Precision | F1 | False-alarm rate |
|---|---:|---|---|---:|---|
| RAGBench FinQA | 12,836 | 33/222 = 0.149 | 33/173 = 0.191 | 0.167 | 140/12,614 = 0.011 |
| RAGBench TAT-QA | 12,248 | 35/147 = 0.238 | 35/352 = 0.099 | 0.140 | 317/12,101 = 0.026 |
| Inserted v2 test | 80 | 39/40 = 0.975 | 39/43 = 0.907 | 0.940 | 4/40 = 0.100 |
| Storyboard B (Inserted segment slice) | 50 | 25/25 = 1.000 | 25/25 = 1.000 | 1.000 | 0/25 = 0.000 |

Released seed 1 Inserted ECE is 0.056. The RAGBench test flags are mostly false alarms under the recorded labels, and most Unsupported claims are missed.

### Model comparison: historical recorded results

The following table preserves Final Report Table 4. DeBERTa values are means ± sample SD across seeds 0, 1 and 2, not the released seed 1 results. Classical results are identical across seeds 42, 43 and 44. Baseline is deterministic. RAGBench uses original labels; exact baseline RAGBench confusion counts are not provided in the report.

| Method | Dataset | AUROC | Strict recall | Precision | F1 | ECE |
|---|---|---|---|---|---|---|
| Baseline | FinQA | 0.572 | 0.180 | 0.051 | 0.079 | N/A |
| Baseline | TAT-QA | 0.463 | 0.048 | 0.023 | 0.031 | N/A |
| Baseline | Inserted v2 | N/A | 1.000 | 1.000 | 1.000 | N/A |
| Classical | FinQA | 0.635 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.003 pooled |
| Classical | TAT-QA | 0.589 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.003 pooled |
| Classical | Inserted v2 | N/A | 0.000 | Undefined | 0.000* | 0.459 ± 0.000 |
| DeBERTa | FinQA | 0.811 ± 0.007 | 0.189 ± 0.055 | 0.169 ± 0.030 | 0.172 ± 0.005 | 0.030 ± 0.007 |
| DeBERTa | TAT-QA | 0.787 ± 0.005 | 0.263 ± 0.062 | 0.092 ± 0.014 | 0.134 ± 0.009 | 0.051 ± 0.008 |
| DeBERTa | Inserted v2 | N/A | 0.992 ± 0.014 | 0.796 ± 0.096 | 0.881 ± 0.051 | 0.079 ± 0.023 |
| LLM judge | All splits | Not run | Not run | Not run | Not run | Not run |

*Classical made no Unsupported predictions on Inserted v2. Precision is undefined; F1 is zero using the confusion-count formula, although the saved report leaves it undefined. The pooled Classical ECE is not a separate estimate for each RAGBench subset.

Storyboard B strict recall (25 errors) was 1.000 for Baseline, 0.000 for Classical, and 1.000 ± 0.000 for DeBERTa. The three-seed Inserted ECE of 0.079 has a company-bootstrap interval of [0.026, 0.151], so the calibration target remains uncertain.

**Model selection:** Field 10 required Inserted strict recall ≥ 0.80 and precision ≥ 0.60, RAGBench AUROC ≥ 0.75, ECE ≤ 0.10 where applicable, and Storyboard B recall ≥ 0.80. DeBERTa's three-seed means meet these numeric targets. The cross-dataset application of the Field 8 Uncertain cap was added after observing results and excluded the baseline (around 73% Uncertain on RAGBench). Under this interpretation DeBERTa was selected; without that cap, the baseline would win on Inserted F1. This is not a preregistered blind model selection or deployment approval.

### Unitary and intersectional results: released seed 1

Rates are given as count, value and 95% Wilson interval, following Final Report Tables 5 and 6. Dataset-only rows are unitary; dataset × claim-type rows are intersectional. Small denominators (under 30) are marked with an asterisk.

| Group | n | Strict recall | Precision | False-alarm rate |
|---|---:|---|---|---|
| FinQA, all | 12,836 | 33/222, 0.149 [0.108, 0.201] | 33/173, 0.191 [0.139, 0.256] | 140/12,614, 0.011 [0.009, 0.013] |
| FinQA × calculation | 5,948 | 8/70, 0.114 [0.059, 0.210] | 8/45, 0.178 [0.093, 0.313] | 37/5,878, 0.006 [0.005, 0.009] |
| FinQA × no number | 1,808 | 2/14, 0.143 [0.040, 0.399]* | 2/8, 0.250 [0.071, 0.591]* | 6/1,794, 0.003 [0.002, 0.007] |
| TAT-QA, all | 12,248 | 35/147, 0.238 [0.176, 0.313] | 35/352, 0.099 [0.072, 0.135] | 317/12,101, 0.026 [0.023, 0.029] |
| TAT-QA × calculation | 4,381 | 4/21, 0.190 [0.077, 0.400]* | 4/82, 0.049 [0.019, 0.119] | 78/4,360, 0.018 [0.014, 0.022] |
| TAT-QA × short piece or heading | 3,202 | 0/21, 0.000 [0.000, 0.155]* | 0/26, 0.000 [0.000, 0.129]* | 26/3,181, 0.008 [0.006, 0.012] |

| Group | n | Strict recall | False-alarm rate |
|---|---:|---|---|
| Inserted v2 × segment | 50 | 25/25, 1.000 [0.867, 1.000]* | 0/25, 0.000 [0.000, 0.133]* |
| Inserted v2 × general | 30 | 14/15, 0.933 [0.702, 0.988]* | 4/15, 0.267 [0.109, 0.520]* |
| Walkthrough W1–W5, general | 25 | 10/10, 1.000 [0.722, 1.000]* | 9/15, 0.600 [0.357, 0.802]* |
| Walkthrough W6, segment | 5 | 2/2, 1.000 [0.342, 1.000]* | 0/3, 0.000 [0.000, 0.562]* |

All marked groups should be read as exploratory warnings, not firm population estimates. The six non-segment error types in Inserted v2 have only one to three Unsupported claims each; individual DeBERTa rates are not reported for those types. Segment errors have 25 Unsupported claims and are reported separately.

### REAL pilot: human performance

Three participants caught 8/18 errors in each condition, with and without ClaimCheck (0.444, Wilson 95% interval [0.246, 0.663]). One participant was a team member familiar with the system and had some finance exposure; two had no finance background. The two without finance background caught only one error each when the tool was shown. No clear improvement was demonstrated. This is not a blind test with professional analysts or evidence of benefit across user groups.

### Failure cases

| Case | Recorded result | Impact / interpretation |
|---|---|---|
| FinQA `finqa_6928`, claim i | Unsupported scope error predicted Backed, support score 0.996 | Correct numbers and calculation may conceal the wrong reporting scope; a high score can be misleading. |
| TAT-QA `finqa_test_1330`, claim a | Model flagged the claim, score 0.0017; recorded label Supported | The source appears not to support the claim; possible GPT-4 annotation error. Original test label was retained. |
| Walkthrough W1, statement 4 | Correct net income flagged, score 0.01469 | Different formatting of the same number may confuse the model; users can disagree and select the correct evidence. |

## 8. Ethical considerations

- **Data:** Public financial filings and constructed claims do not represent all real-world financial errors. RAGBench labels have both a known preprocessing mismatch and possible annotation errors. The data is predominantly English and US-company focused.
- **Human impact:** A missed error can enter an analyst's report and affect downstream decision makers. False alarms increase workload and can teach users to ignore flags. Users without financial knowledge may struggle to act even on correct flags.
- **Mitigations:** Display the cited passage, label, support score, fixed reason, evidence line and active checker. Remind users that Backed means supported by the cited passage, not verified truth. Users may Agree or Disagree and provide evidence and a note; feedback has no effect on predictions. Fixed splits, stored source files and logged results support reproducibility.
- **Privacy and governance:** Use public data for research. Pilot records contain no names and are to be deleted within 30 days after final grades. User feedback is not used for training. The sealed acceptance answers remain outside the repository. FinanceBench's non-commercial license must be respected.
- **Security and monitoring:** The threat model identifies evasion and feedback poisoning. A test with 1,000 Disagree records left the five W1 labels and scores unchanged. `MONITORING.md` and `UI/monitor.py` cover a W6 canary, disagree rate, flag drift and fallback share. Disagreement is a proxy, not a verified error rate. A disagree rate above 0.30 over at least 50 reviews or a failing canary triggers review and possible recalibration/retraining. See `THREAT_MODEL.md` and `RELEASE_PLAN.md`.

## 9. Caveats and recommendations

- **Coverage:** Non-English text, non-US filings, small companies, 10-Q filings, scanned PDFs and user demographics are not adequately covered. Do not claim generalization to those settings.
- **Weak groups:** Short TAT-QA pieces (0/21 errors caught) and general Inserted claims (4/15 correct claims flagged) need attention. DeBERTa handles clean segment errors well but can miss scope errors in real free text. It does not explicitly normalize units or perform arithmetic.
- **Calibration and transfer:** The RAGBench and Inserted settings differ; the same claim can receive different labels on different app pages. No abstention band is present, and calibration on new data is unproven.
- **Release gate:** The project remains in shadow mode. To leave shadow, it requires strict recall ≥ 0.80 on at least 100 reviewer-checked statements; Storyboard B recall ≥ 0.80 on at least 25 segment-as-total errors; reviewer agreement at least as high as the baseline; and false-alarm rate ≤ 0.30 on at least 50 correct general claims. The observed 4/15 false alarms do not establish passage of the latter gate; the 9/15 walkthrough false alarms additionally warn of poor general-claim performance. These criteria were quantified after the results. Canary and general use add a disagree-rate limit of 0.30 over 50 and 100 reviews, respectively.
- **Rollback:** The deterministic baseline is the tested fallback. On December 14, the fallback started in 0.8 seconds and checked W6 in 2.7 seconds with the expected five labels and visible notice. This establishes fallback behavior on the known case, not general reliability.
- **Outstanding evaluation:** FinanceBench and the sealed AC1/AC2 checks have not been run. Corrected RAGBench labels and retrained-model results are not archived. The pilot does not show a user benefit; broader counterbalanced studies with financial analysts are needed.
- **Recommendations:** Repair the RAGBench sentence-key pipeline and retrain before reporting corrected performance; add numerical normalization and arithmetic checks; recalibrate on realistic general 10-K claims; complete the sealed acceptance and FinanceBench evaluations using committed settings; increase sample sizes and test users with different levels of financial expertise. Use ClaimCheck only as a human review aid.
- **Cross-team review notes (Week 9):** Specific reviewing-team feedback was not documented in the supplied materials. The final report describes the later addition of precision-recall curves after professor feedback; these are historical-label results and do not replace release settings.

## Appendix A. Historical Week 9 baseline evaluation

This section preserves the original baseline findings separately from the DeBERTa release. The baseline is a deterministic numerical normalization and keyword matching checker, not a trained model. Its Week 9 Inserted v2 test used Rules 1.3.0 / Normalizer 1.3.0, commit `fafeaee`; the official RAGBench evaluation used Rules 1.2.0. Training data informed the keyword list and training/validation data informed the sign check. A later support score does not change labels and is not calibrated confidence.

The baseline caught 40/40 Inserted errors with 40/40 precision, F1 1.000. On Storyboard B it caught 25/25 errors with 25/25 precision. Its RAGBench results are shown in the comparison table, with historical labels and unavailable exact confusion counts.

| Factor | Group | Strict recall | 95% Wilson interval |
|---|---|---|---|
| Dataset type | General | 15/15 = 1.00 | [0.80, 1.00] |
| Dataset type | Storyboard B | 25/25 = 1.00 | [0.87, 1.00] |
| Error type | Small Numerical | 3/3 = 1.00 | [0.44, 1.00] |
| Error type | Transposed Digits | 2/2 = 1.00 | [0.34, 1.00] |
| Error type | Flipped Sign | 1/1 = 1.00 | [0.21, 1.00] |
| Error type | Temporal | 3/3 = 1.00 | [0.44, 1.00] |
| Error type | Metric Confusion | 3/3 = 1.00 | [0.44, 1.00] |
| Error type | Unit | 3/3 = 1.00 | [0.44, 1.00] |
| Error type | Segment vs. Total | 25/25 = 1.00 | [0.87, 1.00] |
| Dataset type × Error type | General × Small Numerical | 3/3 = 1.00 | [0.44, 1.00] |
| Dataset type × Error type | General × Flipped Sign | 1/1 = 1.00 | [0.21, 1.00] |
| Dataset type × Error type | Storyboard B × Segment vs. Total | 25/25 = 1.00 | [0.87, 1.00] |

The controlled evidence states one fact per line, which suits the baseline. Perfect recall in small groups does not establish general reliability. The baseline labeled approximately 73% of RAGBench claims Uncertain and had low ranking and recall performance on real answers.

## References

- Mitchell, M., et al. (2019). *Model Cards for Model Reporting*. FAT* '19. https://doi.org/10.1145/3287560.3287596
- Barocas, S., et al. (2021). *Designing Disaggregated Evaluations of AI Systems: Choices, Considerations, and Tradeoffs*. AIES '21. https://doi.org/10.1145/3461702.3462610
- ClaimCheck Team (2026). *ClaimCheck Final Report*, Sections 4–11, Tables 4–6 and Appendix A.
- Friel, R., Belyi, M., & Sanyal, A. (2024). *RAGBench: Explainable benchmark for retrieval-augmented generation systems*. https://arxiv.org/abs/2407.11005
- He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing*. https://arxiv.org/abs/2111.09543
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of modern neural networks*. https://proceedings.mlr.press/v70/guo17a.html
