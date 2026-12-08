# Acceptance check settings (fixed before running)

Recorded 2026-12-07, before AC1 or AC2 has been run. The commit time of this file is the record that the settings were chosen first. If a criterion is missed with these settings, we report that; we do not change the settings afterwards.

## AC1 and AC2 (blind Set 2)

| Item | Value |
|---|---|
| Model | DeBERTa-v3-large, fine-tuned on RAGBench FinQA + TAT-QA (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` start) |
| Checkpoint | `checkpoints/lr1e-05_ep2_seed1` (seed 1, lr 1e-5, 2 epochs) |
| `model.safetensors` SHA-256 | `8e4d692ae282529bb829b01fbc48b1e805d15393365775d428bdedbd31087a94` |
| Setting | seed 1 entry of `results/ragbench_setting.json` |
| Temperature | 0.95 |
| Threshold (lower = upper) | 0.25970410929271937 |
| `ragbench_setting.json` SHA-256 | `851dec0986371cc55873759f619c4898d261bbc313069ccea842597a7aa1028b` |
| UI / code version | tag `week13-demo` (commit `9c6b3e7`) |

**Why the RAGBench setting:** the Set 2 passages are real 10-K text and tables, which look more like RAGBench than the Inserted Error Set lines. Known caveat: on RAGBench validation this setting did not meet the precision target (`precision_target_met_on_validation: false`).

**Set 2 stays sealed.** It is kept outside the repository (Wan Chi's `claimcheck_blind` folder) and has not been run through any model. It will be run once, after the presentation, for the report. Its files are fixed by the hashes in `set2_manifest.json` (created 2026-12-07T03:54:13Z by Wan Chi Kao):

| File | SHA-256 |
|---|---|
| `set2_answers.jsonl` | `00771ec609cee23743a54c92bb8c6f307f485525112c53d84465bd1d6e68fe60` |
| `set2_error_list.csv` | `d0b6df5cacb7be9a16661ea5233d8d2c5ba560baf18fc82f0452c8acab3684a0` |
| `set2_ac2_for_review.csv` | `0b17609fedcaa413147bd7403e04c094f716cb461c8a8bcbc3a580c653ca4cf6` |

## Walkthrough (Data/Walkthrough, W1–W6)

Same checkpoint, with the seed 1 entry of `results/inserted_setting.json`: temperature 0.65, threshold (lower = upper) 0.895632493840511. `inserted_setting.json` SHA-256: `dd04caf315ad4568217c5290fc57a6ebb6e50de27b78f8b2f4be2ad01893ef87`.

## Showcase demo (preselected cases, not acceptance checks)

- Successful check: walkthrough W6 (Cummins, Storyboard B slice), Inserted setting.
- False alarm and human review: walkthrough W1 statement 4 (Tesla net income), Inserted setting. Outside the Storyboard B slice.
- Fallback: the UI started without the checkpoint (`CLAIMCHECK_DEBERTA_CHECKPOINT` pointing to a missing folder) shows the rule-based baseline and says DeBERTa is not loaded.
