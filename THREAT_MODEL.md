# Threat model

Written on 14 December 2026 (Week 14), after the Week 13 demo. Categories follow Papernot et al. (2018): attacks on **integrity** at training time (poisoning) or inference time (evasion), on **confidentiality**, and on **availability**.

## System and assets

- **What runs:** a local Streamlit app (`UI/`) with the frozen DeBERTa-v3-large seed 1 checkpoint and two saved threshold settings; the rule-based baseline as fallback. No network calls, no paid API, no generative model.
- **Inputs an outsider controls:** the AI answer and the source text pasted into **Ask your own** or uploaded on the **Ask** page; Agree / Disagree / Need more clicks and notes.
- **Assets:** the correctness of the labels an analyst relies on; the checkpoint and settings; the feedback log (no names, a random session id).
- **Out of scope:** the analyst's own machine security; the AI assistant that wrote the answer; the original SEC filings.

## The two most likely threats

### 1. Evasion at inference time (integrity)

An answer is worded so that a wrong statement passes. This needs no access to the model: anyone who writes or edits the AI answer can do it, on purpose or not.

- **Known weak spots** (observed, not hypothetical):
  - **Same number, wrong period:** the rule-based baseline marks "net income was $2,221.2 million in 2025" as Supported when the source gives that figure for 2024. DeBERTa catches this probe (score 0.006), so it is mainly a fallback risk.
  - **Unit and arithmetic rewording:** DeBERTa marks a correct "$20 billion" against "$20,000 million" as not backed (0.17) and a correct "about 45% of revenue" as not backed (0.10). These are false alarms, but they show the model reads surface form, so a rewording could also move a wrong statement the other way.
  - **Wrong source:** the checker only compares the answer with the text it is given. A wrong or doctored source makes a wrong answer look backed.
- **Defenses:** every label is shown with its evidence line and the source; the footer says *Backed* means "supported by the cited source, not that it is true"; the analyst makes the final decision; the record of each check stores the source text so it can be audited.
- **Residual risk:** high for pasted sources. Not tested systematically: the probes above are single hand-written cases.

### 2. Poisoning through the feedback log (integrity, training time)

If Agree / Disagree feedback were fed back into training or recalibration, a user (or a careless habit) could flood it with wrong judgments and shift the model.

- **Defense:** feedback never changes a label, a score, a threshold or the weights. It is only appended to `UI/feedback/feedback.jsonl`, read back only by the workbench's log tab and `UI/monitor.py`, and must be checked against the filing before any use (MONITORING.md, retraining trigger step 2).
- **Tested (14 December 2026):** 1,000 Disagree records were written against every statement of walkthrough W1, then W1 was checked again with a fresh model. All five labels and scores were identical before and after (Supported 0.9403; Unsupported 0.0194, 0.5677, 0.0144, 0.3570).
- **Residual risk:** low now; it returns the moment feedback is used for recalibration without the filing check.

## Other threats considered

| Threat | Category | Why it is less likely here | Defense |
|---|---|---|---|
| Missing or corrupted checkpoint | Availability | The checkpoint is a 1.74 GB file outside git, copied by hand between machines | Fallback to the rule-based baseline with a visible notice (shown in the Week 13 demo; rehearsal in `RELEASE_PLAN.md`); the monitoring canary fires on fallback |
| Model extraction or membership inference | Confidentiality | The app runs locally for one user; there is no public query interface | None needed while local; rate limits and logging if it were ever served |
| Exposure of private text in the feedback log | Confidentiality | Users may paste non-public documents | The log stores no names; it is git-ignored; it should be deleted after review (governance plan) |

## Operational piece shown in Week 13

The fallback path: a second copy of the app started without the checkpoint showed "DeBERTa is not loaded" and labelled every result *Rule-based baseline*, and still caught the Storyboard B error in W6.
