# ClaimCheck interface

UI & Evaluation row of the workplan (owner: Sharon). This is the Week 10 MVP from Section 4.5: it takes an existing AI answer and its cited passage, splits the answer into claims, checks each claim, and shows the label, the reason and the highlighted evidence. The person reading the answer makes the final call and can leave feedback.

The app has four pages, switched from the top bar:

| Page | For | What it shows |
|---|---|---|
| **Ask** (`views/chat.py`, the start page) | Anyone with a question about a filing | A chat. Pick a document (the Campbell 10-K excerpt, a RAGBench filing excerpt, or your own uploaded or pasted text) and ask a question. The answer quotes the best-matching lines of the document with numbered citations, and ClaimCheck checks every statement against the document. It runs offline: no language model is called, so answers are quoted text, not written prose. Thumbs up or down is saved to the feedback log. |
| **Check an answer** (`views/assistant.py`) | Stakeholders: financial analysts and individual investors (proposal Section 4.4, Appendix A) | For an answer written by another AI assistant. Pick an example or choose **Ask your own** and enter the question, the AI's answer and its source. Tiles count the statements; the answer is a list of clickable statements, and the selected one shows its status, a one-line reason, the source with the deciding line highlighted, and Agree / Disagree / Need more feedback. **Record** downloads a record of the check; **Options** turns on technical details. |
| **Review workbench** (`views/workbench.py`) | The team, demos and the user test | Dataset pickers, the verifier choice, the review modes, reference labels, the score meter, what-if editing and the feedback log (details below). |
| **Walkthrough** (`views/walkthrough.py`) | The facilitator and volunteers | Runs one participant through their assigned answers from `Data/Walkthrough/`. Each answer is shown "source only" or "source + ClaimCheck" as assigned; the participant marks each statement Correct / Wrong / Not sure and each answer is timed. At the end the answers are scored against the answer key (never shown) and saved to `UI/feedback/walkthrough/<ID>_records.csv` (the `walkthrough_record_template.csv` format) and `<ID>_statements.jsonl`. Uses the Inserted thresholds. |

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r UI/requirements.txt
cd UI && ../.venv/bin/streamlit run app.py
```

This opens <http://localhost:8501>. Run it from `UI/` so the light theme in `UI/.streamlit/config.toml` is used (cream background, navy text, teal accents, matching the slides). To try RAGBench examples, download RAGBench first with `python Baseline/fetch_ragbench.py`. The Inserted Error Set and pasted text work without it.

Tests (no Streamlit, GPU or network needed):

```bash
.venv/bin/python -m unittest discover UI/tests
```

## Stakeholder page

- **Examples:**
  - A Campbell's answer written for the demo from the FY2024 10-K segment figures. It shows all three results, including the Storyboard B mistake (the segment figure presented as total revenue).
  - Two real AI answers from RAGBench validation.
  - Or paste your own.
- **Proposal points it follows:**
  - "Backed by the source" never means "verified as true" (4.4).
  - A "Keep in mind" note says the check covers what the answer says, not what it leaves out. This is the target vs proxy risk in 4.1, using the proposal's one-time acquisition example.
  - Plain one-line reasons for readers without a finance background, who are the most likely to over-trust labels (4.1, Appendix A).
  - Feedback options from Step 16: agree, disagree, need more evidence, better evidence, and an explanation.
  - A record of each check for compliance (Appendix A). It contains no personal details.
- **Verifier:** it uses DeBERTa seed 1 when the checkpoint is available, otherwise the baseline. The footer says which one was used.

## Review workbench

| Spec step | In the interface |
|---|---|
| 05 Claim decomposition | The answer is split with `ClaimSplitter` (one claim per sentence). Each claim is marked in the answer text using the splitter's character offsets. |
| 06–07 Citation and scope check | Each claim is checked by the chosen verifier (see below). |
| 11 Verification result | Each claim gets a label, a score, a plain-language reason, and the technical reason (for the baseline, the named rule that fired). |
| 12 Evidence visualization | The passage line that decided the label is highlighted dark. Other lines the rule compared are highlighted light. The full passage is one click away. |
| 15–16 Human review and feedback | Each claim has a review form: the reviewer's own judgment, optional better evidence picked from the passage, and a comment. |
| Interactive review | Claim chips with Prev/Next, a filter for claims that need review, a score meter with the label cut-offs, search across the passage, and an "Evidence / Full text" switch. A review saves and moves to the next unreviewed claim, and a progress bar shows how many are done. |
| What-if (baseline) | Edit a claim and the baseline re-checks it against the same passage at once. For example, change "entire revenue" to "segment revenue" on `SB-CPB-01` and the label flips from Unsupported to Supported. |
| 23 Verification history | The **Feedback log** tab lists saved reviews, shows the agreement rate, and has a download button. **Record of this check** downloads the claims, labels, reasons, evidence and versions as JSON. |

**Labels.** Following Section 4.4, the labels read "Supported *by the cited source*", "Not supported by the cited source" and "Uncertain: not enough evidence to decide". The page says that Supported does not mean verified as true.

**Review modes.**
- **With labels** is the normal view.
- **Source only** hides every label, score and highlight. It is the comparison condition for user testing in Section 2 ("source text only" vs. "source text plus labels"). Each saved review records which mode was used and how long the reviewer spent, so judgment accuracy and review time can be compared between the two modes.

**Reference labels.** The **Show reference labels** toggle shows the dataset's gold label next to each claim. It is meant for demos and checking. It is off by default and never shown in source-only mode.

## Verifiers

| Verifier | Settings | Needs |
|---|---|---|
| Rule-based baseline (default) | Rules 1.3.0 and support score 1.0.0. Default `Config` for the Inserted Error Set; the RAGBench chosen config and weights for RAGBench and pasted text. | Nothing extra; runs on a CPU. |
| DeBERTa-v3-large, seed 1 (release candidate, `RELEASE_PLAN.md`) | Seed 1's own saved temperature and thresholds: Inserted v2 settings for Inserted claims, RAGBench settings for everything else. The score shown is the calibrated support probability. | `pip install -r DeBERTa/requirements.txt` and the checkpoint folder `DeBERTa/checkpoints/lr1e-05_ep2_seed1/`, which is not in git. Set `CLAIMCHECK_DEBERTA_CHECKPOINT` to use another path. |

When DeBERTa is not available, the sidebar says why and the interface uses the baseline.

**The interface gives the same labels as the logged runs.**
- Inserted Error Set: identical on all 80 validation claims (this is checked by a unit test).
- RAGBench validation, first 400 answers per subset: identical on every claim the splitter cuts the same way as RAGBench (1,483 FinQA claims and 980 TAT-QA claims, 0 differences).
- About 10% of sentences are split differently from RAGBench's own split. For those, the interface shows no reference label instead of guessing.

## Data use

- **RAGBench:** only the **validation** split is offered, so the demo never shows RAGBench test answers.
- **RAGBench ids:** some RAGBench ids are reused for different answers. The interface keeps every answer, adding `~2`, `~3` and so on to repeated ids.
- **Inserted Error Set:** all splits are listed with their split name. The demo default, `SB-CPB-01`, is the Storyboard B claim from the results slides.
- **Feedback:** saved to `UI/feedback/feedback.jsonl`, which is git-ignored. Set `CLAIMCHECK_FEEDBACK_FILE` to use another path.
  - Each record has a random session id and no name or account (Governance plan: data minimisation).
  - Feedback never changes a label. It is stored to be checked against the filing first (Step 17).

## Not in this version

Per Section 7 these come later: retrieval over full filings, the Answer LLM, multilingual views, feedback validation by the Verification LLM, answer correction, and feedback reuse. The interface also does not open the original PDFs. It shows the cited passage text that the verifier read.

## Files

| File | What it does |
|---|---|
| `app.py` | Entry point: the two-page navigation. |
| `views/chat.py` | Ask page (chat). Drawing only; the answerer is `engine.ask`. |
| `views/assistant.py` | Stakeholder page. Drawing only. |
| `views/workbench.py` | Review workbench page. Drawing only. |
| `claimcheck_ui/engine.py` | Loads examples, splits, verifies, finds the evidence, writes the plain-language reasons and the check record, and saves feedback. No Streamlit, so it can be tested. |
| `claimcheck_ui/look.py` | Shared CSS and HTML helpers. |
| `.streamlit/config.toml` | Light theme matched to the slides. |
| `tests/test_engine.py` | 18 tests, including the label match against the logged baseline run, the demo answer, and a stand-in DeBERTa model. |
