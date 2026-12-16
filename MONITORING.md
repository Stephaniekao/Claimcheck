# Monitoring

ClaimCheck is a local research prototype. Its only production-like signal is the analyst's own review: each Agree / Disagree / Need more click is saved to `UI/feedback/feedback.jsonl` (git-ignored, no names or accounts) with the label shown, the calibrated score, the checker and its versions. This file says what we check, what counts as drift, and when we would recalibrate or retrain.

Written on 14 December 2026 (Week 14), after the Week 13 demo and after all results were seen. The thresholds below are set by judgment, not tuned on any data, and none has fired on real use: the log holds 4 reviews from the demo.

## Checks

Run `.venv/bin/python UI/monitor.py` (exit status 1 if any check fires; `--no-canary` skips the model).

| Check | What it reads | Fires when | Action |
|---|---|---|---|
| **Canary** (known input, known output) | Walkthrough W6 (Cummins, Storyboard B slice), checked by the live checker | Labels differ from Unsupported, Unsupported, Supported, Supported, Supported, or the checker is not DeBERTa seed 1 | Stop and check the checkpoint, thresholds and code version before anyone uses the results |
| **Disagree rate** | Agree / Disagree reviews in the log | More than 0.30 of reviews disagree with the label shown, once at least 50 reviews exist | Retraining trigger (below) |
| **Flag drift** | Share of logged statements labelled Unsupported, latest 50 vs the 50 before | The share moves by more than 0.15 | Look at the inputs in the window: new filing format, units, companies |
| **Fallback share** | Checker named in each record | Any record on the rule-based baseline | Confirm it was intended (e.g. the rollback) and not a missing checkpoint |

Tested on 14 December: the canary passes on the real checkpoint and fires with the checkpoint path pointed at a missing folder; on a synthetic log of 120 reviews where disagreement and flagging rise in the second half, the disagree and flag-drift checks fire (0.35 > 0.30; 0.30 → 0.50).

## Drift signal

We do not have analyst ground truth at run time, so we watch two proxies, in the spirit of error-rate monitoring for concept drift (Gama et al., 2014):

- **Disagreement as an error proxy.** When analysts disagree with more labels, the relation between inputs and correct labels has likely moved (concept drift), for example new reporting language that the model scores as unsupported.
- **Flag share as an input proxy.** A sudden change in how many statements are flagged suggests the inputs have changed (data drift), for example longer passages, tables, or new units.

Expected sources of drift for this system: new fiscal years and companies, filings with tables rather than one fact per line, answers written by a different AI assistant, and text pasted by users (which always uses the RAGBench setting).

## Retraining trigger

Recalibrate first, retrain only if recalibration is not enough:

1. **Trigger:** disagree rate above 0.30 over at least 50 reviews, or the canary fails after a code or data change.
2. **Check the feedback against the filing** (UI Step 17). A disagreement counts only if the cited source really supports the analyst.
3. **Recalibrate:** refit the temperature and threshold on a fresh labelled validation set of at least 200 statements, including at least 50 correct general claims (the Week 9 weak group: 4/15 false alarms on the Inserted test, 9/15 in the walkthrough).
4. **Retrain** only if recalibration cannot bring the false-alarm rate on correct general claims to 0.30 or below while keeping Storyboard B recall at 0.80 or above.

## Feedback loop to watch

If analysts learn that ClaimCheck raises many false alarms, they may start clicking Agree or Disagree by habit. The log would then show a falling disagree rate that reflects habit, not a better model; if that feedback were reused for recalibration, the model would learn from its own unchecked labels. Two safeguards catch this: the canary uses a fixed known answer that does not depend on user feedback, and feedback is used only after it has been checked against the filing (Step 2 above). A falling `seconds_on_page` together with a falling disagree rate is the warning sign.

## Not yet done

- The checks run by hand; nothing schedules them.
- The log has 4 real reviews, so the disagree and drift checks have not been armed by real use.
- AC1/AC2 (blind Set 2) have not been run; their settings are fixed in `DeBERTa/acceptance_check_settings.md`.
