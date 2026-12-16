"""Monitoring checks for the ClaimCheck interface (see MONITORING.md).

Reads the feedback log and runs a known-answer canary. Prints a report and exits with
status 1 if any check fires, so it can run from cron or CI.

    .venv/bin/python UI/monitor.py                      # UI/feedback/feedback.jsonl
    .venv/bin/python UI/monitor.py --log path/to/feedback.jsonl --no-canary

Checks (thresholds are set in MONITORING.md, not tuned on data):
  1. canary       W6 (Cummins) must give Unsupported, Unsupported, Supported x3, and the
                  checker must be DeBERTa seed 1. Fires on any difference or on fallback.
  2. disagree     Share of Agree/Disagree reviews that disagree with the label shown.
                  Fires above DISAGREE_MAX once at least MIN_REVIEWS reviews exist.
  3. flag drift   Share of reviewed statements labelled Unsupported, latest window vs the
                  window before it. Fires if it moves by more than FLAG_SHIFT_MAX.
  4. fallback     Share of logged checks that ran on the rule-based baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claimcheck_ui import engine as E  # noqa: E402

DISAGREE_MAX = 0.30      # retraining/recalibration trigger
MIN_REVIEWS = 50         # minimum reviews before the disagree check can fire
WINDOW = 50              # reviews per drift window
FLAG_SHIFT_MAX = 0.15    # absolute change in Unsupported share between windows
CANARY = ("demo-walkthrough-W6", ["Unsupported", "Unsupported", "Supported", "Supported", "Supported"])


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def canary() -> tuple[bool, str]:
    ok, why = E.deberta_status()
    if not ok:
        return False, f"DeBERTa not loaded ({why}); running on the baseline fallback"
    ex = next(x for x in E.demo_examples() if x.id == CANARY[0])
    res = E.DebertaVerifier().verify(ex)
    got = [c.label for c in res.claims]
    if got != CANARY[1]:
        return False, f"W6 labels changed: expected {CANARY[1]}, got {got}"
    return True, f"W6 labels as expected ({res.verifier})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=E.FEEDBACK_FILE)
    ap.add_argument("--no-canary", action="store_true", help="skip the model canary (no checkpoint needed)")
    a = ap.parse_args()

    fired: list[str] = []
    rows = load(a.log)
    reviews = [r for r in rows if r.get("agrees_with_label") is not None]
    print(f"Feedback log: {a.log}  ({len(rows)} records, {len(reviews)} Agree/Disagree reviews)")

    if not a.no_canary:
        ok, msg = canary()
        print(f"[{'ok' if ok else 'FIRED'}] canary: {msg}")
        if not ok:
            fired.append("canary")

    if reviews:
        dis = sum(not r["agrees_with_label"] for r in reviews) / len(reviews)
        armed = len(reviews) >= MIN_REVIEWS
        fire = armed and dis > DISAGREE_MAX
        state = "FIRED" if fire else ("ok" if armed else f"not armed, needs {MIN_REVIEWS} reviews")
        print(f"[{state}] disagree rate: {dis:.2f} over {len(reviews)} reviews (limit {DISAGREE_MAX})")
        if fire:
            fired.append("disagree")
        by: dict[str, list[bool]] = {}
        for r in reviews:
            by.setdefault(r.get("label_shown") or r.get("label") or "?", []).append(not r["agrees_with_label"])
        for lab, v in sorted(by.items()):
            print(f"       disagree when label was {lab}: {sum(v)}/{len(v)}")

    labelled = [r for r in rows if r.get("label") in (E.SUPPORTED, E.UNSUPPORTED, E.UNCERTAIN)]
    if len(labelled) >= 2 * WINDOW:
        prev, last = labelled[-2 * WINDOW:-WINDOW], labelled[-WINDOW:]
        share = [sum(r["label"] == E.UNSUPPORTED for r in w) / WINDOW for w in (prev, last)]
        fire = abs(share[1] - share[0]) > FLAG_SHIFT_MAX
        print(f"[{'FIRED' if fire else 'ok'}] flag drift: Unsupported share {share[0]:.2f} -> {share[1]:.2f}"
              f" (limit +/-{FLAG_SHIFT_MAX})")
        if fire:
            fired.append("flag drift")
    else:
        print(f"[not armed] flag drift: needs {2 * WINDOW} labelled records, has {len(labelled)}")

    checks = [r for r in rows if r.get("verifier")]
    if checks:
        fb = sum("baseline" in str(r["verifier"]).lower() for r in checks) / len(checks)
        print(f"[info] share of logged checks on the baseline fallback: {fb:.2f}")

    print("RESULT:", "FIRED (" + ", ".join(fired) + ")" if fired else "all checks passed")
    return 1 if fired else 0


if __name__ == "__main__":
    sys.exit(main())
