"""Everything the interface does except drawing it: load examples, split an answer
into claims, verify each claim, find the evidence to highlight, and save feedback.

Kept free of Streamlit so it can be unit-tested (UI/tests/test_engine.py).

Verifiers
  baseline  rule-based (Baseline/claimcheck_baseline), runs anywhere on a CPU.
            Same settings as the logged runs: default Config for the Inserted Error
            Set, the RAGBench chosen config for RAGBench and pasted text, and the
            chosen support-score weights.
  deberta   the release candidate (RELEASE_PLAN.md): DeBERTa-v3-large seed 1 with
            its own saved temperature and thresholds. Needs torch, transformers and
            the checkpoint folder, which is not in git; off when they are missing.

Nothing here is an evaluation run: no test metrics are computed, and the reference
labels are only shown when the user asks for them.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
for sub in ("Baseline", "ClaimSplitter", "DeBERTa"):
    p = str(PROJECT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd  # noqa: E402

from claimcheck_baseline import evidence, rules  # noqa: E402
from claimcheck_baseline import score as bscore  # noqa: E402
from claimcheck_splitter.split import SPLITTER_VERSION, split  # noqa: E402

UI_VERSION = "1.0.0"
SUPPORTED, UNSUPPORTED, UNCERTAIN = rules.SUPPORTED, rules.UNSUPPORTED, rules.UNCERTAIN

# Section 4.4: say "supported by the cited source", never "verified as true".
LABEL_TEXT = {
    SUPPORTED: "Supported by the cited source",
    UNSUPPORTED: "Not supported by the cited source",
    UNCERTAIN: "Uncertain: not enough evidence to decide",
}
RULE_TEXT = {
    "amount_and_keywords_match": "Amount and line item both match a passage line",
    "same_item_different_amount": "Same line item, different amount",
    "amount_matches_keywords_partial": "Amount found, line item only partly matches",
    "amount_matches_other_item": "Amount found, but on a different line item",
    "derived_value": "Calculated value (sum, ratio or change); not checked by the rules",
    "amount_not_in_passage": "Amount does not appear in the passage",
    "no_amount": "No number the rules can read",
    "no_passage": "No cited passage",
}

RAG = PROJECT / "Data" / "RAGBench"
RAG_SUBSETS = {"FinQA": "FinQA", "TAT-QA": "TATQA"}
RAG_SPLIT = "validation"  # the demo never shows RAGBench test answers
DEBERTA_SEED = "1"
DEBERTA_CHECKPOINT = Path(os.environ.get(
    "CLAIMCHECK_DEBERTA_CHECKPOINT", PROJECT / "DeBERTa" / "checkpoints" / f"lr1e-05_ep2_seed{DEBERTA_SEED}"))
FEEDBACK_FILE = Path(os.environ.get("CLAIMCHECK_FEEDBACK_FILE", PROJECT / "UI" / "feedback" / "feedback.jsonl"))


# --------------------------------------------------------------------------- data
@dataclass
class Example:
    id: str
    source: str            # shown to the user
    context: str           # "inserted", "ragbench" or "custom": picks the verifier settings
    answer: str
    passage: list[str]     # passage lines / sentences, in order
    question: str = ""
    reference: dict[str, str] = field(default_factory=dict)  # claim text -> gold label (hidden by default)
    note: str = ""         # e.g. error type, shown only with the reference labels
    source_text: str = ""  # the passage exactly as pasted (custom answers), saved in the record


def _norm(text: str) -> str:
    return " ".join(text.split())


def inserted_examples() -> list[Example]:
    df = evidence.load_inserted_error_set()
    out = []
    for r in df.itertuples():
        out.append(Example(
            id=r.claim_id, source=f"Inserted Error Set v2 ({r.subset.replace('_', ' ')}, {r.split})", context="inserted",
            answer=r.claim, passage=[ln for ln in r.evidence.split("\n") if ln.strip()],
            reference={_norm(r.claim): r.label}, note=r.error_type))
    return out


def ragbench_examples(subset: str, limit: int | None = None) -> list[Example]:
    cols = ["id", "question", "response", "documents_sentences", "response_sentences", "unsupported_response_sentence_keys"]
    df = pd.read_parquet(RAG / RAG_SUBSETS[subset] / f"{RAG_SPLIT}.parquet", columns=cols)
    if limit is not None:
        df = df.head(limit)
    out, seen = [], {}
    for r in df.itertuples():
        seen[r.id] = seen.get(r.id, 0) + 1  # RAGBench reuses some ids for different answers: keep them all apart
        uid = str(r.id) if seen[r.id] == 1 else f"{r.id}~{seen[r.id]}"
        bad = set(r.unsupported_response_sentence_keys)
        ref = {_norm(str(s)): (UNSUPPORTED if k in bad else SUPPORTED) for k, s in r.response_sentences}
        n_bad = sum(v == UNSUPPORTED for v in ref.values())
        out.append(Example(
            id=uid, source=f"RAGBench {subset} ({RAG_SPLIT})", context="ragbench", question=str(r.question),
            answer=str(r.response), passage=[str(s[1]) for doc in r.documents_sentences for s in doc],
            reference=ref, note=f"{n_bad} of {len(ref)} answer sentences are labelled Unsupported"))
    return out


def ragbench_available() -> bool:
    return all((RAG / d / f"{RAG_SPLIT}.parquet").exists() for d in RAG_SUBSETS.values())


def missing_input(answer: str, passage: str) -> str:
    """Why a pasted answer can't be checked yet, or "" when it can. Without source text
    every claim would come back Unsupported, so the interface asks for it before running."""
    if not answer.strip():
        return "Paste the AI answer first."
    if not passage.strip():
        return "Paste the source the answer cites. ClaimCheck checks statements against that source, so it needs the text."
    return ""


def source_lines(text: str) -> list[str]:
    """Pasted or uploaded text as lines; long paragraphs become sentences, so evidence is
    highlighted sentence by sentence."""
    lines = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        if len(line) > 300:
            lines.extend(c.text for c in split(line))
        else:
            lines.append(line.strip())
    return lines


def custom_example(answer: str, passage: str, question: str = "") -> Example:
    lines = source_lines(passage)
    return Example(id=f"custom-{uuid.uuid4().hex[:8]}", source="Pasted by the user", context="custom",
                   answer=answer, passage=lines, question=question, source_text=passage)


# --------------------------------------------------------------------------- chat (offline answerer)
# The chat page answers a question by quoting the document lines that best match it (no
# language model, no network), then ClaimCheck checks every quoted statement. Because the
# answer is copied from the source it is normally Backed; the point is the citation trail.
STOPWORDS = set("""a an and are as at be by did do does for from had has have how in is it its of on or
than that the their this to was were what when where which who why with much many""".split())


def _terms(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+|\d[\d,.]*\d|\d", text.lower()):
        w = w.replace(",", "")
        if w in STOPWORDS:
            continue
        if w.isalpha() and len(w) > 3 and w.endswith("s"):  # revenues -> revenue, segments -> segment
            w = w[:-1]
        out.append(w)
    return out


def readable_lines(lines: list[str]) -> list[str]:
    """Tables stored as JSON rows (RAGBench FinQA) become one readable line per row, e.g.
    'other intangible assets net: 2004 $ 985303; 2003 $ 1019749.' Other lines are unchanged."""
    out = []
    for line in lines:
        rows = None
        if line.lstrip().startswith("[["):
            try:
                rows = json.loads(line)
            except ValueError:
                rows = None
        if not (isinstance(rows, list) and rows and all(isinstance(r, list) for r in rows)):
            out.append(line)
            continue
        head = [str(h).strip() for h in rows[0]]
        for row in rows[1:]:
            cells = [str(v).strip() for v in row]
            if not cells or not any(cells[1:]):
                continue
            vals = "; ".join(f"{h} {v}".strip() for h, v in zip(head[1:], cells[1:]) if v)
            out.append(f"{cells[0]}: {vals}." if cells[0] else f"{vals}.")
    return out


def answer_from_source(question: str, lines: list[str], k: int = 3) -> list[int]:
    """Indexes of up to k document lines that best match the question (IDF-weighted term
    overlap), in document order. Empty when nothing matches."""
    q = set(_terms(question))
    if not q or not lines:
        return []
    docs = [set(_terms(ln)) for ln in lines]
    n = len(docs)
    idf = {w: math.log((n + 1) / (sum(w in d for d in docs) + 0.5)) for w in q}
    scores = [sum(idf[w] for w in q & d) + (0.3 if re.search(r"\d", ln) else 0) * bool(q & d)
              for d, ln in zip(docs, lines)]
    best = max(scores)
    if best <= 0:
        return []
    top = sorted(range(n), key=lambda i: -scores[i])[:k]
    return sorted(i for i in top if scores[i] >= 0.6 * best)


def _sentence(line: str) -> str:
    line = line.strip()
    return line if line[-1:] in ".!?" else line + "."


def ask(question: str, lines: list[str], source: str, verify) -> tuple[Example, Result | None, list[int]]:
    """Answer from the document, then check the answer with `verify` (baseline or DeBERTa)."""
    picked = answer_from_source(question, lines)
    ex = Example(id=f"chat-{uuid.uuid4().hex[:8]}", source=source, context="custom",
                 answer=" ".join(_sentence(lines[i]) for i in picked), passage=list(lines), question=question,
                 source_text="\n".join(lines))
    return ex, (verify(ex) if picked else None), picked


# --------------------------------------------------------------------------- walkthrough (Data/Walkthrough)
# Wan Chi's walkthrough: six development answers (Inserted Error Set train split), each with two
# errors, assigned to P01-P08 as "source only" or "source + ClaimCheck". The answer key is read
# only to score the finished records; it is never shown in the interface.
WALKTHROUGH = PROJECT / "Data" / "Walkthrough"
WALKTHROUGH_OUT = Path(os.environ.get("CLAIMCHECK_WALKTHROUGH_DIR", PROJECT / "UI" / "feedback" / "walkthrough"))
WALKTHROUGH_CONTEXT = "inserted"  # Inserted Error Set claims, so the Inserted thresholds (to confirm with Chengyuan)
WITH_AI = "source + ClaimCheck"
JUDGE = ["Correct", "Wrong", "Not sure"]
RECORD_FIELDS = ["participant_id", "group", "answer_id", "condition", "errors_in_answer", "errors_caught",
                 "false_flags", "time_seconds", "accepted_wrong_supported", "notes"]


def walkthrough_available() -> bool:
    return all((WALKTHROUGH / f).exists() for f in
               ("walkthrough_answers.jsonl", "walkthrough_assignment.csv", "walkthrough_answer_key.csv"))


def walkthrough_answers() -> dict[str, Example]:
    out = {}
    for line in (WALKTHROUGH / "walkthrough_answers.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            text = "\n".join(d["passages"])
            out[d["answer_id"]] = Example(d["answer_id"], "Walkthrough", WALKTHROUGH_CONTEXT, d["answer"],
                                          source_lines(text), d.get("question", ""), source_text=text)
    return out


def walkthrough_assignment() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in pd.read_csv(WALKTHROUGH / "walkthrough_assignment.csv").to_dict("records"):
        out.setdefault(r["participant_id"], []).append(r)
    return out


def _walkthrough_key() -> dict[str, list[dict]]:
    key: dict[str, list[dict]] = {}
    for r in pd.read_csv(WALKTHROUGH / "walkthrough_answer_key.csv").to_dict("records"):
        key.setdefault(r["answer_id"], []).append(r)
    return {k: sorted(v, key=lambda r: int(r["sentence_number"])) for k, v in key.items()}


def walkthrough_record(task: dict, res: Result, judgments: list[str], seconds: float, note: str = "") -> tuple[dict, list[dict]]:
    """One row of walkthrough_record_template.csv, plus the per-statement detail behind it.
    errors_caught: wrong statements the participant marked Wrong. false_flags: correct statements
    marked Wrong. accepted_wrong_supported (ClaimCheck condition only): wrong statements that
    ClaimCheck labelled Supported and the participant marked Correct. "Not sure" counts as neither."""
    gold = _walkthrough_key()[task["answer_id"]]
    if [g["claim"] for g in gold] != [c.text for c in res.claims]:
        raise ValueError(f"{task['answer_id']}: the split differs from the answer key")
    shown = task["condition"] == WITH_AI
    detail = []
    for g, c, j in zip(gold, res.claims, judgments):
        detail.append({"participant_id": task["participant_id"], "answer_id": task["answer_id"],
                       "sentence_number": int(g["sentence_number"]), "condition": task["condition"],
                       "claimcheck_label_shown": c.label if shown else None, "judgment": j,
                       "gold": g["label"], "error_type": g["error_type"] if g["label"] != SUPPORTED else None})
    wrong = [d for d in detail if d["gold"] != SUPPORTED]
    row = {"participant_id": task["participant_id"], "group": task["group"], "answer_id": task["answer_id"],
           "condition": task["condition"], "errors_in_answer": len(wrong),
           "errors_caught": sum(d["judgment"] == "Wrong" for d in wrong),
           "false_flags": sum(d["judgment"] == "Wrong" for d in detail if d["gold"] == SUPPORTED),
           "time_seconds": round(seconds, 1),
           "accepted_wrong_supported": (sum(d["judgment"] == "Correct" and d["claimcheck_label_shown"] == SUPPORTED
                                            for d in wrong) if shown else ""),
           "notes": note.strip()}
    return row, detail


def save_walkthrough(pid: str, rows: list[dict], detail: list[dict], verifier: str, out: Path | None = None) -> Path:
    """Write <pid>_records.csv (template format) and <pid>_statements.jsonl. Real participant
    records stay out of git (UI/feedback/ is ignored)."""
    out = out or WALKTHROUGH_OUT
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=RECORD_FIELDS).to_csv(out / f"{pid}_records.csv", index=False)
    with (out / f"{pid}_statements.jsonl").open("w", encoding="utf-8") as f:
        for d in detail:
            f.write(json.dumps({**d, "verifier": verifier, "ui": UI_VERSION}, ensure_ascii=False) + "\n")
    return out / f"{pid}_records.csv"


# --------------------------------------------------------------------------- results
@dataclass
class ClaimResult:
    index: int
    text: str
    start: int
    end: int
    label: str
    score: float
    explanation: str
    rule: str | None
    evidence: list[int]    # indexes into Result.lines; the first one decided the label
    reference: str | None = None  # gold label when known


@dataclass
class Result:
    verifier: str
    score_name: str        # what the score means, shown next to it
    lines: list[str]       # the passage as the verifier read it (what gets highlighted)
    claims: list[ClaimResult]
    versions: dict[str, str]
    ms_per_claim: float
    thresholds: list[float] = field(default_factory=list)  # score cut-offs between labels, for the score meter

    def needs_review(self) -> list[ClaimResult]:
        return [c for c in self.claims if c.label != SUPPORTED]


def _attach_reference(claims: list[ClaimResult], ex: Example) -> None:
    for c in claims:
        c.reference = ex.reference.get(_norm(c.text))


# --------------------------------------------------------------------------- baseline
def _baseline_config(context: str) -> rules.Config:
    if context == "inserted":
        return rules.Config()
    chosen = json.loads((PROJECT / "Baseline" / "outputs" / "ragbench_chosen_config.json").read_text())
    return rules.Config(rel_tol=chosen["rel_tol"], min_word_overlap=chosen["min_word_overlap"],
                        derived_policy=chosen["derived_policy"])


def _baseline_weights() -> bscore.Weights:
    w = json.loads((PROJECT / "Baseline" / "outputs" / "support_score" / "chosen_weights.json").read_text())["weights"]
    return bscore.Weights(**w)


def _baseline_claim(text: str, units: list, lines: list[str], cfg: rules.Config, w: bscore.Weights,
                    index: int = 0, start: int = 0, end: int | None = None) -> ClaimResult:
    s, v = bscore.support_score(text, None, cfg, w, units=units)
    ev = [lines.index(e) for e in v.evidence if e in lines]
    return ClaimResult(index, text, start, len(text) if end is None else end, v.label, float(s), v.explanation, v.rule, ev)


def verify_baseline(ex: Example) -> Result:
    cfg, w = _baseline_config(ex.context), _baseline_weights()
    units = rules.analyse_passage(ex.passage)
    lines = [u.text for u in units]
    t0 = time.perf_counter()
    claims = [_baseline_claim(c.text, units, lines, cfg, w, c.index, c.start, c.end) for c in split(ex.answer)]
    ms = (time.perf_counter() - t0) * 1000 / max(len(claims), 1)
    _attach_reference(claims, ex)
    return Result("Rule-based baseline", "Support score (ranks claims; not a calibrated probability)", lines, claims,
                  {**rules.versions(), "support_score": bscore.SCORE_VERSION, "splitter": SPLITTER_VERSION,
                   "ui": UI_VERSION}, ms, [bscore.LOWER, bscore.UPPER])


def what_if_baseline(ex: Example, text: str) -> ClaimResult:
    """Re-check an edited claim against the same passage with the baseline (instant), so a
    reviewer can see what changes the label, e.g. the number, the year or "total" vs "segment"."""
    cfg, w = _baseline_config(ex.context), _baseline_weights()
    units = rules.analyse_passage(ex.passage)
    return _baseline_claim(text, units, [u.text for u in units], cfg, w)


# --------------------------------------------------------------------------- DeBERTa
def deberta_status() -> tuple[bool, str]:
    """(available, reason shown in the interface when it is not)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False, "needs torch and transformers (pip install -r DeBERTa/requirements.txt)"
    if not (DEBERTA_CHECKPOINT / "model.safetensors").exists():
        return False, f"checkpoint folder not found: {DEBERTA_CHECKPOINT.relative_to(PROJECT) if DEBERTA_CHECKPOINT.is_relative_to(PROJECT) else DEBERTA_CHECKPOINT}"
    return True, f"seed {DEBERTA_SEED}, {DEBERTA_CHECKPOINT.name}"


def deberta_setting(context: str, seed: str = DEBERTA_SEED) -> dict:
    """Seed's own saved temperature and thresholds: Inserted v2 settings for Inserted
    claims, RAGBench settings for RAGBench and pasted text."""
    name = "inserted_setting.json" if context == "inserted" else "ragbench_setting.json"
    return json.loads((PROJECT / "DeBERTa" / "results" / name).read_text())["per_seed"][seed]


class DebertaVerifier:
    def __init__(self, model=None):
        if model is None:
            from claimcheck_deberta.model import Verifier
            model = Verifier(str(DEBERTA_CHECKPOINT))
        self.model = model

    def verify(self, ex: Example) -> Result:
        from claimcheck_deberta import calibration as cal
        setting = deberta_setting(ex.context)
        passage = {"keys": [str(i) for i in range(len(ex.passage))], "sentences": ex.passage}
        parts = split(ex.answer)
        scored, ms = self.model.score(pd.DataFrame({"answer": [0] * len(parts), "claim": [c.text for c in parts]}), [passage])
        prob = cal.apply_temperature(scored.score.to_numpy(dtype=float), setting["temperature"])
        labels = cal.to_labels(prob, setting["lower"], setting["upper"])
        claims = []
        for c, p, lab in zip(parts, prob, labels):
            best = self.model.explain(c.text, passage)
            ev = [ex.passage.index(best["sentence"])] if best.get("sentence") in ex.passage else []
            side = "at or above" if p >= setting["upper"] else "below"
            claims.append(ClaimResult(
                c.index, c.text, c.start, c.end, lab, float(p),
                f"Calibrated support probability {p:.2f}, {side} the threshold {setting['upper']:.2f}. "
                "The highlighted sentence is the one in the passage that best supports the claim.", None, ev))
        _attach_reference(claims, ex)
        return Result(f"DeBERTa-v3-large (seed {DEBERTA_SEED})", "Calibrated probability that the passage supports the claim",
                      list(ex.passage), claims, {"deberta_seed": DEBERTA_SEED, "temperature": str(setting["temperature"]),
                                                 "threshold": f"{setting['upper']:.4f}", "splitter": SPLITTER_VERSION,
                                                 "ui": UI_VERSION}, ms, [float(setting["upper"])])


# --------------------------------------------------------------------------- feedback
JUDGMENTS = [SUPPORTED, UNSUPPORTED, "Not sure, need more evidence"]


def save_feedback(record: dict, path: Path = FEEDBACK_FILE) -> dict:
    """Append one review to the feedback log. Feedback never changes a label: it is
    stored to be checked against the filing first (spec Step 17, Governance plan).
    Data minimisation: no name or account, only a random session id."""
    record = {"saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_feedback(path: Path = FEEDBACK_FILE) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()])


def feedback_record(session: str, ex: Example, res: Result, c: ClaimResult, mode: str, judgment: str,
                    better_evidence: list[int], comment: str, seconds: float) -> dict:
    return {
        "session": session, "review_mode": mode, "example_id": ex.id, "source": ex.source,
        "claim_index": c.index, "claim": c.text, "verifier": res.verifier, "versions": res.versions,
        "label_shown": c.label if mode == "labels" else None, "label": c.label, "score": round(c.score, 4),
        "reference_label": c.reference,  # gold label when the example has one, for scoring user judgments later
        "user_judgment": judgment, "agrees_with_label": judgment == c.label if judgment in (SUPPORTED, UNSUPPORTED) else None,
        "better_evidence": [res.lines[i] for i in better_evidence], "comment": comment.strip(),
        "seconds_on_page": round(seconds, 1),
    }


def as_dict(res: Result) -> dict:
    return asdict(res)


# --------------------------------------------------------------------------- plain language (stakeholder view)
# One sentence per rule for readers without a finance background (proposal 4.1 / Appendix A:
# individual investors are the most likely to over-trust labels). The technical explanation
# stays available under "technical details".
PLAIN_RULE = {
    "amount_and_keywords_match": "The source states this same figure for the same item and period.",
    "same_item_different_amount": "The source reports a different figure for this item and period.",
    "amount_matches_keywords_partial": "This figure appears in the source, but it is not clear it refers to the same item.",
    "amount_matches_other_item": "This figure appears in the source, but for a different item, period or business segment.",
    "derived_value": "This looks like a calculation (a change, total or ratio). The checker does not verify "
                     "calculations, so check the math against the source.",
    "amount_not_in_passage": "This figure does not appear anywhere in the source.",
    "no_amount": "This statement has no figure the checker can verify. Read the source to confirm it.",
    "no_passage": "No source was given, so this statement cannot be checked.",
}
PLAIN_LABEL = {
    SUPPORTED: "The source supports this statement.",
    UNSUPPORTED: "The source does not support this statement.",
    UNCERTAIN: "The source does not give enough to decide.",
}
STATUS = {  # short status line shown to stakeholders
    SUPPORTED: "Backed by the source",
    UNSUPPORTED: "Not backed by the source",
    UNCERTAIN: "Can't tell from the source",
}
OMISSION_NOTE = ("ClaimCheck checks what the answer says, not what it leaves out. Every statement can be backed by "
                 "the source while the answer still misses context, such as growth that came from a one-time "
                 "acquisition.")


def plain_reason(c: ClaimResult) -> str:
    return PLAIN_RULE.get(c.rule or "", PLAIN_LABEL[c.label])


def summary(res: Result) -> dict:
    n = len(res.claims)
    counts = {lab: sum(c.label == lab for c in res.claims) for lab in (SUPPORTED, UNSUPPORTED, UNCERTAIN)}
    k = n - counts[SUPPORTED]
    if n == 0:
        headline = "There is nothing to check in this answer."
    elif k == 0:
        headline = f"All {n} statement{'s' if n != 1 else ''} are backed by the cited source." if n > 1 \
            else "The statement is backed by the cited source."
    else:
        headline = ("This statement needs checking before you rely on it." if n == 1 else
                    f"{k} of {n} statements need{'s' if k == 1 else ''} checking before you rely on this answer.")
    return {"n": n, "needs_check": k, "counts": counts, "headline": headline}


def verification_record(ex: Example, res: Result, question: str | None = None) -> dict:
    """A record of one check (Appendix A: compliance wants a record of each check).
    Contains only the answer, the source text and the results: no user details."""
    return {
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": question if question is not None else ex.question,
        "answer": ex.answer, "source": ex.source, "example_id": ex.id,
        # exact source text, so quotations can be audited (DeBERTa/acceptance_checks/check_quote_exactness.py)
        "source_text": getattr(ex, "source_text", "") or "\n".join(ex.passage),
        "verifier": res.verifier, "versions": res.versions, "score_meaning": res.score_name,
        "summary": summary(res)["headline"],
        "claims": [{"n": c.index + 1, "text": c.text, "label": c.label, "status": STATUS[c.label],
                    "plain_reason": plain_reason(c), "technical_reason": c.explanation, "rule": c.rule,
                    "score": round(c.score, 4), "evidence": [res.lines[i] for i in c.evidence]} for c in res.claims],
        "note": OMISSION_NOTE + " Supported means supported by the cited source, not verified as true.",
    }


# --------------------------------------------------------------------------- demo answers (stakeholder view)
CAMPBELL_ANSWER = ("In fiscal 2024, Campbell's total revenue was $5.26 billion. Snacks segment revenue was $4.38 billion. "
                   "Meals & Beverages segment revenue was $5,258 million. "
                   "The Snacks segment represented about 45% of total revenue.")
RAGBENCH_DEMOS = [("FinQA", "finqa_8257"), ("TAT-QA", "finqa_validation_1594")]
WALKTHROUGH_DEMOS = ["W6", "W1"]


def demo_examples() -> list[Example]:
    """A few answers for the stakeholder page. The Campbell answer is written for the demo from
    the figures in Campbell's FY2024 10-K (Inserted Error Set source SB-CPB-01, segment names
    made readable); it shows all three labels, including the Storyboard B mistake. The others
    are real AI answers from RAGBench validation."""
    sb = next(x for x in inserted_examples() if x.id == "SB-CPB-01")
    passage = [ln.replace("MealsBeveragesMember", "Meals & Beverages").replace("SnacksMember", "Snacks")
               for ln in sb.passage]
    out = [Example("demo-campbell", "Campbell's FY2024 Form 10-K (segment revenue)", "inserted", CAMPBELL_ANSWER,
                   passage, "What was Campbell's revenue in fiscal 2024, and how much came from Snacks?")]
    if walkthrough_available():  # preselected showcase cases: W6 (Storyboard B check), W1 (false alarm)
        wt = walkthrough_answers()
        for aid in WALKTHROUGH_DEMOS:
            x = wt[aid]
            out.append(Example(f"demo-walkthrough-{aid}", f"Walkthrough {aid} (Inserted Error Set source)",
                               x.context, x.answer, x.passage, x.question, source_text=x.source_text))
    if ragbench_available():
        for subset, rid in RAGBENCH_DEMOS:
            out += [x for x in ragbench_examples(subset) if x.id == rid][:1]
    for x in out:
        x.reference = {}  # stakeholders never see reference labels
    return out
