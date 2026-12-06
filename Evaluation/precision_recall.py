"""Precision-recall reporting for every method on RAGBench (professor's feedback, Dec 2026).

Errors are rare in RAGBench (1-2% of claims are Unsupported), so AUROC alone hides how
many flags a reviewer would have to read. This script adds, for every method and subset:

1. AUPRC (average precision, Unsupported = positive) next to the base rate, which is what a
   random ranking scores, with a 95% answer-level bootstrap interval.
2. Precision at a fixed recall of 0.80, with the threshold chosen on VALIDATION and then
   applied unchanged to TEST, with a 95% answer-level bootstrap interval. The old number in
   the results files chose the threshold on test, which is optimistic; it is kept as a
   reference column only.
3. PR curves on test (outputs/pr_curves.png).

It only reads saved per-claim scores. It runs no model and no new test evaluation, so the
test-once rule (Experiment Card Field 5) is untouched. The Week 7 decision rule is unchanged:
these are added metrics.

    python Evaluation/precision_recall.py          # ~1 minute on a laptop

Inputs (validation and test scores, risk = how likely the claim is Unsupported):
  Baseline   Baseline/outputs/support_score/ragbench_{finqa,tatqa}_{validation,test}_scores.csv   risk = 1 - score
  Classical  Classical/outputs/predictions_full_best.csv (validation, seed 42),
             Classical/outputs/final_test/ragbench_test_predictions.csv (test)                    risk = p_unsupported
  DeBERTa    DeBERTa/outputs/ragbench_{finqa,tatqa}_{validation,test}_scores_seed{0,1,2}.csv      risk = 1 - score
             (not in git; when missing, only DeBERTa's test AUPRC is reported, read from
             DeBERTa/results/ragbench_metrics_test.json, and the row says so)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Baseline"))
from claimcheck_baseline import metrics as M  # noqa: E402

OUT = ROOT / "Evaluation" / "outputs"
SUBSETS = {"FinQA": "finqa", "TAT-QA": "tatqa"}
CLASSICAL_SUBSET = {"FinQA": "FinQA", "TAT-QA": "TATQA"}
TARGET_RECALL = 0.80
N_BOOT, SEED = 2000, 42
DEBERTA_SEEDS = ["0", "1", "2"]
COLORS = {"Baseline": "#2a78d6", "Classical": "#eb6834", "DeBERTa": "#1baf7a"}  # dataviz slots 1-3, validated
POS = "Unsupported"


# --------------------------------------------------------------------------- loading
def _frame(label, risk, answer) -> pd.DataFrame:
    return pd.DataFrame({"pos": (pd.Series(label).to_numpy() == POS), "risk": np.asarray(risk, dtype=float),
                         "answer": np.asarray(answer)})


def baseline(subset: str, split: str) -> tuple[pd.DataFrame, Path]:
    f = ROOT / "Baseline" / "outputs" / "support_score" / f"ragbench_{SUBSETS[subset]}_{split}_scores.csv"
    d = pd.read_csv(f)
    return _frame(d.label, 1 - d.score, d.answer), f


def classical(subset: str, split: str) -> tuple[pd.DataFrame, Path]:
    if split == "validation":
        f = ROOT / "Classical" / "outputs" / "predictions_full_best.csv"
        d = pd.read_csv(f)
        d = d[d.subset == CLASSICAL_SUBSET[subset]]
        return _frame(d.true_label, d.p_unsupported, d.answer_row), f
    f = ROOT / "Classical" / "outputs" / "final_test" / "ragbench_test_predictions.csv"
    d = pd.read_csv(f)
    d = d[d.subset == CLASSICAL_SUBSET[subset]]
    return _frame(d.label, d.p_unsupported, d.answer_row), f


def deberta(subset: str, split: str, seed: str) -> tuple[pd.DataFrame, Path] | None:
    f = ROOT / "DeBERTa" / "outputs" / f"ragbench_{SUBSETS[subset]}_{split}_scores_seed{seed}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return _frame(d.label, 1 - d.score, d.answer), f


# --------------------------------------------------------------------------- metrics
def threshold_on_validation(val: pd.DataFrame) -> float:
    """Same rule as metrics.precision_at_recall: the best-precision threshold whose recall >= 0.80."""
    return M.precision_at_recall(pd.Series(np.where(val.pos, POS, "Supported")), val.risk, TARGET_RECALL)["risk_threshold"]


class Bootstrap:
    """Answer-level bootstrap: claims in one answer share a passage, so they are resampled together."""

    def __init__(self, d: pd.DataFrame, rng: np.random.Generator):
        codes, self.answers = pd.factorize(d.answer)
        self.codes = codes
        self.draws = rng.integers(0, len(self.answers), size=(N_BOOT, len(self.answers)))
        order = np.argsort(-d.risk.to_numpy(), kind="stable")
        r = d.risk.to_numpy()[order]
        self.order, self.starts = order, np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        self.pos = d.pos.to_numpy()

    def _weights(self, i: int) -> np.ndarray:
        return np.bincount(self.draws[i], minlength=len(self.answers))[self.codes]

    def auprc(self) -> np.ndarray:
        out = np.empty(N_BOOT)
        for i in range(N_BOOT):
            w = self._weights(i)[self.order]
            tp = np.cumsum(np.add.reduceat(w * self.pos[self.order], self.starts))
            fl = np.cumsum(np.add.reduceat(w, self.starts))
            rec = tp / max(tp[-1], 1)
            out[i] = float(np.sum(np.diff(np.r_[0.0, rec]) * tp / np.maximum(fl, 1)))
        return out

    def at_threshold(self, flagged: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        prec, rec = np.empty(N_BOOT), np.empty(N_BOOT)
        for i in range(N_BOOT):
            w = self._weights(i)
            tp, fl, p = (w * (flagged & self.pos)).sum(), (w * flagged).sum(), (w * self.pos).sum()
            prec[i] = tp / fl if fl else np.nan
            rec[i] = tp / p if p else np.nan
        return prec, rec


def ci(x: np.ndarray) -> list[float]:
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


def evaluate(val: pd.DataFrame, test: pd.DataFrame, rng: np.random.Generator) -> dict:
    gold = pd.Series(np.where(test.pos, POS, "Supported"))
    ap = M.average_precision(gold, test.risk)
    bs = Bootstrap(test, rng)
    ap_boot = bs.auprc()
    assert abs(np.mean(ap_boot) - ap) < 0.05, "bootstrap AUPRC far from the point estimate"
    t = threshold_on_validation(val)
    flagged = test.risk.to_numpy() >= t
    tp, fl, npos = int((flagged & test.pos).sum()), int(flagged.sum()), int(test.pos.sum())
    p_boot, r_boot = bs.at_threshold(flagged)
    optimistic = M.precision_at_recall(gold, test.risk, TARGET_RECALL)
    return {
        "n_claims": int(len(test)), "n_answers": int(test.answer.nunique()), "n_unsupported": npos,
        "base_rate": float(test.pos.mean()),
        "auprc": float(ap), "auprc_ci95": ci(ap_boot), "auprc_lift": float(ap / test.pos.mean()),
        "auroc": float(M.auroc(gold, test.risk)),
        "validation_threshold": float(t),
        "validation_recall_at_threshold": float(((val.risk >= t) & val.pos).sum() / max(val.pos.sum(), 1)),
        "test_flagged": fl, "test_true_flags": tp,
        "test_precision": tp / fl if fl else float("nan"), "test_precision_ci95": ci(p_boot),
        "test_recall": tp / npos if npos else float("nan"), "test_recall_ci95": ci(r_boot),
        "flags_per_error_caught": fl / tp if tp else float("nan"),
        "test_tuned_precision_at_recall_0.80": optimistic["precision"],  # optimistic reference only
    }


def pr_curve(test: pd.DataFrame) -> pd.DataFrame:
    return M._pr_points(pd.Series(np.where(test.pos, POS, "Supported")), test.risk)


# --------------------------------------------------------------------------- reporting
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}


def fmt(x: float, d: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def fmt_ci(c: list[float], d: int = 3) -> str:
    return f"[{fmt(c[0], d)}, {fmt(c[1], d)}]"


def markdown(res: dict) -> str:
    lines = [
        "# Precision-recall on RAGBench test",
        "",
        f"Generated by `Evaluation/precision_recall.py` at commit `{res['provenance']['git']['commit'][:7]}`. "
        "Unsupported is the positive class. 95% intervals come from an answer-level bootstrap "
        f"({N_BOOT:,} draws, seed {SEED}). No model was rerun and no new test evaluation was made.",
        "",
        "## 1. AUPRC vs the base rate",
        "",
        "A random ranking scores the base rate. *Lift* is AUPRC divided by the base rate.",
        "",
        "| Subset | Method | Base rate | AUPRC [95% CI] | Lift | AUROC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for subset in SUBSETS:
        for method, r in res["results"][subset].items():
            if "seeds" in r:
                s = r["summary"]
                lines.append(f"| {subset} | {method} ({len(r['seeds'])} seeds, mean ± std) | {fmt(s['base_rate'])} | "
                             f"{fmt(s['auprc_mean'])} ± {fmt(s['auprc_std'])} | {fmt(s['auprc_lift_mean'], 1)}× | "
                             f"{fmt(s.get('auroc_mean', float('nan')))} |")
            else:
                lines.append(f"| {subset} | {method} | {fmt(r['base_rate'])} | {fmt(r['auprc'])} {fmt_ci(r['auprc_ci95'])} | "
                             f"{fmt(r['auprc_lift'], 1)}× | {fmt(r['auroc'])} |")
    lines += [
        "",
        f"## 2. Precision at recall {TARGET_RECALL:.2f}, threshold chosen on validation",
        "",
        "The threshold is the one that reaches recall ≥ 0.80 on **validation** with the best precision. It is then "
        "applied unchanged to **test**, so test recall can land below or above 0.80. *Flags per error* is how many "
        "flagged claims a reviewer reads for each real error caught. The last column is the old, optimistic number "
        "that chose the threshold on test.",
        "",
        "| Subset | Method | Test precision [95% CI] | Test recall [95% CI] | Flagged / true | Flags per error | Test-tuned precision (reference) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for subset in SUBSETS:
        for method, r in res["results"][subset].items():
            rows = [(f"{method} seed {k}", v) for k, v in r["seeds"].items()] if "seeds" in r else [(method, r)]
            for name, v in rows:
                if "test_precision" not in v:
                    lines.append(f"| {subset} | {name} | needs per-claim scores | | | | |")
                    continue
                lines.append(f"| {subset} | {name} | {fmt(v['test_precision'])} {fmt_ci(v['test_precision_ci95'])} | "
                             f"{fmt(v['test_recall'])} {fmt_ci(v['test_recall_ci95'])} | "
                             f"{v['test_flagged']:,} / {v['test_true_flags']} | {fmt(v['flags_per_error_caught'], 1)} | "
                             f"{fmt(v['test_tuned_precision_at_recall_0.80'])} |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in res["notes"]] + [
        "", "![PR curves](pr_curves.png)", ""]
    return "\n".join(lines)


def plot(curves: dict, res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e6e4df"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, dpi=160)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, subset in zip(axes, SUBSETS):
        ax.set_facecolor("#fcfcfb")
        base = next(iter(res["results"][subset].values()))
        base = base.get("base_rate", base.get("summary", {}).get("base_rate"))
        ymax = 0.0
        for method, items in curves[subset].items():
            for label, pts, main in items:
                pts = pts[pts.recall >= 0.02]  # the first few flags make precision jump; start the curve at 2% recall
                ax.plot(pts.recall, pts.precision, color=COLORS[method], lw=2 if main else 1, alpha=1 if main else .35,
                        solid_capstyle="round", label=label if main else None)
                ymax = max(ymax, pts.precision.max())
        ax.axhline(base, color=muted, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"random ranking = base rate {base:.3f}", (0.01, base), xytext=(0, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=8, color=muted)
        for method, r in res["results"][subset].items():  # validation-chosen operating point on test
            v = r["seeds"].get("1") if "seeds" in r else r
            if v and "test_precision" in v:
                ax.plot(v["test_recall"], v["test_precision"], "o", ms=7, color=COLORS[method],
                        markeredgecolor="#fcfcfb", markeredgewidth=2)
        ax.set_title(f"RAGBench {subset} test", fontsize=11, color=ink, loc="left")
        ax.set_xlabel("Recall (share of Unsupported claims flagged)", fontsize=9, color=muted)
        ax.set_xlim(0, 1.0)
        ax.grid(True, color=grid, lw=.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
        ax._cc_ymax = ymax
    axes[0].set_ylabel("Precision (share of flags that are real errors)", fontsize=9, color=muted)
    axes[0].set_ylim(0, min(1.0, max(a._cc_ymax for a in axes) * 1.1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    note = "Dots: precision and recall on test at the threshold chosen on validation (recall ≥ 0.80)."
    if any(curves[s].get("DeBERTa") for s in SUBSETS):
        note += " DeBERTa: seed 1 (release candidate) solid, seeds 0 and 2 faint."
    else:
        note += " DeBERTa is not drawn: its per-claim scores are not in the repo yet (see pr_summary.md)."
    fig.text(0.01, -0.02, note + " Numbers for every line are in pr_summary.md.", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    results, curves, inputs, notes = {}, {}, {}, []
    deb_json = json.loads((ROOT / "DeBERTa" / "results" / "ragbench_metrics_test.json").read_text())
    have_deberta = all(deberta(s, sp, k) is not None for s in SUBSETS for sp in ("validation", "test") for k in DEBERTA_SEEDS)
    for subset in SUBSETS:
        results[subset], curves[subset] = {}, {}
        for method, load in (("Baseline", baseline), ("Classical", classical)):
            (val, fv), (test, ft) = load(subset, "validation"), load(subset, "test")
            inputs[str(fv.relative_to(ROOT))] = sha256(fv)
            inputs[str(ft.relative_to(ROOT))] = sha256(ft)
            print(f"{subset:7s} {method:9s} val {len(val):6,} test {len(test):6,} ...", flush=True)
            results[subset][method] = evaluate(val, test, rng)
            curves[subset][method] = [(method, pr_curve(test), True)]
        seeds, curves[subset]["DeBERTa"] = {}, []
        for k in DEBERTA_SEEDS:
            if have_deberta:
                (val, fv), (test, ft) = deberta(subset, "validation", k), deberta(subset, "test", k)
                inputs[str(fv.relative_to(ROOT))] = sha256(fv)
                inputs[str(ft.relative_to(ROOT))] = sha256(ft)
                print(f"{subset:7s} DeBERTa seed {k} ...", flush=True)
                seeds[k] = evaluate(val, test, rng)
                curves[subset]["DeBERTa"].append(("DeBERTa", pr_curve(test), k == "1"))
            else:
                s = deb_json["per_seed"][k]["subsets"][CLASSICAL_SUBSET[subset]]["claim_level"]["score"]
                seeds[k] = {"auprc": s["average_precision"], "base_rate": s["base_rate"], "auroc": s["auroc"],
                            "source": "DeBERTa/results/ragbench_metrics_test.json"}
        ap = np.array([v["auprc"] for v in seeds.values()])
        base = seeds["0"]["base_rate"]
        results[subset]["DeBERTa"] = {"seeds": seeds, "summary": {
            "base_rate": base, "auprc_mean": float(ap.mean()), "auprc_std": float(ap.std(ddof=1)),
            "auprc_lift_mean": float(ap.mean() / base),
            "auroc_mean": float(np.mean([v["auroc"] for v in seeds.values()]))}}
    if not have_deberta:
        inputs["DeBERTa/results/ragbench_metrics_test.json"] = sha256(ROOT / "DeBERTa" / "results" / "ragbench_metrics_test.json")
        notes.append("DeBERTa's per-claim score files (`DeBERTa/outputs/ragbench_*_scores_seed*.csv`) are not in git, so "
                     "its AUPRC comes from the saved test metrics and its precision at fixed recall and PR curve are "
                     "not shown yet. Copy those files into `DeBERTa/outputs/` and rerun this script to fill them in.")
    notes += [
        "Classical's three seeds give the same model (std 0.000), so seed 42 is reported.",
        "The baseline's support score has few distinct values, so its PR curve moves in large steps and the "
        "validation threshold can overshoot recall 0.80 on test.",
        "The decision rule from the Week 7 card is unchanged. These metrics were added after the professor's "
        "feedback because errors are rare (1-2%), where AUROC alone hides the false-alarm cost.",
    ]
    res = {"generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "target_recall": TARGET_RECALL, "bootstrap": {"draws": N_BOOT, "seed": SEED, "unit": "answer"},
           "results": results, "notes": notes,
           "provenance": {"git": git(), "input_sha256": inputs, "python": sys.version.split()[0],
                          "numpy": np.__version__, "pandas": pd.__version__}}
    (OUT / "pr_metrics.json").write_text(json.dumps(res, indent=2))
    plot(curves, res, OUT / "pr_curves.png")
    (OUT / "pr_summary.md").write_text(markdown(res))
    print(f"\nWrote {OUT.relative_to(ROOT)}/pr_metrics.json, pr_summary.md, pr_curves.png")


if __name__ == "__main__":
    main()
