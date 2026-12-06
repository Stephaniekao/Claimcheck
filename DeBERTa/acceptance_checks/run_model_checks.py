"""Read-only seed-1 acceptance rehearsal using synthetic cases only."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
sys.path[:0] = [str(PROJECT / p) for p in ["UI", "DeBERTa", "ClaimSplitter"]]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_only(*args, **kwargs):
    raise RuntimeError("Training and dataset access are prohibited in this synthetic rehearsal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get(
        "CLAIMCHECK_DEBERTA_CHECKPOINT", PROJECT / "DeBERTa/checkpoints/lr1e-05_ep2_seed1"))
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        raise RuntimeError("Completed results already exist; inspect rather than automatically rerun")
    started = time.perf_counter()
    checkpoint = args.checkpoint.resolve()
    if checkpoint.name != "lr1e-05_ep2_seed1":
        raise RuntimeError("Expected the original frozen seed-1 checkpoint folder")
    required = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]
    for f in required:
        if not (checkpoint / f).is_file():
            raise FileNotFoundError(checkpoint / f)
    os.environ["CLAIMCHECK_DEBERTA_CHECKPOINT"] = str(checkpoint)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(PROJECT.parent / "hf-cache"))

    pinned = json.loads((HERE / "latest_source.json").read_text())
    source_before = {}
    for f in pinned["files"]:
        p = PROJECT / f["path"]
        b = p.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
        # Windows checkouts may contain CRLF; code/JSON are compared with Git's
        # committed LF text. The separate SHA256 records actual executed bytes.
        if blob != f["git_blob_sha"]:
            normalized = b.replace(b"\r\n", b"\n")
            blob = hashlib.sha1(b"blob " + str(len(normalized)).encode() + b"\0" + normalized).hexdigest()
        if blob != f["git_blob_sha"]:
            raise RuntimeError("Source is not the reviewed main version: " + f["path"])
        source_before[str(p)] = sha(p)
    harness = {p.name: sha(p) for p in HERE.iterdir() if p.is_file() and p.suffix in [".py", ".json", ".md"]}
    checkpoint_before = {f: sha(checkpoint / f) for f in required}
    frozen = json.loads((HERE / "cases.json").read_text())
    cases = frozen["cases"]
    metadata = {"started_at_utc": datetime.now(timezone.utc).isoformat(),
                "github_source_main": pinned["github_main"], "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_before, "executed_source_sha256": source_before,
                "harness_sha256": harness, "scope": frozen["scope"],
                "no_training": True, "no_threshold_fitting": True, "no_official_dataset_access": True,
                "main_profile": frozen["main_profile"]}
    write_json(out / "provenance_before.json", metadata)
    print("Frozen cases and source fingerprints saved. No official datasets will be read.", flush=True)

    import test_acceptance
    suite = unittest.TestLoader().loadTestsFromModule(test_acceptance)
    suite.addTests(unittest.defaultTestLoader.discover(str(PROJECT / "ClaimSplitter/tests")))
    stream = io.StringIO()
    unit = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / "unit_checks.log").write_text(stream.getvalue(), encoding="utf-8")
    print(f"Quotation/splitter checks: {unit.testsRun}, failures={len(unit.failures)}, errors={len(unit.errors)}", flush=True)
    if not unit.wasSuccessful():
        raise RuntimeError("CPU acceptance checks failed before model inference")

    import numpy as np
    import pandas as pd
    import torch
    from claimcheck_ui import engine as E
    from claimcheck_deberta import calibration as cal, model
    from check_quote_exactness import audit

    # Do not mock predictions. Only block accidental dataset/training entry points.
    pd.read_csv = read_only
    pd.read_parquet = read_only
    E.inserted_examples = read_only
    E.ragbench_examples = read_only
    E.demo_examples = read_only
    model.Verifier.fit = read_only
    available, why = E.deberta_status()
    if not available:
        raise RuntimeError("True DeBERTa unavailable: " + why)
    if model.device().type != "cuda":
        raise RuntimeError("CUDA unavailable; refusing an accidental long CPU run")
    print("Loading REAL seed-1 checkpoint:", checkpoint, flush=True)
    v = model.Verifier(str(checkpoint))
    if next(v.model.parameters()).dtype != torch.float32:
        raise RuntimeError("Model weights must remain FP32")
    ui = E.DebertaVerifier(model=v)
    settings = {p: E.deberta_setting(p) for p in ["custom", "inserted"]}
    rows, records = [], []
    infrastructure_failures = []
    max_window_check = None
    for i, case in enumerate(cases, 1):
        ex = E.custom_example(case["claim"], case["source"])
        ex.id = case["id"]
        parts = E.split(ex.answer)
        if len(parts) != 1:
            raise RuntimeError("Frozen single-claim case unexpectedly split: " + case["id"])
        passage = {"keys": [str(j) for j in range(len(ex.passage))], "sentences": ex.passage}
        raw, ms = v.score(pd.DataFrame({"answer": [0], "claim": [parts[0].text]}), [passage])
        score = float(raw.score.iloc[0])
        if not np.isfinite(score):
            raise RuntimeError("Non-finite model score")
        result = ui.verify(ex)
        if not result.verifier.startswith("DeBERTa-v3-large (seed 1)"):
            raise RuntimeError("Unexpected fallback verifier")
        if len(result.claims) != 1:
            raise RuntimeError("UI output claim count changed")
        c = result.claims[0]
        profile_results = {}
        for profile, setting in settings.items():
            probability = float(cal.apply_temperature(np.array([score]), setting["temperature"])[0])
            label = str(cal.to_labels(np.array([probability]), setting["lower"], setting["upper"]).iloc[0])
            profile_results[profile] = {"support_probability": probability, "label": label,
                                       "temperature": setting["temperature"],
                                       "lower": setting["lower"], "upper": setting["upper"]}
        main = profile_results["custom"]
        if c.label != main["label"] or abs(c.score - main["support_probability"]) > 1e-5:
            infrastructure_failures.append({"case": case["id"], "reason": "UI/direct saved-setting mismatch",
                                            "ui_score": c.score, "direct_score": main["support_probability"]})
        for part in parts:
            if ex.answer[part.start:part.end] != part.text:
                infrastructure_failures.append({"case": case["id"], "reason": "Original-answer offset mismatch"})
        record = E.verification_record(ex, result)
        quotation = audit(record, case["source"])
        if quotation["status"] == "FAIL":
            infrastructure_failures.append({"case": case["id"], "reason": "Quotation is not verbatim"})
        if case["source"] and quotation["status"] != "PASS":
            infrastructure_failures.append({"case": case["id"], "reason": "Nonempty source yielded no quote"})
        if not case["source"] and c.evidence:
            infrastructure_failures.append({"case": case["id"], "reason": "Evidence fabricated for empty source"})
        if case["id"] == "long_source_windows":
            windows = v.windows(parts[0].text, 0, passage)
            pairs = [(parts[0].text, " ".join(passage["sentences"][j] for j in w)) for w in windows]
            probabilities = v._entail_prob(pairs)
            best = int(np.argmax(probabilities))
            expected_window = pairs[best][1]
            max_window_check = {"windows": len(windows), "max_window_probability": float(probabilities[best]),
                                "returned_probability": score, "selected_window_text_matches": expected_window == raw.evidence_used.iloc[0],
                                "max_difference": abs(float(probabilities[best]) - score)}
            if len(windows) < 2 or max_window_check["max_difference"] > 1e-5 or not max_window_check["selected_window_text_matches"]:
                infrastructure_failures.append({"case": case["id"], "reason": "Max-over-windows check failed"})
        row = {"case": case["id"], "group": case["group"], "expected": case["expected"],
               "claim": case["claim"], "source": case["source"], "raw_support_score": score,
               "custom": main, "inserted_profile_sensitivity_only": profile_results["inserted"],
               "actual_ui_label": c.label, "actual_ui_score": c.score,
               "quotation": quotation, "evidence_used": raw.evidence_used.iloc[0],
               "ms_per_claim_score_only": ms}
        rows.append(row)
        records.append({"case": case["id"], "original_source": case["source"], "ui_record": record})
        print(f"{i:02d}/{len(cases)} {case['id']}: {c.label}, p_support={c.score:.4f}, quote={quotation['status']}", flush=True)
        write_json(out / "partial_results.json", rows)

    for path, expected in source_before.items():
        if sha(path) != expected:
            raise RuntimeError("Source changed during run: " + path)
    checkpoint_after = {f: sha(checkpoint / f) for f in required}
    if checkpoint_before != checkpoint_after:
        raise RuntimeError("Checkpoint changed during read-only checks")
    for name, expected in harness.items():
        if sha(HERE / name) != expected:
            raise RuntimeError("Frozen rehearsal changed during run: " + name)

    equivalent = [r for r in rows if r["group"] in ["ac5_contract_example", "equivalent_format"]]
    negatives = [r for r in rows if r["group"] == "genuine_error_control"]
    core = next(r for r in rows if r["case"] == "contract_billion_to_million")
    quotes = [q for r in rows for q in r["quotation"]["quotes"]]
    summary = {"unit_checks": {"run": unit.testsRun, "failed": len(unit.failures), "errors": len(unit.errors)},
               "real_seed1_loaded": True, "device": model.device().type, "gpu": model.gpu_name(),
               "checkpoint_unchanged": True,
               "ac3": {"quoted_strings": len(quotes), "mismatches": sum(not q["exact_match"] for q in quotes)},
               "ui_backend_direct_consistency": not any(x["reason"].startswith("UI/direct") for x in infrastructure_failures),
               "max_over_windows": max_window_check,
               "ac5_contract_example": {"label": core["actual_ui_label"], "not_unsupported": core["actual_ui_label"] != "Unsupported"},
               "equivalent_format": {"n": len(equivalent),
                                     "supported": sum(r["actual_ui_label"] == "Supported" for r in equivalent),
                                     "uncertain": sum(r["actual_ui_label"] == "Uncertain" for r in equivalent),
                                     "unsupported": sum(r["actual_ui_label"] == "Unsupported" for r in equivalent)},
               "genuine_error_controls": {"n": len(negatives),
                                         "unsupported": sum(r["actual_ui_label"] == "Unsupported" for r in negatives),
                                         "uncertain": sum(r["actual_ui_label"] == "Uncertain" for r in negatives),
                                         "supported": sum(r["actual_ui_label"] == "Supported" for r in negatives)},
               "infrastructure_failures": infrastructure_failures, "elapsed_minutes": (time.perf_counter()-started)/60}
    write_json(out / "results.json", {"scope": metadata["scope"], "summary": summary, "settings": settings, "cases": rows})
    write_json(out / "ui_records_with_original_sources.json", records)
    with (out / "case_results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        keys = ["case","group","expected","actual_ui_label","actual_ui_score","raw_support_score","inserted_label","quotation_status","claim","source","selected_quote"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k:r[k] for k in keys if k in r},
                             "inserted_label": r["inserted_profile_sensitivity_only"]["label"],
                             "quotation_status": r["quotation"]["status"],
                             "selected_quote": " | ".join(q["quote"] for q in r["quotation"]["quotes"])})
    write_json(out / "provenance_after.json", {"checkpoint_sha256": checkpoint_after, "source_unchanged": True,
                                              "harness_unchanged": True, "finished_at_utc": datetime.now(timezone.utc).isoformat()})
    print("COMPLETE", json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if infrastructure_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
