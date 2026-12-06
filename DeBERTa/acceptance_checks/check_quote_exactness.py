"""Literal quotation audit for a UI-exported record; no model or dataset imports."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def audit(record: dict, source: str) -> dict:
    claims = record.get("claims")
    if not isinstance(claims, list):
        raise ValueError("Expected a UI record with a claims list")
    quotes, absent = [], []
    for i, claim in enumerate(claims):
        evidence = claim.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError("Each claim.evidence must be a list of quoted strings")
        if not evidence:
            absent.append(claim.get("n", i + 1))
        for quote in evidence:
            if not isinstance(quote, str):
                raise ValueError("Evidence must be quoted text, not line indexes")
            position = source.find(quote) if quote.strip() else -1
            quotes.append({"claim_n": claim.get("n", i + 1), "quote": quote,
                           "exact_match": position >= 0,
                           "start": position if position >= 0 else None,
                           "end": position + len(quote) if position >= 0 else None})
    mismatches = sum(not q["exact_match"] for q in quotes)
    status = "FAIL" if mismatches else ("PASS" if quotes else "NOT_VERIFIED_NO_QUOTES")
    return {"status": status, "quote_count": len(quotes), "mismatch_count": mismatches,
            "claims_without_evidence": absent, "quotes": quotes,
            "scope": "Exact string membership only; relevance and prediction correctness are not certified."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = json.loads(args.record.read_text(encoding="utf-8-sig"))
    # Preserve all source characters, including newline conventions.
    with args.source.open("r", encoding="utf-8-sig", newline="") as stream:
        source = stream.read()
    result = audit(record, source)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return {"PASS": 0, "FAIL": 1, "NOT_VERIFIED_NO_QUOTES": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
