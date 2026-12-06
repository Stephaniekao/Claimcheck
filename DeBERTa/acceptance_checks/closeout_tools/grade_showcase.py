"""AC1/AC2/AC3 scoring of five private UI exports; no model inference."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from check_quote_exactness import audit

TYPES={"numbers","reporting_periods","company_names","business_segments","unsupported_conclusions"}
LABELS={"Supported","Unsupported","Uncertain"}


def validate_materials(manifest):
    if not manifest.get("human_confirmed_not_used_for_development"):
        raise ValueError("A human must confirm that these are reserved acceptance answers, not development cases.")
    examples=manifest.get("examples",[])
    if len(examples)!=5 or Counter(x.get("group") for x in examples)!={"blind_errors":3,"correct_answers":2}:
        raise ValueError("Need exactly three blind-error answers and two correct answers.")
    ids=[x["example_id"] for x in examples]
    if len(set(ids))!=5:raise ValueError("Example IDs must be unique.")
    errors=[]
    for x in examples:
        if not isinstance(x.get("answer"),str) or not x["answer"].strip() or not isinstance(x.get("source"),str) or not x["source"].strip():
            raise ValueError("Answer and exact original source text are required.")
        gold=x.get("gold_claims",[])
        if not gold or [g["n"] for g in gold]!=list(range(1,len(gold)+1)):
            raise ValueError("Annotate every claim with consecutive n=1..N.")
        cursor=0;covered=set()
        markers=set()
        for match in re.finditer(r"(?m)^\s*(?:[-*•]|\d{1,2}[.)])\s+",x["answer"]):
            markers.update(range(match.start(),match.end()))
        for g in gold:
            text=g.get("text","")
            position=x["answer"].find(text,cursor) if text.strip() else -1
            if position<0:raise ValueError("Gold claim is not an ordered verbatim part of the answer.")
            covered.update(range(position,position+len(text)))
            cursor=position+len(text)
            if g.get("label") not in {"Supported","Unsupported"}:raise ValueError("Human gold must be binary, not a model label.")
            if x["group"]=="correct_answers" and g["label"]!="Supported":raise ValueError("AC2 answers must be wholly correct.")
            if g["label"]=="Unsupported":
                if g.get("error_type") not in TYPES:raise ValueError("Unknown AC1 error type.")
                errors.append(g["error_type"])
                for q in g.get("relevant_evidence_quotes",[]):
                    if not q or q not in x["source"]:raise ValueError("Gold evidence must quote the source exactly.")
        if any(not ch.isspace() and i not in covered and i not in markers for i,ch in enumerate(x["answer"])):
            raise ValueError("Gold annotations do not cover the full answer.")
    if Counter(errors)!=Counter({k:2 for k in TYPES}):
        raise ValueError("AC1 needs ten separate error claims: two per error type.")
    return examples


def grade(manifest,records):
    try:
        examples=validate_materials(manifest)
        details=[];quote_results={};correct_labels=[];hit=exact_hit=relevant_hit=unknown_relevance=0;strict=0
        for x in examples:
            record=records.get(x["example_id"])
            if not isinstance(record,dict):raise ValueError("Missing UI export for "+x["example_id"])
            if record.get("answer")!=x["answer"]:raise ValueError("Exported answer differs from frozen answer.")
            pred=record.get("claims",[])
            if len(pred)!=len(x["gold_claims"]):raise ValueError("Claim coverage mismatch; cannot silently ignore missing/merged claims.")
            if [p.get("n") for p in pred]!=list(range(1,len(pred)+1)):raise ValueError("Exported claim numbering is invalid.")
            qa=audit(record,x["source"]);quote_results[x["example_id"]]=qa
            for gold,p in zip(x["gold_claims"],pred):
                if p.get("text")!=gold["text"] or p.get("label") not in LABELS:
                    raise ValueError("Gold/output claim alignment or label mismatch.")
                if x["group"]=="correct_answers":
                    correct_labels.append(p["label"])
                elif gold["label"]=="Unsupported":
                    flagged=p["label"] in {"Unsupported","Uncertain"}
                    strict+=p["label"]=="Unsupported";hit+=flagged
                    quotes=p.get("evidence",[])
                    exact=bool(quotes) and all(isinstance(q,str) and bool(q.strip()) and q in x["source"] for q in quotes)
                    relevant=bool(gold.get("relevant_evidence_quotes")) and exact and any(
                        gq in q for gq in gold.get("relevant_evidence_quotes",[]) for q in quotes)
                    exact_hit+=flagged and exact;relevant_hit+=flagged and relevant
                    unknown_relevance+=flagged and exact and not gold.get("relevant_evidence_quotes")
                    details.append({"example_id":x["example_id"],"claim_n":gold["n"],"error_type":gold["error_type"],
                                    "prediction":p["label"],"flagged":flagged,"exact_quote":exact,"gold_relevant_quote_matched":relevant})
        ac1_status="PASS" if relevant_hit>=9 else ("PENDING_MANUAL_RELEVANCE" if relevant_hit+unknown_relevance>=9 else "FAIL")
        false_alarms=correct_labels.count("Unsupported");uncertain=correct_labels.count("Uncertain")
        ac2_pass=false_alarms<=1 and 3*uncertain<=len(correct_labels)
        mismatch=sum(x["mismatch_count"] for x in quote_results.values())
        count=sum(x["quote_count"] for x in quote_results.values())
        ac3_status="FAIL" if mismatch else ("PASS" if count else "NOT_VERIFIED_NO_QUOTES")
        statuses=[ac1_status,"PASS" if ac2_pass else "FAIL",ac3_status]
        overall="PASS" if all(s=="PASS" for s in statuses) else ("FAIL" if "FAIL" in statuses else "PENDING_MANUAL_REVIEW")
        return {"status":overall,"originator_signoff_required":True,
                "blindness_assurance":"Human attestation; software cannot independently verify prior exposure or semantic gold correctness.",
                "AC1":{"status":ac1_status,"errors":10,"strict_flagged":strict,"lenient_flagged":hit,
                       "flagged_with_exact_evidence":exact_hit,"flagged_with_gold_relevant_evidence":relevant_hit,
                       "pending_relevance":unknown_relevance,"minimum":9},
                "AC2":{"status":"PASS" if ac2_pass else "FAIL","claims":len(correct_labels),"false_alarms":false_alarms,
                       "uncertain":uncertain,"uncertain_fraction":uncertain/len(correct_labels),"maximum_false_alarms":1,"maximum_uncertain_fraction":1/3},
                "AC3":{"status":ac3_status,"quoted_strings":count,"mismatches":mismatch},
                "error_details":details}
    except (ValueError,KeyError,TypeError) as exc:
        return {"status":"INCOMPLETE","reason":str(exc),"originator_signoff_required":True}


def fingerprint(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--freeze",type=Path,help="Validate and freeze human-prepared materials BEFORE running the UI")
    p.add_argument("--frozen",type=Path,help="Previously created freeze file")
    p.add_argument("--records-dir",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args();manifest=json.loads(a.manifest.read_text(encoding="utf-8-sig"))
    if a.freeze:
        if a.freeze.exists():raise FileExistsError("Freeze file already exists; do not overwrite the record of prior materials.")
        validate_materials(manifest)
        result={"manifest_sha256":fingerprint(a.manifest),"created_at_utc":datetime.now(timezone.utc).isoformat(),
                "grader_sha256":fingerprint(Path(__file__)),
                "scope":"Materials only; no acceptance predictions have been evaluated."}
        a.freeze.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");print("Materials frozen; no model was run.");return 0
    if not a.frozen or not a.records_dir:p.error("Grading requires --frozen and --records-dir")
    frozen=json.loads(a.frozen.read_text())
    if fingerprint(Path(__file__))!=frozen["grader_sha256"]:raise ValueError("Grader code differs from the frozen version.")
    if fingerprint(a.manifest)!=frozen["manifest_sha256"]:raise ValueError("Materials changed after freezing.")
    records={}
    for ex in manifest["examples"]:
        file=(a.records_dir/ex["record_file"]).resolve()
        if not file.is_relative_to(a.records_dir.resolve()):raise ValueError("Record path must stay inside records-dir.")
        rec=json.loads(file.read_text(encoding="utf-8-sig"))
        if rec.get("checked_at_utc","")<frozen["created_at_utc"][:19]+"Z":raise ValueError("UI record predates material freeze.")
        records[ex["example_id"]]=rec
    result=grade(manifest,records)
    result["frozen_manifest_sha256"]=frozen["manifest_sha256"]
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if a.output:a.output.write_text(text+"\n",encoding="utf-8")
    print(text)
    return 0 if result["status"]=="PASS" else (2 if result["status"].startswith(("INCOMPLETE","PENDING")) else 1)


if __name__=="__main__":raise SystemExit(main())
