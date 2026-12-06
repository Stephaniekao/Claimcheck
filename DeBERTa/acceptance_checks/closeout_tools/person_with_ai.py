"""Plan/analyze a small Person-with-AI walkthrough; no invented observations."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
import re
from pathlib import Path
import statistics

CONDITIONS={"source_only","with_ai"}
JUDGMENTS={"Supported","Unsupported","Uncertain"}


def validate_cases(config):
    cases=config.get("cases",[])
    if len(cases)!=8 or len({c.get("case_id") for c in cases})!=8:
        raise ValueError("Prepare eight different single-claim development cases.")
    if Counter(c.get("set") for c in cases)!={"A":4,"B":4}:
        raise ValueError("Need four cases in A and four in B.")
    for c in cases:
        if not c.get("human_verified_gold") or c.get("gold") not in {"Supported","Unsupported"}:
            raise ValueError("A human must verify each gold label before participants see the task.")
        if c.get("reserved_blind") is not False:raise ValueError("Do not use reserved showcase/blind cases.")
        if not c.get("claim","").strip() or not c.get("source","").strip():raise ValueError("Claim and source are required.")
    for group in ["A","B"]:
        counts=Counter(c["gold"] for c in cases if c["set"]==group)
        if counts!={"Supported":2,"Unsupported":2}:raise ValueError("Each set needs two correct and two wrong claims.")
    return cases


def assignments(config,participants):
    cases=validate_cases(config)
    if len(participants)<2 or len(set(participants))!=len(participants):raise ValueError("Use at least two distinct anonymous IDs for this proposed counterbalanced plan.")
    if any(not re.fullmatch(r"P\d{2,4}",pid) for pid in participants):raise ValueError("Use anonymous IDs such as P01 and P02, not real names.")
    out=[]
    for i,pid in enumerate(participants):
        # Each participant sees every case once, in two different modes.
        blocks=[("A","source_only"),("B","with_ai")] if i%2==0 else [("A","with_ai"),("B","source_only")]
        number=0
        for group,condition in blocks:
            for case in [c for c in cases if c["set"]==group]:
                number+=1
                out.append({"participant_id":pid,"trial_id":str(number),"case_id":case["case_id"],"condition":condition})
    return out


def analyze(config,plan,participants,observations):
    try:
        cases={c["case_id"]:c for c in validate_cases(config)}
        consent={x["participant_id"]:str(x["consent"]).strip().lower()=="yes" and str(x.get("withdrawn","no")).strip().lower()!="yes" for x in participants}
        if not observations:return {"status":"NOT_RUN","reason":"No real participant observations supplied.","descriptive_only":True}
        expected={(x["participant_id"],str(x["trial_id"])):x for x in plan}
        if len(expected)!=len(plan) or not expected:raise ValueError("Assignments missing or duplicated.")
        if not all(consent.get(pid,False) for pid,_ in expected):raise ValueError("Participants must consent and not be withdrawn.")
        for pid in {x[0] for x in expected}:
            rows=[x for k,x in expected.items() if k[0]==pid]
            if len(rows)!=8 or len({x["case_id"] for x in rows})!=8 or Counter(x["condition"] for x in rows)!={"source_only":4,"with_ai":4}:
                raise ValueError("Each participant needs eight unique cases, four per mode.")
        seen=set();valid=[]
        for row in observations:
            key=(row["participant_id"],str(row["trial_id"]))
            if key in seen:raise ValueError("Duplicate response; do not count repeated attempts.")
            seen.add(key)
            if key not in expected:raise ValueError("Unplanned trial.")
            exp=expected[key]
            if row["case_id"]!=exp["case_id"] or row["condition"]!=exp["condition"]:raise ValueError("Response does not match frozen assignment.")
            if row["judgment"] not in JUDGMENTS:raise ValueError("Unknown user judgment.")
            seconds=float(row["elapsed_seconds"])
            if not (0<seconds<86400):raise ValueError("Record real positive elapsed seconds; no default/imputed times.")
            valid.append({**row,"seconds":seconds,"correct":row["judgment"]==cases[row["case_id"]]["gold"]})
        missing=sorted(expected.keys()-seen)
        results={}
        for pid in sorted({x[0] for x in expected}):
            per={}
            for condition in sorted(CONDITIONS):
                rows=[x for x in valid if x["participant_id"]==pid and x["condition"]==condition]
                per[condition]={"n":len(rows),"correct":sum(x["correct"] for x in rows),
                                "accuracy":sum(x["correct"] for x in rows)/len(rows) if rows else None,
                                "median_seconds":statistics.median(x["seconds"] for x in rows) if rows else None,
                                "uncertain":sum(x["judgment"]=="Uncertain" for x in rows)}
            if all(per[c]["n"] for c in CONDITIONS):
                per["with_ai_minus_source_only"]={"accuracy":per["with_ai"]["accuracy"]-per["source_only"]["accuracy"],
                                                 "median_seconds":per["with_ai"]["median_seconds"]-per["source_only"]["median_seconds"]}
            results[pid]=per
        return {"status":"COMPLETE" if not missing else "INCOMPLETE","missing_trials":[list(k) for k in missing],
                "observed_trials":len(valid),"planned_trials":len(expected),"per_participant":results,
                "descriptive_only":True,"limitation":"Small exploratory walkthrough; task difficulty, order and participants affect results. No general or statistically significant improvement is claimed."}
    except (ValueError,KeyError,TypeError) as exc:
        return {"status":"INVALID","reason":str(exc),"descriptive_only":True}


def readcsv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def writecsv(path,rows,fields):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("plan");a.add_argument("--cases",type=Path,required=True);a.add_argument("--participants",nargs="+",required=True);a.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("analyze")
    for name in ["cases","assignments","participants","observations","output"]:a.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    config=json.loads(a.cases.read_text(encoding="utf-8-sig"))
    if a.command=="plan":
        rows=assignments(config,a.participants)
        writecsv(a.output,rows,["participant_id","trial_id","case_id","condition"])
        print("Assignments prepared; no participants have been tested.");return 0
    result=analyze(config,readcsv(a.assignments),readcsv(a.participants),readcsv(a.observations))
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result["status"]=="COMPLETE" else 2


if __name__=="__main__":raise SystemExit(main())
