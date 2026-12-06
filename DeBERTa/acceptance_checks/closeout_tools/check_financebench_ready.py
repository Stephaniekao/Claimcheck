"""Validate a human-annotated FinanceBench manifest; never run a model."""
import argparse,json,re
from pathlib import Path


def check(data):
    examples=data.get("examples",[]);reserved=data.get("reserved_blind_ids",[])
    problems=[]
    if len(reserved)!=3 or len(set(reserved))!=3:problems.append("Need the three reserved blind IDs, without loading their answers.")
    ids=[x.get("example_id") for x in examples]
    if len(examples)!=147 or len(set(ids))!=147:problems.append("Need 147 distinct non-blind evaluation examples.")
    if set(ids)&set(reserved):problems.append("A reserved blind ID leaked into the 147-example manifest.")
    wrong=total=0
    for ex in examples:
        if not ex.get("human_verified_source") or not ex.get("answer") or not ex.get("source"):
            problems.append("Unverified/missing source or answer: "+str(ex.get("example_id")))
        claims=ex.get("gold_claims",[])
        if not claims or [g.get("n") for g in claims]!=list(range(1,len(claims)+1)):
            problems.append("Missing complete numbered claim annotations: "+str(ex.get("example_id")))
        cursor=0;covered=set()
        for g in claims:
            text=g.get("text","");pos=ex.get("answer","").find(text,cursor) if text.strip() else -1
            if pos<0:problems.append("Claim not found verbatim/in order: "+str(ex.get("example_id")))
            else:covered.update(range(pos,pos+len(text)));cursor=pos+len(text)
            if not g.get("human_verified_gold") or g.get("label") not in {"Supported","Unsupported"}:
                problems.append("Human claim-level gold still needed: "+str(ex.get("example_id")))
            total+=1;wrong+=g.get("label")=="Unsupported"
        markers=set()
        for match in re.finditer(r"(?m)^\s*(?:[-*•]|\d{1,2}[.)])\s+",ex.get("answer","")):
            markers.update(range(match.start(),match.end()))
        if any(ch.isalnum() and i not in covered and i not in markers for i,ch in enumerate(ex.get("answer",""))):
            problems.append("Claim annotations omit original-answer content: "+str(ex.get("example_id")))
    return {"status":"READY_FOR_REVIEW" if not problems else "NOT_READY",
            "examples":len(examples),"claims":total,"unsupported_gold":wrong,
            "auroc_defined":0<wrong<total,
            "problems":problems,"model_run":False,
            "note":"Human readiness/schema check only. READY is not permission to run the held-out set. If every claim is Supported, AUROC is undefined; do not invent errors just to obtain AUROC."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args();r=check(json.loads(a.manifest.read_text(encoding="utf-8-sig")))
    text=json.dumps(r,ensure_ascii=False,indent=2)
    if a.output:a.output.write_text(text+"\n",encoding="utf-8")
    print(text);raise SystemExit(0 if r["status"]=="READY_FOR_REVIEW" else 2)
