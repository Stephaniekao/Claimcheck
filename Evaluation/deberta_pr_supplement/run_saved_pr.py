"""Supplemental PR statistics from the ORIGINAL saved labels/predictions only."""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OUT=HERE/"results"
sys.path.insert(0,str(HERE/".plot_deps"))
sys.path.insert(0,str(ROOT/"Evaluation"))
os.environ["MPLCONFIGDIR"]=str(HERE/".mpl_cache")
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

import numpy as np
import pandas as pd
import precision_recall as P


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def plot(curves,res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),dpi=160)
    for col,subset in enumerate(P.SUBSETS):
        base=res["results"][subset]["Baseline"]["base_rate"]
        for row in range(2):
            ax=axes[row,col]
            for method,items in curves[subset].items():
                for seed,points in items:
                    main=method!="DeBERTa" or seed=="1"
                    label=method+(" seed 1" if method=="DeBERTa" else "")
                    ax.step(points.recall,points.precision,where="post",color=P.COLORS[method],
                            lw=1.7 if main else .8,alpha=1 if main else .28,label=label if main else None)
                m=res["results"][subset][method]
                m=m["seeds"]["1"] if "seeds" in m else m
                ax.plot(m["test_recall"],m["test_precision"],"o",color=P.COLORS[method],
                        ms=5,markeredgecolor="white",markeredgewidth=.7)
            ax.axhline(base,color="#666666",ls="--",lw=1,label="Random ranking")
            ax.text(.98,.94,f"Base rate = {base:.4f}",transform=ax.transAxes,ha="right",va="top",fontsize=9)
            ax.set(xlim=(0,1),ylim=(0,1 if row==0 else .25),
                   xlabel="Recall (Unsupported)",ylabel="Precision (Unsupported)",
                   title=subset+(" - full range" if row==0 else " - precision zoom"))
            ax.grid(alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,frameon=False)
    fig.text(.02,.012,"Original saved labels; known sentence-key limitation. Supplemental reporting only. Dots: validation-selected operating points.",fontsize=8)
    fig.text(.02,.029,"DeBERTa seed 1 is solid; seeds 0 and 2 are faint. Intervals and each seed's metrics are in the CSV/JSON.",fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.95))
    fig.savefig(OUT/"pr_curves.png")
    fig.savefig(OUT/"pr_curves.svg")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"COMPLETE.json").exists():raise RuntimeError("Completed supplement exists; refusing automatic repeat")
    started=time.perf_counter()
    # Refuse the fallback that omits DeBERTa: every saved score file must exist.
    allowed=set()
    for short in P.SUBSETS.values():
        for split in ["validation","test"]:
            allowed.add((ROOT/f"Baseline/outputs/support_score/ragbench_{short}_{split}_scores.csv").resolve())
            for seed in P.DEBERTA_SEEDS:
                allowed.add((ROOT/f"DeBERTa/outputs/ragbench_{short}_{split}_scores_seed{seed}.csv").resolve())
    allowed.add((ROOT/"Classical/outputs/predictions_full_best.csv").resolve())
    allowed.add((ROOT/"Classical/outputs/final_test/ragbench_test_predictions.csv").resolve())
    for p in allowed:
        if not p.is_file():raise FileNotFoundError(p)
    inputs={str(p.relative_to(ROOT)):sha(p) for p in sorted(allowed)}
    save(OUT/"frozen_input_fingerprints.json",inputs)
    original_reader=pd.read_csv
    def guarded_csv(path,*args,**kwargs):
        if Path(path).resolve() not in allowed:raise RuntimeError("Unapproved CSV read: "+str(path))
        return original_reader(path,*args,**kwargs)
    pd.read_csv=guarded_csv
    def blocked(*args,**kwargs):raise RuntimeError("Original dataset access prohibited")
    pd.read_parquet=blocked
    # Test only synthetic evaluator fixtures before reading predictions.
    suite=unittest.defaultTestLoader.discover(str(ROOT/"Evaluation/tests"))
    stream=io.StringIO()
    tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/"unit_checks.log").write_text(stream.getvalue(),encoding="utf-8")
    if not tests.wasSuccessful():raise RuntimeError("Evaluator unit checks failed")
    print(f"Evaluator synthetic tests passed: {tests.testsRun}. Using 18 saved prediction files; no model or dataset loader.",flush=True)
    results,curves,flat={},{},[]
    rng=np.random.default_rng(P.SEED)
    for subset in P.SUBSETS:
        results[subset]={};curves[subset]={}
        for method,loader in [("Baseline",P.baseline),("Classical",P.classical)]:
            (val,_),(test,_)=loader(subset,"validation"),loader(subset,"test")
            print(subset,method,"supplemental statistics",flush=True)
            value=P.evaluate(val,test,rng)
            results[subset][method]=value
            points=P.pr_curve(test)
            curves[subset][method]=[("",points)]
            points.to_csv(OUT/f"{P.SUBSETS[subset]}_{method.lower()}_pr_points.csv",index=False)
            flat.append({"subset":subset,"method":method,"seed":"deterministic" if method=="Baseline" else "42",**value})
        seed_results={};curves[subset]["DeBERTa"]=[]
        for seed in P.DEBERTA_SEEDS:
            (val,_),(test,_)=P.deberta(subset,"validation",seed),P.deberta(subset,"test",seed)
            print(subset,"DeBERTa seed",seed,"supplemental statistics",flush=True)
            value=P.evaluate(val,test,rng)
            seed_results[seed]=value
            points=P.pr_curve(test)
            curves[subset]["DeBERTa"].append((seed,points))
            points.to_csv(OUT/f"{P.SUBSETS[subset]}_deberta_seed{seed}_pr_points.csv",index=False)
            flat.append({"subset":subset,"method":"DeBERTa","seed":seed,**value})
        ap=np.array([x["auprc"] for x in seed_results.values()])
        base=seed_results["0"]["base_rate"]
        results[subset]["DeBERTa"]={"seeds":seed_results,"summary":{
            "base_rate":base,"auprc_mean":float(ap.mean()),"auprc_std":float(ap.std(ddof=1)),
            "auprc_lift_mean":float(ap.mean()/base),
            "auroc_mean":float(np.mean([x["auroc"] for x in seed_results.values()]))}}
    for rel,fingerprint in inputs.items():
        if sha(ROOT/rel)!=fingerprint:raise RuntimeError("Input prediction changed: "+rel)
    notes=[
        "POST-HOC SUPPLEMENT: old frozen models and saved predictions only; no model inference or training.",
        "LABEL POLICY: original saved historical labels. The known sentence-key formatting limitation was not corrected here, so these are not corrected-label metrics.",
        "The precision/recall operating threshold is selected on validation only; it is supplemental and does not replace deployed thresholds.",
        "Test recall need not equal 0.80. Bootstrap intervals condition on these saved model scores and fixed validation-selected thresholds.",
        "Classical is seed42; DeBERTa is three individual models, not an ensemble.",
        "Original Week7 decision rule, published model and UI settings are unchanged; results are not used to choose a new method.",
        "The CSV column test_tuned_precision_at_recall_0.80 is retained only as an optimistic historical reference, not the main result."]
    provenance={"git":P.git(),"input_sha256":inputs,"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,
                "evaluator_sha256":sha(ROOT/"Evaluation/precision_recall.py"),"wrapper_sha256":sha(Path(__file__)),
                "label_policy":"original_saved_historical_labels_with_known_key_format_limitation",
                "publication_performed":False,
                "isolated_plot_packages":{d.metadata["Name"]:d.version for d in importlib.metadata.distributions(path=[str(HERE/".plot_deps")])}}
    res={"generated_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"target_recall":P.TARGET_RECALL,
         "bootstrap":{"draws":P.N_BOOT,"seed":P.SEED,"unit":"answer"},"results":results,"notes":notes,"provenance":provenance}
    save(OUT/"pr_metrics.json",res)
    keys=["subset","method","seed","n_claims","n_answers","n_unsupported","base_rate","auprc","auprc_ci95","auroc",
          "validation_threshold","validation_recall_at_threshold","test_precision","test_precision_ci95",
          "test_recall","test_recall_ci95","test_flagged","test_true_flags","flags_per_error_caught","test_tuned_precision_at_recall_0.80"]
    with (OUT/"pr_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(flat)
    md=P.markdown(res).replace("No model was rerun and no new test evaluation was made.",
        "No training or model inference was rerun. This is post-hoc reporting on saved test predictions.")
    md=md.replace("# Precision-recall on RAGBench test",
        "# Supplemental precision-recall: original saved historical labels\n\nKnown sentence-key formatting limitation remains; these are not corrected-label results.")
    (OUT/"pr_summary.md").write_text(md,encoding="utf-8")
    plot(curves,res)
    save(OUT/"COMPLETE.json",{"scope":"one supplemental saved-prediction analysis; no raw datasets or model calls",
         "label_policy":provenance["label_policy"],"prediction_inputs_unchanged":True,
         "evaluator_tests":tests.testsRun,"metric_rows":len(flat),"elapsed_seconds":time.perf_counter()-started})
    print("PR SUPPLEMENT COMPLETE",json.dumps({k:v["DeBERTa"]["summary"] for k,v in results.items()}),flush=True)


if __name__=="__main__":main()
