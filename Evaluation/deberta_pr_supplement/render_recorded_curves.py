"""Re-render published PR points only; never read predictions or datasets."""
from pathlib import Path
import argparse,json,hashlib
import run_saved_pr as R
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path(__file__).resolve().parent/"recorded_results")
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results"/"figures_only")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    res=json.loads((a.input/"pr_metrics.json").read_text(encoding="utf-8"))
    curves={}
    for subset,short in R.P.SUBSETS.items():
        curves[subset]={m:[("",pd.read_csv(a.input/f"{short}_{m.lower()}_pr_points.csv"))] for m in ["Baseline","Classical"]}
        curves[subset]["DeBERTa"]=[(k,pd.read_csv(a.input/f"{short}_deberta_seed{k}_pr_points.csv")) for k in ["0","1","2"]]
    R.OUT=a.output;R.plot(curves,res)
    note={"prediction_files_read":False,"statistics_recomputed":False,"input_metrics_sha256":hashlib.sha256((a.input/"pr_metrics.json").read_bytes()).hexdigest()}
    (a.output/"render_provenance.json").write_text(json.dumps(note,indent=2)+"\n",encoding="utf-8")
    print("Rendered recorded points only; no models or prediction files read.")

if __name__=="__main__":main()
