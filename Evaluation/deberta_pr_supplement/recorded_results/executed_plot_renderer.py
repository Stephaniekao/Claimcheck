"""Render already-calculated PR points only; do not reread prediction files."""
from pathlib import Path
import hashlib,json
import pandas as pd
import run_saved_pr as R
out=R.OUT
res=json.loads((out/"pr_metrics.json").read_text(encoding="utf-8"))
curves={}
for subset,short in R.P.SUBSETS.items():
    curves[subset]={}
    for method in ["Baseline","Classical"]:
        curves[subset][method]=[("",pd.read_csv(out/f"{short}_{method.lower()}_pr_points.csv"))]
    curves[subset]["DeBERTa"]=[(seed,pd.read_csv(out/f"{short}_deberta_seed{seed}_pr_points.csv")) for seed in ["0","1","2"]]
R.plot(curves,res)
note={"prediction_files_reread":False,"statistics_recomputed":False,
      "reason":"Use a generic shared random-ranking legend and annotate each subset's own base rate.",
      "statistics_source_snapshot":"executed_statistics_source.py",
      "plot_renderer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "plot_helper_sha256":hashlib.sha256((R.HERE/"run_saved_pr.py").read_bytes()).hexdigest()}
(out/"plot_render_provenance.json").write_text(json.dumps(note,indent=2)+"\n",encoding="utf-8")
print("Rendered existing PR points; no prediction files read, no statistics recomputed.")
