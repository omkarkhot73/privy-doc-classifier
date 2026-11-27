"""Run the whole prototype:  python run_prototype.py   (optionally: --budget-per-doc 0.004)"""
import argparse, json, os
import pandas as pd
from privy import config as C
from privy.synth import make_split, add_duplicates
from privy.pipeline import fit_models, calibrate_thresholds, run_cascade
from privy.evaluate import per_class, summarise, project

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=3000); ap.add_argument("--val", type=int, default=1500)
ap.add_argument("--test", type=int, default=3000); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--budget-per-doc", type=float, default=None, help="optional INR/doc cap to demo the budget controller")
ap.add_argument("--out", default="results"); a = ap.parse_args()

train = make_split(a.train, a.seed); val = make_split(a.val, a.seed + 1, 10**6); test_u = make_split(a.test, a.seed + 2, 2 * 10**6)
test = add_duplicates(test_u, C.ASSUMED["duplicate_rate"], a.seed + 3)
print(f"train={len(train)} val={len(val)} test_unique={len(test_u)} test_objects={len(test)}")
models = fit_models(train)
th = calibrate_thresholds(models, val)          # frozen BEFORE touching the test set
res = run_cascade(models, th, test, budget_per_doc=a.budget_per_doc)
y_true = [d["label"] for d in test]; df = per_class(y_true, res["y_pred"]); s = summarise(df, y_true, res["y_pred"])
stage_share = pd.Series(res["stage"]).value_counts(normalize=True).round(4).to_dict()
proj, per = project(res, len(test_u))
n = res["n_unique"]; total = sum(res["ledger"].values())
s.update({"stage_share_all_objects": stage_share, "unique_docs": n, "total_objects": res["n_total"],
          "measured_cost_per_unique_doc_inr": round(total / n, 6),
          "cost_breakdown_per_unique_doc_inr": {k: round(v / 1, 6) for k, v in per.items()},
          "projected_5M_cost_inr": proj, "lean_mode_docs": res["lean_chunks"], "thresholds": th})
os.makedirs(a.out, exist_ok=True)
df.to_csv(f"{a.out}/per_class_metrics.csv", index=False); json.dump(s, open(f"{a.out}/summary.json", "w"), indent=2)
print(df.to_string(index=False)); print(json.dumps({k: v for k, v in s.items() if k != "thresholds"}, indent=2))
