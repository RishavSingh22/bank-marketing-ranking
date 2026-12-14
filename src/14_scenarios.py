import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from common import load, split_points, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
test = df.iloc[b:].reset_index(drop=True)
root = Path(__file__).resolve().parent.parent
model = joblib.load(root / "models" / "final_lr.joblib")

feat = []
for g in ["client", "history", "contact"]:
    nn, cc = GROUPS[g]
    feat += list(nn) + list(cc)

base = {
    "age": 40, "job": "admin.", "marital": "married",
    "education": "university.degree", "default": "no",
    "housing": "yes", "loan": "no", "contact": "cellular",
    "previous": 0, "was_contacted_before": False,
    "poutcome": "nonexistent",
}
none_ = {}
failure = {"previous": 1, "poutcome": "failure"}
success = {"previous": 1, "was_contacted_before": True,
           "poutcome": "success"}
scenarios = {
    "baseline: no earlier campaign, cellular": none_,
    "same, telephone": {"contact": "telephone"},
    "same, default unknown": {"default": "unknown"},
    "same, student": {"job": "student"},
    "same, retired": {"job": "retired"},
    "same, age 25": {"age": 25},
    "same, age 65": {"age": 65},
    "earlier campaign: failure": failure,
    "earlier campaign: success": success,
    "earlier success, telephone": {**success, "contact": "telephone"},
}
rows = []
for name, change in scenarios.items():
    r = {**base, **change}
    rows.append(r)
X = pd.DataFrame(rows)[feat]
X["was_contacted_before"] = X["was_contacted_before"].astype(bool)
p = model.predict_proba(X)[:, 1]
out = pd.DataFrame({"scenario": list(scenarios), "model_score": p})
out["times_baseline"] = out["model_score"] / out["model_score"].iloc[0]
print("SCENARIOS (model score = the model's probability, which runs about")
print("2x too low on the test block; compare rows with each other)")
print(out.round(3).to_string(index=False))
print()

ptest = model.predict_proba(test[feat])[:, 1]
dec = pd.read_csv(root / "outputs" / "test_deciles.csv", index_col=0)
cut = []
for i in range(1, 11):
    lo = float(np.quantile(ptest, 1 - i / 10))
    cut.append({"tenth": i, "min_score": lo,
                "test_actual_yes": float(dec["actual_yes"].iloc[i - 1])})
cut = pd.DataFrame(cut)
print("SCORE CUTOFFS on the test block (tenth 1 = highest scores)")
print(cut.round(4).to_string(index=False))
cut.round(5).to_csv(root / "outputs" / "score_cutoffs.csv", index=False)
out.round(4).to_csv(root / "outputs" / "scenarios.csv", index=False)
print()
print("saved score_cutoffs.csv and scenarios.csv in outputs")