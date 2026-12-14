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
dev = df.iloc[:b]
test = df.iloc[b:]
root = Path(__file__).resolve().parent.parent

model = joblib.load(root / "models" / "final_lr.joblib")
names = model.named_steps["prep"].get_feature_names_out()
coef = dict(zip(names, model.named_steps["model"].coef_[0]))

cat_cols = []
for g in ["client", "history", "contact"]:
    cat_cols += list(GROUPS[g][1])

rows = []
for col in cat_cols:
    levels = dev[col].value_counts().index
    base = coef.get(f"cat__{col}_{levels[0]}", np.nan)
    for lvl in levels:
        d = dev[dev[col] == lvl]
        t = test[test[col] == lvl]
        c = coef.get(f"cat__{col}_{lvl}", np.nan)
        rows.append({
            "variable": col,
            "level": lvl,
            "dev_rows": len(d),
            "dev_yes": d["target"].astype(int).mean(),
            "test_rows": len(t),
            "test_yes": t["target"].astype(int).mean(),
            "coef": c,
            "gap_vs_most_common": c - base,
            "odds_x_vs_most_common": np.exp(c - base),
        })

tbl = pd.DataFrame(rows).round(3)
print("ONE ROW PER LEVEL (gap = coefficient minus the coefficient of the")
print("most common level of that variable; odds_x = e to the power of the gap)")
print(tbl.to_string(index=False))
print()

print("NUMERIC COLUMNS (coefficient per 1 standard deviation, scaled)")
for k in ["num__age", "num__previous", "num__was_contacted_before"]:
    print(f"  {k:28s} {coef[k]:+.3f}")
print()

print("TEST BLOCK: poutcome vs was_contacted_before")
print(pd.crosstab(test["poutcome"], test["was_contacted_before"]).to_string())

tbl.to_csv(root / "outputs" / "level_table.csv", index=False)
print()
print("saved level_table.csv in outputs")