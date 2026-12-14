import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load, split_points, make_preprocessor, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
train = df.iloc[:a]
valid = df.iloc[a:b]
# final test = df.iloc[b:] is never used here

ytr = train["target"].astype(int).values
yva = valid["target"].astype(int).values

order = ["mar", "apr", "may", "jun", "jul", "aug",
         "sep", "oct", "nov", "dec"]


def by(d, col, labels=None):
    t = d.assign(y=d["target"].astype(int)).groupby(col)["y"].agg(
        rows="size", yes_rate="mean")
    if labels:
        t = t.reindex([x for x in labels if x in t.index])
    return t.round(3)


print("FIRST and LAST month in each block (row order):")
print("  train: ", train["month"].iloc[0], "->", train["month"].iloc[-1])
print("  valid: ", valid["month"].iloc[0], "->", valid["month"].iloc[-1])

print("\nTRAIN by month")
print(by(train, "month", order).to_string())
print("\nVALIDATION by month")
print(by(valid, "month", order).to_string())

seen = set(train["month"].unique())
unseen_mask = ~valid["month"].isin(seen)
print("\nMonths in train:", sorted(seen, key=order.index))
print("Share of validation rows whose month never appears in train:",
      round(unseen_mask.mean(), 3))
if unseen_mask.any():
    print("  yes rate, validation rows with UNSEEN month:",
          round(yva[unseen_mask.values].mean(), 3))
if (~unseen_mask).any():
    print("  yes rate, validation rows with SEEN month:  ",
          round(yva[(~unseen_mask).values].mean(), 3))

print("\nTRAIN by weekday")
print(by(train, "day_of_week").to_string())
print("\nVALIDATION by weekday")
print(by(valid, "day_of_week").to_string())


def cols(groups):
    num, cat = [], []
    for g in groups:
        n, c = GROUPS[g]
        num += list(n)
        cat += list(c)
    return num, cat


base_num, base_cat = cols(["client", "history", "contact"])
variants = {
    "A (no month, no weekday)": [],
    "A + month only": ["month"],
    "A + weekday only": ["day_of_week"],
    "A + month + weekday": ["month", "day_of_week"],
}
print("\nLogistic regression, trained on train, scored on validation:")
for name, extra in variants.items():
    cat = base_cat + extra
    pipe = Pipeline([("prep", make_preprocessor(base_num, cat)),
                     ("model", LogisticRegression(max_iter=3000))])
    pipe.fit(train[base_num + cat], ytr)
    score = pipe.predict_proba(valid[base_num + cat])[:, 1]
    print(f"  {name:28s} ROC-AUC {roc_auc_score(yva, score):.3f}")