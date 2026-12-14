import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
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
folds = list(TimeSeriesSplit(n_splits=4).split(train))

blocks = {}
for i, (tr, te) in enumerate(folds, 1):
    blocks[f"fold {i} test"] = train.iloc[te]
blocks["validation"] = valid


def summary(d):
    y = d["target"].astype(int)
    prev = d["was_contacted_before"].astype(bool)
    cell = d["contact"] == "cellular"
    return {
        "rows": len(d),
        "yes": y.mean(),
        "prev_share": prev.mean(),
        "yes_if_prev": y[prev].mean() if prev.any() else np.nan,
        "yes_if_not_prev": y[~prev].mean(),
        "cell_share": cell.mean(),
        "yes_cell": y[cell].mean() if cell.any() else np.nan,
        "yes_tel": y[~cell].mean() if (~cell).any() else np.nan,
        "months": d["month"].iloc[0] + "->" + d["month"].iloc[-1],
    }


print("COMPOSITION of each block")
comp = pd.DataFrame({k: summary(v) for k, v in blocks.items()}).T
print(comp.to_string())
print()

print("poutcome: share of rows and yes rate, train vs validation")
for name, d in [("train", train), ("validation", valid)]:
    t = d.assign(y=d["target"].astype(int)).groupby("poutcome")["y"].agg(
        rows="size", yes_rate="mean")
    t["share"] = t["rows"] / len(d)
    print(name)
    print(t.round(3).to_string())
    print()


def cols(groups):
    num, cat = [], []
    for g in groups:
        n, c = GROUPS[g]
        num += list(n)
        cat += list(c)
    return num, cat


def make_pipe(num, cat):
    return Pipeline([("prep", make_preprocessor(num, cat)),
                     ("model", LogisticRegression(max_iter=3000))])


sets = {
    "client only": ["client"],
    "history only": ["history"],
    "contact only": ["contact"],
    "client+history+contact": ["client", "history", "contact"],
}
print("LOGISTIC REGRESSION ROC-AUC by feature group")
rows = []
for name, groups in sets.items():
    num, cat = cols(groups)
    feat = num + cat
    r = {"feature set": name}
    for i, (tr, te) in enumerate(folds, 1):
        p = make_pipe(num, cat)
        p.fit(train.iloc[tr][feat], ytr[tr])
        sc = p.predict_proba(train.iloc[te][feat])[:, 1]
        r[f"fold{i}"] = roc_auc_score(ytr[te], sc)
    p = make_pipe(num, cat)
    p.fit(train[feat], ytr)
    sc = p.predict_proba(valid[feat])[:, 1]
    r["validation"] = roc_auc_score(yva, sc)
    rows.append(r)
print(pd.DataFrame(rows).set_index("feature set").round(3).to_string())