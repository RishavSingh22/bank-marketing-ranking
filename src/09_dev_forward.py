import warnings
warnings.filterwarnings("ignore")
import time
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from common import load, split_points, make_preprocessor, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
dev = df.iloc[:b].reset_index(drop=True)
# final test = df.iloc[b:] is never used here
y = dev["target"].astype(int).values


def cols(groups):
    num, cat = [], []
    for g in groups:
        n, c = GROUPS[g]
        num += list(n)
        cat += list(c)
    return num, cat


print("poutcome vs was_contacted_before (pdays != 999), dev rows")
print(pd.crosstab(dev["poutcome"], dev["was_contacted_before"]).to_string())
print()

folds = list(TimeSeriesSplit(n_splits=5).split(dev))
has_hist = (dev["poutcome"] != "nonexistent")
comp = []
for i, (tr, te) in enumerate(folds, 1):
    comp.append({
        "fold": i,
        "train_rows": len(tr),
        "test_rows": len(te),
        "test_months": dev["month"].iloc[te[0]] + "->" + dev["month"].iloc[te[-1]],
        "test_yes": round(y[te].mean(), 3),
        "test_buyers": int(y[te].sum()),
        "hist_share_train": round(has_hist.iloc[tr].mean(), 3),
        "hist_share_test": round(has_hist.iloc[te].mean(), 3),
    })
print("FOLD COMPOSITION")
print(pd.DataFrame(comp).set_index("fold").to_string())
print()

num_a, cat_a = cols(["client", "history", "contact"])
num_n, cat_n = cols(["client", "contact"])

specs = {
    "LR, no history": (lambda: LogisticRegression(max_iter=3000), num_n, cat_n),
    "LR, with history": (lambda: LogisticRegression(max_iter=3000), num_a, cat_a),
    "tree (depth 5)": (lambda: DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=50, random_state=0), num_a, cat_a),
    "KNN (k=100)": (lambda: KNeighborsClassifier(
        n_neighbors=100, n_jobs=-1), num_a, cat_a),
    "SVM (rbf)": (lambda: SVC(kernel="rbf", C=1.0), num_a, cat_a),
    "random forest": (lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, n_jobs=-1,
        random_state=0), num_a, cat_a),
}

rows = []
for name, (factory, num, cat) in specs.items():
    t0 = time.time()
    r = {"model": name}
    for i, (tr, te) in enumerate(folds, 1):
        pipe = Pipeline([("prep", make_preprocessor(num, cat)),
                         ("model", factory())])
        pipe.fit(dev.iloc[tr][num + cat], y[tr])
        X = dev.iloc[te][num + cat]
        if hasattr(pipe, "predict_proba"):
            sc = pipe.predict_proba(X)[:, 1]
        else:
            sc = pipe.decision_function(X)
        r[f"fold{i}"] = roc_auc_score(y[te], sc)
    rows.append(r)
    print("done:", name, f"({time.time() - t0:.0f}s)", flush=True)

print()
print("ROC-AUC by forward fold (0.5 = coin flip)")
print(pd.DataFrame(rows).set_index("model").round(3).to_string())