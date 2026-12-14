import time
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from common import load, split_points, make_preprocessor, GROUPS

df, n_dropped = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
train = df.iloc[:a]
valid = df.iloc[a:b]
# final test = df.iloc[b:] is never used in this script

ytr = train["target"].astype(int).values
yva = valid["target"].astype(int).values
rng = np.random.default_rng(0)


def cols(groups):
    num, cat = [], []
    for g in groups:
        n, c = GROUPS[g]
        num += list(n)
        cat += list(c)
    return num, cat


def make_models():
    return {
        "logistic regression": LogisticRegression(max_iter=3000),
        "decision tree (depth 5)": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=50, random_state=0),
        "KNN (k=100)": KNeighborsClassifier(n_neighbors=100, n_jobs=-1),
        "SVM (rbf)": SVC(kernel="rbf", C=1.0),
        "random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0),
    }


def top20(y, score):
    s = score + rng.normal(0, 1e-9, len(score))  # break ties randomly
    k = int(0.2 * len(y))
    idx = np.argsort(-s)[:k]
    hits = y[idx].sum()
    return hits / y.sum(), hits / k


feature_sets = {
    "A: client+history+contact": ["client", "history", "contact"],
    "B: A + month,weekday": ["client", "history", "contact", "timing"],
}

print(f"train {len(train)} rows (yes {ytr.mean():.3f}) | "
      f"validation {len(valid)} rows (yes {yva.mean():.3f})")
print("random pick: ROC-AUC 0.5, PR-AUC", round(yva.mean(), 3),
      "| captures 0.200 | precision in top 20% =", round(yva.mean(), 3))
print("SVM has no probabilities here, so avg_prob is blank for it.\n")

for fs_name, groups in feature_sets.items():
    num, cat = cols(groups)
    rows = []
    for name, model in make_models().items():
        t0 = time.time()
        pipe = Pipeline([("prep", make_preprocessor(num, cat)),
                         ("model", model)])
        pipe.fit(train[num + cat], ytr)
        X = valid[num + cat]
        if hasattr(pipe, "predict_proba"):
            score = pipe.predict_proba(X)[:, 1]
            avg_prob = score.mean()
        else:
            score = pipe.decision_function(X)
            avg_prob = np.nan
        cap, prec = top20(yva, score)
        rows.append({
            "model": name,
            "ROC_AUC": roc_auc_score(yva, score),
            "PR_AUC": average_precision_score(yva, score),
            "captures_top20": cap,
            "precision_top20": prec,
            "avg_prob": avg_prob,
            "seconds": time.time() - t0,
        })
        print("done:", fs_name, "|", name, flush=True)
    print("\n" + fs_name)
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())
    print()