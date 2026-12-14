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
from sklearn.metrics import roc_auc_score, average_precision_score

from common import load, split_points, make_preprocessor, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
train = df.iloc[:a]
valid = df.iloc[a:b]
# final test = df.iloc[b:] is never used in this script

ytr = train["target"].astype(int).values
yva = valid["target"].astype(int).values
rng = np.random.default_rng(0)

num, cat = [], []
for g in ["client", "history", "contact"]:
    n, c = GROUPS[g]
    num += list(n)
    cat += list(c)
feat = num + cat

grids = {
    "logistic regression": [
        (f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=3000))
        for c in [0.01, 0.1, 1, 10]],
    "decision tree": [
        (f"depth={d}, leaf={l}", lambda d=d, l=l: DecisionTreeClassifier(
            max_depth=d, min_samples_leaf=l, random_state=0))
        for d in [2, 3, 4, 6] for l in [50, 200]],
    "KNN": [
        (f"k={k}", lambda k=k: KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
        for k in [50, 100, 200, 400]],
    "SVM (rbf)": [
        (f"C={c}", lambda c=c: SVC(kernel="rbf", C=c))
        for c in [0.1, 1.0]],
    "random forest": [
        (f"leaf={l}", lambda l=l: RandomForestClassifier(
            n_estimators=200, min_samples_leaf=l, n_jobs=-1, random_state=0))
        for l in [20, 50, 200]],
}


def make_pipe(model):
    return Pipeline([("prep", make_preprocessor(num, cat)), ("model", model)])


def get_score(pipe, X):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def top20(y, score):
    s = score + rng.normal(0, 1e-9, len(score))
    k = int(0.2 * len(y))
    idx = np.argsort(-s)[:k]
    hits = y[idx].sum()
    return hits / y.sum(), hits / k


tscv = TimeSeriesSplit(n_splits=4)
folds = list(tscv.split(train))
print("forward-in-time folds inside the training block:")
for i, (tr, te) in enumerate(folds, 1):
    print(f"  fold {i}: train rows {len(tr)} -> test rows {len(te)} "
          f"(test buyers {ytr[te].sum()})")
print()

best = {}
for model_name, options in grids.items():
    print("TUNING", model_name, flush=True)
    results = []
    for label, factory in options:
        t0 = time.time()
        aucs = []
        for tr, te in folds:
            pipe = make_pipe(factory())
            pipe.fit(train.iloc[tr][feat], ytr[tr])
            sc = get_score(pipe, train.iloc[te][feat])
            aucs.append(roc_auc_score(ytr[te], sc))
        results.append((label, factory, float(np.mean(aucs)), float(np.std(aucs))))
        print(f"  {label:22s} mean AUC {np.mean(aucs):.3f}  "
              f"std {np.std(aucs):.3f}  folds "
              f"{[round(x, 3) for x in aucs]}  ({time.time() - t0:.0f}s)",
              flush=True)
    top = max(results, key=lambda r: r[2])
    best[model_name] = top
    print(f"  -> chosen: {top[0]} (mean AUC {top[2]:.3f})")
    print()

print("VALIDATION, each model with its chosen setting, refit on the whole training block")
rows = []
for model_name, (label, factory, cv_auc, cv_std) in best.items():
    pipe = make_pipe(factory())
    pipe.fit(train[feat], ytr)
    sc = get_score(pipe, valid[feat])
    cap, prec = top20(yva, sc)
    rows.append({
        "model": model_name,
        "chosen": label,
        "cv_AUC": cv_auc,
        "val_ROC_AUC": roc_auc_score(yva, sc),
        "val_PR_AUC": average_precision_score(yva, sc),
        "captures_top20": cap,
        "precision_top20": prec,
        "avg_prob": sc.mean() if hasattr(pipe, "predict_proba") else np.nan,
    })
    print("done:", model_name, flush=True)
print()
print(pd.DataFrame(rows).set_index("model").round(3).to_string())
print()
print("random pick: ROC-AUC 0.5, PR-AUC", round(yva.mean(), 3),
      "| captures 0.200 | precision in top 20% =", round(yva.mean(), 3))