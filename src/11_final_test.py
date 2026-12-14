import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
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
dev = df.iloc[:b].reset_index(drop=True)
test = df.iloc[b:].reset_index(drop=True)
ydev = dev["target"].astype(int).values
y = test["target"].astype(int).values
n = len(y)
rng = np.random.default_rng(0)

root = Path(__file__).resolve().parent.parent
(root / "models").mkdir(exist_ok=True)
(root / "outputs").mkdir(exist_ok=True)


def cols(groups):
    num, cat = [], []
    for g in groups:
        nn, cc = GROUPS[g]
        num += list(nn)
        cat += list(cc)
    return num, cat


num, cat = cols(["client", "history", "contact"])
feat = num + cat
has_hist = (test["poutcome"] != "nonexistent").values

print("FINAL TEST (locked block, scored once)")
print(f"development rows {len(dev)} (yes {ydev.mean():.3f}) | "
      f"test rows {n} (yes {y.mean():.3f}, buyers {y.sum()})")
print(f"always-no accuracy on test: {1 - y.mean():.3f}")
print(f"test rows with an earlier-campaign outcome: {has_hist.mean():.3f} "
      f"(dev: {(dev['poutcome'] != 'nonexistent').mean():.3f})")
print()


def top_capture(score, frac=0.2):
    s = score + rng.normal(0, 1e-9, len(score))
    k = int(frac * len(score))
    idx = np.argsort(-s)[:k]
    hits = y[idx].sum()
    return hits / y.sum(), hits / k


def make_models():
    return {
        "logistic regression": LogisticRegression(max_iter=3000),
        "decision tree (depth 5)": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=50, random_state=0),
        "KNN (k=100)": KNeighborsClassifier(n_neighbors=100, n_jobs=-1),
        "SVM (rbf)": SVC(kernel="rbf", C=1.0),
        "random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=0),
    }


scores = {}
rows = []
primary = None
for name, model in make_models().items():
    t0 = time.time()
    pipe = Pipeline([("prep", make_preprocessor(num, cat)), ("model", model)])
    pipe.fit(dev[feat], ydev)
    if hasattr(pipe, "predict_proba"):
        sc = pipe.predict_proba(test[feat])[:, 1]
        avg = sc.mean()
    else:
        sc = pipe.decision_function(test[feat])
        avg = np.nan
    scores[name] = sc
    if name == "logistic regression":
        primary = pipe
    cap, prec = top_capture(sc)
    rows.append({"model": name,
                 "ROC_AUC": roc_auc_score(y, sc),
                 "PR_AUC": average_precision_score(y, sc),
                 "captures_top20": cap,
                 "precision_top20": prec,
                 "avg_prob": avg})
    print("done:", name, f"({time.time() - t0:.0f}s)", flush=True)

res = pd.DataFrame(rows).set_index("model").round(3)
print()
print("MODELS ON THE LOCKED TEST BLOCK")
print(res.to_string())
print(f"random pick: ROC-AUC 0.5, PR-AUC {y.mean():.3f} | captures 0.200 | "
      f"precision {y.mean():.3f}")
print()

# diagnostics, not candidates for replacing the primary model
rule = test["poutcome"].map(
    {"success": 2, "nonexistent": 1, "failure": 0}).astype(float).values
numL, catL = cols(["client", "history", "contact", "duration"])
leak = Pipeline([("prep", make_preprocessor(numL, catL)),
                 ("model", LogisticRegression(max_iter=3000))])
leak.fit(dev[numL + catL], ydev)
leak_sc = leak.predict_proba(test[numL + catL])[:, 1]
drows = []
for name, sc in [("rule: success > none > failure", rule),
                 ("LEAK benchmark: LR + duration", leak_sc)]:
    cap, prec = top_capture(sc)
    drows.append({"diagnostic": name,
                  "ROC_AUC": roc_auc_score(y, sc),
                  "PR_AUC": average_precision_score(y, sc),
                  "captures_top20": cap,
                  "precision_top20": prec})
print("DIAGNOSTICS (not candidates; the primary model stays logistic regression)")
print(pd.DataFrame(drows).set_index("diagnostic").round(3).to_string())
print()

# paired bootstrap on test rows
names = list(scores)
B = 500
auc_b = {k: [] for k in names}
cap_b = []
k20 = int(0.2 * n)
s_lr = scores["logistic regression"] + rng.normal(0, 1e-9, n)
for _ in range(B):
    idx = rng.integers(0, n, n)
    yb = y[idx]
    for nm in names:
        auc_b[nm].append(roc_auc_score(yb, scores[nm][idx]))
    top = np.argsort(-s_lr[idx])[:k20]
    cap_b.append(yb[top].sum() / yb.sum())
lo, hi = np.percentile(auc_b["logistic regression"], [2.5, 97.5])
print("BOOTSTRAP on test rows (500 resamples; covers row sampling only,")
print("  not drift or model-fit variation)")
print(f"  logistic regression AUC 95% interval: {lo:.3f} to {hi:.3f}")
lo, hi = np.percentile(cap_b, [2.5, 97.5])
print(f"  logistic regression top-20% capture: {lo:.3f} to {hi:.3f}")
print("  AUC(logistic regression) minus AUC(other), 95% interval:")
for nm in names[1:]:
    d = np.array(auc_b["logistic regression"]) - np.array(auc_b[nm])
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"    vs {nm:24s} {lo:+.3f} to {hi:+.3f}")
print()

# primary model detail
p = scores["logistic regression"]
order = np.argsort(-(p + rng.normal(0, 1e-9, n)))
print("PRIMARY MODEL (logistic regression) DETAIL")
print(f"average predicted probability {p.mean():.3f} vs real yes rate {y.mean():.3f}")
print()
grp = np.empty(n, dtype=int)
grp[order] = np.arange(n) * 10 // n
t = pd.DataFrame({"grp": grp, "y": y, "p": p, "hist": has_hist.astype(int)})
dec = t.groupby("grp").agg(rows=("y", "size"), actual_yes=("y", "mean"),
                           avg_pred=("p", "mean"), history_share=("hist", "mean"))
dec.index = [f"tenth {i + 1}" for i in dec.index]
print("DECILES (tenth 1 = ranked highest)")
print(dec.round(3).to_string())
print()
pt = pd.DataFrame({"poutcome": test["poutcome"].values, "y": y, "p": p}).groupby(
    "poutcome").agg(rows=("y", "size"), actual_yes=("y", "mean"),
                    avg_pred=("p", "mean"))
pt["share"] = pt["rows"] / n
print("BY EARLIER-CAMPAIGN OUTCOME (test block)")
print(pt.round(3).to_string())
print()
print("CAPTURE")
for f in [0.1, 0.2, 0.3, 0.5]:
    kk = int(f * n)
    hits = y[order[:kk]].sum()
    print(f"  top {int(f * 100):2d}%: captures {hits / y.sum():.3f} "
          f"(random {f:.3f}) | precision {hits / kk:.3f} vs overall {y.mean():.3f}")
print()
print("AUC by group")
for name, m in [("with history", has_hist), ("no history", ~has_hist)]:
    if m.sum() > 0 and 0 < y[m].sum() < m.sum():
        print(f"  {name:13s} rows {m.sum():5d} | yes rate {y[m].mean():.3f} | "
              f"AUC {roc_auc_score(y[m], p[m]):.3f}")
print()

mask = np.zeros(n, dtype=bool)
print("COST/BENEFIT (illustrative ratios, NOT real bank figures)")
print("  profit = buyers_called * ratio - calls_made; one call costs 1 unit")
crow = []
for ratio in [5, 10, 20]:
    def top_mask(frac):
        m = np.zeros(n, dtype=bool)
        m[order[:int(frac * n)]] = True
        return m
    policies = {
        "call everyone": np.ones(n, dtype=bool),
        "model top 20%": top_mask(0.2),
        "model top 50%": top_mask(0.5),
        f"model score >= {1 / ratio:.2f}": p >= 1 / ratio,
    }
    everyone = y.sum() * ratio - n
    crow.append({"ratio": ratio, "policy": "random 20% (expected)",
                 "calls_per_1000": 200.0, "buyers_reached": 0.2,
                 "profit_per_1000": 0.2 * everyone / n * 1000})
    for name, m in policies.items():
        crow.append({"ratio": ratio, "policy": name,
                     "calls_per_1000": m.sum() / n * 1000,
                     "buyers_reached": y[m].sum() / y.sum(),
                     "profit_per_1000": (y[m].sum() * ratio - m.sum()) / n * 1000})
cost = pd.DataFrame(crow).round(2)
print(cost.to_string(index=False))
print()

joblib.dump(primary, root / "models" / "final_lr.joblib")
res.to_csv(root / "outputs" / "test_models.csv")
dec.round(4).to_csv(root / "outputs" / "test_deciles.csv")
pt.round(4).to_csv(root / "outputs" / "test_by_poutcome.csv")
cost.to_csv(root / "outputs" / "test_cost_benefit.csv", index=False)
print("saved: models\\final_lr.joblib and four CSV files in outputs\\")