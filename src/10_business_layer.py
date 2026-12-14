import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load, split_points, make_preprocessor, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
dev = df.iloc[:b].reset_index(drop=True)
# final test = df.iloc[b:] is never used here

cut = len(dev) - len(dev) // 6
tr = dev.iloc[:cut]
te = dev.iloc[cut:].reset_index(drop=True)
ytr = tr["target"].astype(int).values
y = te["target"].astype(int).values
n = len(y)
rng = np.random.default_rng(0)

num, cat = [], []
for g in ["client", "history", "contact"]:
    nn, cc = GROUPS[g]
    num += list(nn)
    cat += list(cc)
feat = num + cat

pipe = Pipeline([("prep", make_preprocessor(num, cat)),
                 ("model", LogisticRegression(max_iter=3000))])
pipe.fit(tr[feat], ytr)
p = pipe.predict_proba(te[feat])[:, 1]
s = p + rng.normal(0, 1e-9, n)
order = np.argsort(-s)
has_hist = (te["poutcome"] != "nonexistent").values

print(f"train rows {len(tr)} (yes {ytr.mean():.3f}) | "
      f"evaluation rows {n} (yes {y.mean():.3f}, buyers {y.sum()})")
print(f"average predicted probability {p.mean():.3f} vs real yes rate {y.mean():.3f}")
print(f"AUC {roc_auc_score(y, p):.3f}")
print()

grp = np.empty(n, dtype=int)
grp[order] = np.arange(n) * 10 // n
t = pd.DataFrame({"grp": grp, "y": y, "p": p, "hist": has_hist.astype(int)})
dec = t.groupby("grp").agg(rows=("y", "size"), actual_yes=("y", "mean"),
                           avg_pred=("p", "mean"), history_share=("hist", "mean"))
dec.index = [f"tenth {i + 1}" + (" (top)" if i == 0 else "") for i in dec.index]
print("DECILES (tenth 1 = customers the model ranks highest)")
print(dec.round(3).to_string())
print()

print("CAPTURE: share of all buyers found in the top X% of the ranking")
for f in [0.1, 0.2, 0.3, 0.5]:
    k = int(f * n)
    hits = y[order[:k]].sum()
    print(f"  top {int(f * 100):2d}%: captures {hits / y.sum():.3f} "
          f"(random would be {f:.3f}) | precision {hits / k:.3f} "
          f"vs overall {y.mean():.3f}")
print()

boot_auc, boot_cap = [], []
k = int(0.2 * n)
for _ in range(1000):
    idx = rng.integers(0, n, n)
    yb = y[idx]
    if yb.sum() == 0 or yb.sum() == n:
        continue
    boot_auc.append(roc_auc_score(yb, p[idx]))
    top = np.argsort(-s[idx])[:k]
    boot_cap.append(yb[top].sum() / yb.sum())
print("BOOTSTRAP 95% interval (resampling evaluation rows only;")
print("  it does not cover drift or variation from the model fit)")
print(f"  AUC             {np.percentile(boot_auc, 2.5):.3f} to {np.percentile(boot_auc, 97.5):.3f}")
print(f"  top-20% capture {np.percentile(boot_cap, 2.5):.3f} to {np.percentile(boot_cap, 97.5):.3f}")
print()

print("AUC split by whether the customer has an earlier-campaign outcome")
for name, m in [("with history", has_hist), ("no history", ~has_hist)]:
    if m.sum() > 0 and 0 < y[m].sum() < m.sum():
        print(f"  {name:13s} rows {m.sum():5d} | yes rate {y[m].mean():.3f} | "
              f"AUC {roc_auc_score(y[m], p[m]):.3f}")
print()


def mask_top(frac):
    m = np.zeros(n, dtype=bool)
    m[order[:int(frac * n)]] = True
    return m


print("COST/BENEFIT (illustrative ratios, NOT real bank figures)")
print("  profit = buyers_called * ratio - calls_made; one call costs 1 unit")
rows = []
for ratio in [5, 10, 20]:
    policies = {
        "call everyone": np.ones(n, dtype=bool),
        "model top 20%": mask_top(0.2),
        "model top 50%": mask_top(0.5),
        f"model score >= {1 / ratio:.2f}": p >= 1 / ratio,
    }
    all_profit = y.sum() * ratio - n
    rows.append({"ratio": ratio, "policy": "random 20% (expected)",
                 "calls_per_1000": 200.0,
                 "buyers_reached": 0.2,
                 "profit_per_1000": 0.2 * all_profit / n * 1000})
    for name, m in policies.items():
        profit = y[m].sum() * ratio - m.sum()
        rows.append({"ratio": ratio, "policy": name,
                     "calls_per_1000": m.sum() / n * 1000,
                     "buyers_reached": y[m].sum() / y.sum(),
                     "profit_per_1000": profit / n * 1000})
print(pd.DataFrame(rows).round(2).to_string(index=False))