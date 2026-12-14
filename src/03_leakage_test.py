import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from common import columns_for, load, make_preprocessor, split_points, top_share

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

df, n_dropped = load()
a, b = split_points(len(df))
dev = df.iloc[:b].copy()  # rows from b onward are the locked final test set: never used here
train = dev.iloc[:a]
valid = dev.iloc[a:]

print("duplicates dropped:", n_dropped, "| rows kept:", len(df))
print(f"dev-train:  {len(train)} rows, yes rate {train['target'].mean():.3f}")
print(f"validation: {len(valid)} rows, yes rate {valid['target'].mean():.3f}")
print(f"final test: {len(df) - b} rows (LOCKED, not looked at)")
print()
print("Validation baselines:")
print(f"  always-no accuracy: {1 - valid['target'].mean():.3f}")
print(f"  random ROC-AUC 0.5, random PR-AUC = yes rate = {valid['target'].mean():.3f}")
print("  random pick of 20% of customers captures 20% of the yes customers")
print()

RUNS = [
    ("1 client only", ["client"]),
    ("2 +history", ["client", "history"]),
    ("3 +contact type", ["client", "history", "contact"]),
    ("4 =3 +month,weekday", ["client", "history", "contact", "timing"]),
    ("5 =3 +economy", ["client", "history", "contact", "economy"]),
    ("6 =3 +campaign", ["client", "history", "contact", "campaign"]),
    ("7 =3 +duration LEAK", ["client", "history", "contact", "duration"]),
    ("8 everything", ["client", "history", "contact", "timing", "economy", "campaign", "duration"]),
]

yv = valid["target"].to_numpy()
cv = StratifiedKFold(5, shuffle=True, random_state=0)
out = []
for name, groups in RUNS:
    num, cat = columns_for(groups)
    cols = num + cat
    pipe = Pipeline([
        ("prep", make_preprocessor(num, cat)),
        ("model", LogisticRegression(max_iter=3000)),
    ])
    pipe.fit(train[cols], train["target"])
    p = pipe.predict_proba(valid[cols])[:, 1]
    rand_auc = cross_val_score(pipe, dev[cols], dev["target"], cv=cv, scoring="roc_auc").mean()
    out.append({
        "run": name,
        "time_AUC": roc_auc_score(yv, p),
        "time_PR_AUC": average_precision_score(yv, p),
        "top20_captures": top_share(yv, p, 0.2),
        "avg_pred_prob": p.mean(),
        "random_split_AUC": rand_auc,
    })

res = pd.DataFrame(out).set_index("run").round(3)
print("Logistic regression, trained on dev-train, scored on validation")
print("time_* columns = honest (future) validation. random_split_AUC = shuffled 5-fold on all dev rows.")
print("avg_pred_prob should be near the validation yes rate if the model's probabilities are right.")
print()
print(res.to_string())