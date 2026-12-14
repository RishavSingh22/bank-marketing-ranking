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
seen = valid["month"].isin(set(train["month"].unique())).values


def cols(groups):
    num, cat = [], []
    for g in groups:
        n, c = GROUPS[g]
        num += list(n)
        cat += list(c)
    return num, cat


base_num, base_cat = cols(["client", "history", "contact"])

for name, extra in {"A": [], "A + month": ["month"]}.items():
    cat = base_cat + extra
    pipe = Pipeline([("prep", make_preprocessor(base_num, cat)),
                     ("model", LogisticRegression(max_iter=3000))])
    pipe.fit(train[base_num + cat], ytr)
    score = pipe.predict_proba(valid[base_num + cat])[:, 1]
    print(name)
    print(f"  all validation rows           AUC {roc_auc_score(yva, score):.3f}")
    print(f"  seen-month rows only ({seen.sum()})   AUC {roc_auc_score(yva[seen], score[seen]):.3f}")
    print(f"  unseen-month rows only ({(~seen).sum()}) AUC {roc_auc_score(yva[~seen], score[~seen]):.3f}")
    print(f"  average score: seen {score[seen].mean():.3f} | unseen {score[~seen].mean():.3f}")