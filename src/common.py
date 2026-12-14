import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = "data/raw/bank-additional-full.csv"

ECON = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

# group name -> (numeric columns, categorical columns)
GROUPS = {
    "client": (["age"], ["job", "marital", "education", "default", "housing", "loan"]),
    "history": (["previous", "was_contacted_before"], ["poutcome"]),
    "contact": ([], ["contact"]),
    "timing": ([], ["month", "day_of_week"]),
    "economy": (ECON, []),
    "campaign": (["campaign"], []),
    "duration": (["duration"], []),
}


def load():
    df = pd.read_csv(RAW, sep=";")
    n_raw = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    df["target"] = (df["y"] == "yes").astype(int)
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    return df, n_raw - len(df)


def split_points(n):
    return int(n * 0.6), int(n * 0.8)


def columns_for(group_names):
    num, cat = [], []
    for g in group_names:
        n, c = GROUPS[g]
        num += [x for x in n if x not in num]
        cat += [x for x in c if x not in cat]
    return num, cat


def make_preprocessor(num_cols, cat_cols):
    parts = []
    if num_cols:
        parts.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    return ColumnTransformer(parts)


def top_share(y, score, frac=0.2):
    k = int(len(y) * frac)
    idx = np.argsort(-score)[:k]
    return float(y[idx].sum() / y.sum())