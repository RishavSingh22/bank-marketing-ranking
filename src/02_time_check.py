import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

df = pd.read_csv("data/raw/bank-additional-full.csv", sep=";")

dup = df.duplicated(keep=False)
print("ROWS INVOLVED IN DUPLICATES:", int(dup.sum()))
print("their row positions:", list(np.flatnonzero(dup)))
print()

df["row"] = np.arange(len(df))
df["target"] = (df["y"] == "yes").astype(int)

mnum = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
mn = df["month"].map(mnum)
df["year"] = 2008 + (mn < mn.shift(1)).cumsum()

print("BY YEAR (rebuilt from the order of months)")
yr = df.groupby("year").agg(
    rows=("target", "size"),
    yes_rate=("target", "mean"),
    share_cellular=("contact", lambda s: (s == "cellular").mean()),
    avg_campaign=("campaign", "mean"),
    euribor_min=("euribor3m", "min"),
    euribor_max=("euribor3m", "max"),
).round(3)
print(yr.to_string())
print()

print("BY YEAR AND MONTH (in file order)")
bm = df.groupby(["year", "month"], sort=False).agg(
    rows=("target", "size"),
    yes_rate=("target", "mean"),
    euribor=("euribor3m", "mean"),
).round(3)
print(bm.to_string())
print()

print("TIME SPLITS: train = first part of the file, test = the rest")
for cut in (0.6, 0.7, 0.8):
    k = int(len(df) * cut)
    tr, te = df.iloc[:k], df.iloc[k:]
    lo, hi = tr["euribor3m"].min(), tr["euribor3m"].max()
    outside = ((te["euribor3m"] < lo) | (te["euribor3m"] > hi)).mean()
    first = te.iloc[0]
    print(
        f"cut {cut}: train {len(tr)} rows, yes {tr['target'].mean():.3f} | "
        f"test {len(te)} rows, yes {te['target'].mean():.3f}, "
        f"always-no accuracy {1 - te['target'].mean():.3f}"
    )
    print(f"   test starts at row {k} ({int(first['year'])}-{first['month']})")
    print(
        f"   euribor train {lo:.2f} to {hi:.2f}, test {te['euribor3m'].min():.2f} "
        f"to {te['euribor3m'].max():.2f}, share of test rows outside train range: {outside:.3f}"
    )
print()

print("HOUSING AND LOAN UNKNOWN ON THE SAME ROWS:",
      bool(((df["housing"] == "unknown") == (df["loan"] == "unknown")).all()))
print()
print("DEFAULT VALUES")
print(df["default"].value_counts().to_string())
print()

print("YES RATE BY NUMBER OF CONTACTS IN THIS CAMPAIGN (6 means 6 or more)")
c = df["campaign"].clip(upper=6)
print(df.groupby(c).agg(rows=("target", "size"), yes_rate=("target", "mean")).round(3).to_string())