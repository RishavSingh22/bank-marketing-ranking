import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

df = pd.read_csv("data/raw/bank-additional-full.csv", sep=";")

print("SHAPE:", df.shape, "(expected 41188 rows, 21 columns)")
print()
print("COLUMNS AND TYPES")
print(df.dtypes.to_string())
print()
print("TARGET (y)")
print(df["y"].value_counts().to_string())
print("share yes:", round((df["y"] == "yes").mean(), 4))
print("accuracy of always answering 'no':", round((df["y"] == "no").mean(), 4))
print()
print("MISSING VALUES (real NaN):", int(df.isna().sum().sum()))
print()
print("'unknown' COUNTS PER TEXT COLUMN")
for c in df.select_dtypes(exclude="number").columns:
    n = int((df[c] == "unknown").sum())
    if n:
        print(" ", c, n)
print()
print("DUPLICATE ROWS:", int(df.duplicated().sum()))
print()
print("pdays == 999 (never contacted before) share:", round((df["pdays"] == 999).mean(), 4))
print()
print("DURATION (seconds) summary")
print(df["duration"].describe().round(1).to_string())
print("mean duration when y=no / y=yes:")
print(df.groupby("y")["duration"].mean().round(1).to_string())
print("rows with duration == 0:", int((df["duration"] == 0).sum()))
print()
print("ROW ORDER CHECK: 10 equal blocks down the file")
df["block"] = pd.qcut(np.arange(len(df)), 10, labels=False)
blk = df.groupby("block").agg(
    rows=("y", "size"),
    yes_rate=("y", lambda s: round((s == "yes").mean(), 3)),
    euribor3m=("euribor3m", "mean"),
    emp_var_rate=("emp.var.rate", "mean"),
    nr_employed=("nr.employed", "mean"),
    first_month=("month", "first"),
    last_month=("month", "last"),
).round(2)
print(blk.to_string())
print()
print("MONTH RUNS (consecutive stretches of the same month)")
runs = []
prev = None
for i, m in enumerate(df["month"]):
    if m != prev:
        runs.append([m, i, i])
        prev = m
    else:
        runs[-1][2] = i
print("number of runs:", len(runs))
for m, a, b in runs[:40]:
    print(" ", m, "rows", a, "to", b, "(", b - a + 1, "rows )")