import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from common import load, split_points, GROUPS

df, _ = load()
df = df.reset_index(drop=True)
a, b = split_points(len(df))
test = df.iloc[b:].reset_index(drop=True)
y = test["target"].astype(int).values

root = Path(__file__).resolve().parent.parent
model = joblib.load(root / "models" / "final_lr.joblib")

feat = []
for g in ["client", "history", "contact"]:
    nn, cc = GROUPS[g]
    feat += list(nn) + list(cc)

prep = model.named_steps["prep"]
clf = model.named_steps["model"]
names = prep.get_feature_names_out()
coef = pd.DataFrame({"feature": names, "coefficient": clf.coef_[0]})
coef["odds_multiplier"] = np.exp(coef["coefficient"])
coef = coef.sort_values("coefficient", ascending=False).reset_index(drop=True)

print(f"model has {len(coef)} input columns after encoding")
print()
print("COEFFICIENTS pushing the score UP (top 12)")
print(coef.head(12).round(3).to_string(index=False))
print()
print("COEFFICIENTS pushing the score DOWN (bottom 12)")
print(coef.tail(12).iloc[::-1].round(3).to_string(index=False))
print()

r = permutation_importance(model, test[feat], y, scoring="roc_auc",
                           n_repeats=10, random_state=0)
imp = pd.DataFrame({"feature": feat,
                    "auc_drop": r.importances_mean,
                    "std": r.importances_std})
imp = imp.sort_values("auc_drop", ascending=False).reset_index(drop=True)
print("PERMUTATION IMPORTANCE on the test block")
print("(AUC drop when one feature is shuffled; bigger = model leans on it more)")
print(imp.round(4).to_string(index=False))

coef.round(4).to_csv(root / "outputs" / "coefficients.csv", index=False)
imp.round(4).to_csv(root / "outputs" / "permutation_importance.csv", index=False)
print()
print("saved coefficients.csv and permutation_importance.csv in outputs")