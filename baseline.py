# Lattice Shield - Step 1: simple baseline (each transaction looked at alone, no graph)
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

path = sys.argv[1] if len(sys.argv) > 1 else "HI-Small_Trans.csv"
df = pd.read_csv(path)
df.columns = ["ts","from_bank","from_acc","to_bank","to_acc","amt_recv","cur_recv","amt_paid","cur_paid","fmt","y"]
df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
df = df.sort_values("ts").reset_index(drop=True)

# features using only this one transaction
X = pd.DataFrame({
    "log_amt": np.log1p(df.amt_paid),
    "hour": df.ts.dt.hour,
    "fmt": df.fmt.astype("category").cat.codes,
    "cur_recv": df.cur_recv.astype("category").cat.codes,
    "cur_paid": df.cur_paid.astype("category").cat.codes,
    "cross_currency": (df.cur_recv != df.cur_paid).astype(int),
    "same_bank": (df.from_bank == df.to_bank).astype(int),
    "self_transfer": (df.from_acc == df.to_acc).astype(int),
})
y = df.y.values

# time-based split: 60% train / 20% val / 20% test (never random for fraud!)
n = len(df); a, b = int(n*.6), int(n*.8)
Xtr, ytr, Xva, yva, Xte, yte = X[:a], y[:a], X[a:b], y[a:b], X[b:], y[b:]

m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
        categorical_features=["fmt","cur_recv","cur_paid"], class_weight="balanced", random_state=0)
m.fit(Xtr, ytr)

pv, pt = m.predict_proba(Xva)[:,1], m.predict_proba(Xte)[:,1]
p, r, t = precision_recall_curve(yva, pv)
f1 = 2*p*r/(p+r+1e-9); th = t[np.argmax(f1[:-1])]   # threshold picked on val
pred = pt >= th
tp = int(((pred==1)&(yte==1)).sum()); fp = int(((pred==1)&(yte==0)).sum()); fn = int(((pred==0)&(yte==1)).sum())
print("test rows:", len(yte), "| laundering in test:", int(yte.sum()))
print("PR-AUC (average precision):", round(average_precision_score(yte, pt), 4))
print("precision:", round(tp/max(tp+fp,1),4), "| recall:", round(tp/max(tp+fn,1),4), "| alerts raised:", tp+fp)
