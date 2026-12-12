# Lattice Shield - Step 2: baseline + graph features (what happened around the accounts BEFORE each transaction)
# Only past data is used for every transaction, so there is no peeking into the future.
import sys, gc, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

path = sys.argv[1] if len(sys.argv) > 1 else "HI-Small_Trans.csv"
df = pd.read_csv(path)
df.columns = ["ts","from_bank","from_acc","to_bank","to_acc","amt_recv","cur_recv","amt_paid","cur_paid","fmt","y"]
df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
df = df.sort_values("ts", kind="stable").reset_index(drop=True)
n = len(df); idx = np.arange(n, dtype=np.int64)

# account ids (bank + account) as numbers
codes, _ = pd.factorize(pd.concat([df.from_bank.astype(str) + "_" + df.from_acc.astype(str),
                                   df.to_bank.astype(str) + "_" + df.to_acc.astype(str)], ignore_index=True))
f = codes[:n].astype(np.int64); t = codes[n:].astype(np.int64); del codes
amt_paid = df.amt_paid.values.astype(np.float64); amt_recv = df.amt_recv.values.astype(np.float64)

# ---------- baseline features (single transaction) ----------
base = pd.DataFrame({
    "log_amt": np.log1p(amt_paid), "hour": df.ts.dt.hour.values,
    "fmt": df.fmt.astype("category").cat.codes.values,
    "cur_recv": df.cur_recv.astype("category").cat.codes.values,
    "cur_paid": df.cur_paid.astype("category").cat.codes.values,
    "cross_currency": (df.cur_recv.values != df.cur_paid.values).astype(int),
    "same_bank": (df.from_bank.values == df.to_bank.values).astype(int),
    "self_transfer": (f == t).astype(int),
}).astype(np.float32)
y = df.y.values; tmin = (df.ts.astype("int64") // 60_000_000_000).values
del df; gc.collect()

# ---------- graph features (history only) ----------
M = int(max(f.max(), t.max())) + 1
pair = f * M + t
up, first_idx = np.unique(pair, return_index=True)            # first time each (sender -> receiver) pair appeared
new_pair = np.zeros(n, dtype=np.int32); new_pair[first_idx] = 1
g = {}
g["sender_prev_txns"] = pd.Series(idx).groupby(f).cumcount().values
g["sender_distinct_receivers"] = pd.Series(new_pair).groupby(f).cumsum().values     # fan-out so far
g["receiver_prev_in"] = pd.Series(idx).groupby(t).cumcount().values
g["receiver_distinct_senders"] = pd.Series(new_pair).groupby(t).cumsum().values     # fan-in so far
g["pair_repeat"] = pd.Series(idx).groupby(pair).cumcount().values
# money coming back: did the receiver already pay the sender before? (2-step cycle)
rpair = t * M + f
pos = np.searchsorted(up, rpair); pos[pos >= len(up)] = 0
found = up[pos] == rpair
g["reverse_seen_before"] = (found & (first_idx[pos] < idx)).astype(int)
# pass-through: money that came INTO the sender's account before vs money that left it
out_so_far = pd.Series(amt_paid).groupby(f).cumsum().values - amt_paid
o = np.argsort(t * n + idx, kind="stable"); key_in = (t * n + idx)[o]
cum_in = pd.Series(amt_recv[o]).groupby(t[o]).cumsum().values
q = f * n + idx; p2 = np.searchsorted(key_in, q, side="left")
has = p2 > 0; p2m = np.where(has, p2 - 1, 0)
in_so_far = np.where(has & (key_in[p2m] // n == f), cum_in[p2m], 0.0)
g["sender_out_so_far"] = np.log1p(out_so_far)
g["sender_in_so_far"] = np.log1p(in_so_far)
g["passthrough_ratio"] = g["sender_in_so_far"] - g["sender_out_so_far"]
prev = pd.Series(tmin).groupby(f).shift(1).values
g["mins_since_sender_last"] = np.where(np.isnan(prev), -1, tmin - prev)
g["receiver_is_new"] = (g["receiver_prev_in"] == 0).astype(int)
G = pd.DataFrame(g).astype(np.float32); del g; gc.collect()

a, b = int(n*.6), int(n*.8)   # time-based split 60/20/20

def run(X, name):
    cats = [c for c in ["fmt","cur_recv","cur_paid"] if c in X.columns]
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, categorical_features=cats,
                                       class_weight="balanced", random_state=0)
    m.fit(X.iloc[:a], y[:a])
    pv, pt = m.predict_proba(X.iloc[a:b])[:,1], m.predict_proba(X.iloc[b:])[:,1]
    p, r, th_ = precision_recall_curve(y[a:b], pv); f1 = 2*p*r/(p+r+1e-9); th = th_[np.argmax(f1[:-1])]
    pred, yt = pt >= th, y[b:]
    tp = int(((pred==1)&(yt==1)).sum()); fp = int(((pred==1)&(yt==0)).sum()); fn = int(((pred==0)&(yt==1)).sum())
    print(f"{name:18s} PR-AUC {average_precision_score(yt, pt):.4f} | precision {tp/max(tp+fp,1):.3f} | recall {tp/max(tp+fn,1):.3f} | alerts {tp+fp}", flush=True)
    return m

run(base, "baseline")
run(pd.concat([base, G], axis=1), "baseline + graph")
