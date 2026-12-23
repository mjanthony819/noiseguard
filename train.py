import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from labels import CLASSES

d = np.load("out/dataset.npz", allow_pickle=True)
X, y, folds = d["X"], d["y"], d["folds"]
K = len(CLASSES)

def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)+1e-8
    return (Xtr-mu)/sd, (Xte-mu)/sd, mu, sd

def train_mlp(Xtr, ytr, hidden=64, epochs=260, lr=3e-3, seed=0, l2=1e-4):
    rng = np.random.default_rng(seed)
    n, f = Xtr.shape
    cnt = np.bincount(ytr, minlength=K).astype(float)
    cw = (cnt.sum()/(K*cnt))[ytr]
    W1 = rng.normal(0, np.sqrt(2/f), (f, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2/hidden), (hidden, K)); b2 = np.zeros(K)
    params = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs+1):
        h = np.maximum(0, Xtr@W1+b1)
        z = h@W2+b2
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p.copy(); g[np.arange(n), ytr] -= 1; g *= (cw/float(n))[:, None]
        gW2 = h.T@g + l2*W2; gb2 = g.sum(0)
        gh = (g@W2.T)*(h > 0)
        gW1 = Xtr.T@gh + l2*W1; gb1 = gh.sum(0)
        for i, gr in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = b1m*m[i]+(1-b1m)*gr; v[i] = b2m*v[i]+(1-b2m)*gr*gr
            params[i] -= lr*(m[i]/(1-b1m**t))/(np.sqrt(v[i]/(1-b2m**t))+eps)
        W1, b1, W2, b2 = params
    return params

def predict(params, X):
    W1, b1, W2, b2 = params
    z = np.maximum(0, X@W1+b1)@W2+b2
    z -= z.max(1, keepdims=True); p = np.exp(z); return p/p.sum(1, keepdims=True)

res, oof = [], np.zeros((len(y), K))
for f in range(1, 6):
    tr, te = folds != f, folds == f
    Xtr, Xte, mu, sd = standardize(X[tr], X[te])
    params = train_mlp(Xtr, y[tr])
    p = predict(params, Xte); oof[te] = p
    acc = (p.argmax(1) == y[te]).mean()
    res.append(acc); print(f"fold {f}: n={te.sum()} acc={acc:.4f}", flush=True)

pred = oof.argmax(1)
overall = (pred == y).mean()
recall = {CLASSES[k]: round(float(((pred == k) & (y == k)).sum()/max(1, (y == k).sum())), 4) for k in range(K)}
cm = np.zeros((K, K), int)
for t, p_ in zip(y, pred): cm[t, p_] += 1
metrics = {"classes": CLASSES, "per_fold_accuracy": [round(a, 4) for a in res],
           "mean_fold_accuracy": round(float(np.mean(res)), 4),
           "pooled_out_of_fold_accuracy": round(float(overall), 4),
           "per_class_recall": recall,
           "confusion": cm.tolist(),
           "n": int(len(y)),
           "note": "5-fold cross-validation using the ESC-50 official folds; every number is out-of-fold."}
json.dump(metrics, open("out/metrics.json", "w"), indent=2)
print(json.dumps({k: metrics[k] for k in ["mean_fold_accuracy", "pooled_out_of_fold_accuracy", "per_class_recall"]}, indent=2))
