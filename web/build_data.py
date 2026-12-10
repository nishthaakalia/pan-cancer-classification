"""Builds web/data.js from the real data and the quickstart results (no numbers are typed by hand)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
X = pd.read_csv(ROOT / "data" / "data.csv", index_col=0)
X = X.loc[:, X.std() > 0]
y = pd.read_csv(ROOT / "data" / "labels.csv", index_col=0)["Class"].loc[X.index]
classes = sorted(y.unique())
out = {"quickstart": json.loads((ROOT / "quickstart" / "results" / "quickstart_results.json").read_text())}

# 2-D PCA map of all tumours (top 2,000 most variable genes, mean-centred)
top = X.var().nlargest(2000).index
M = X[top].to_numpy(float)
M -= M.mean(0)
U, S, Vt = np.linalg.svd(M, full_matrices=False)
pc = U[:, :2] * S[:2]
ev = (S ** 2 / (S ** 2).sum())[:2]
out["pca"] = {"classes": classes, "explained": [round(float(v), 4) for v in ev],
              "points": [[round(float(a), 2), round(float(b), 2), classes.index(c)] for (a, b), c in zip(pc, y)]}

# top marker genes per class: standardised difference of class mean vs all other tumours
markers = {}
for c in classes:
    m = y == c
    mu1, mu0 = X[m].mean(), X[~m].mean()
    sd = np.sqrt((X[m].var() + X[~m].var()) / 2).replace(0, np.nan)
    d = ((mu1 - mu0) / sd).dropna()
    top_g = d.abs().nlargest(10).index
    markers[c] = [{"gene": g, "effect": round(float(d[g]), 2), "means": [round(float(X[y == k][g].mean()), 3) for k in classes]} for g in top_g]
out["markers"] = {"classes": classes, "n": {c: int((y == c).sum()) for c in classes}, "by_class": markers}
(ROOT / "web" / "data.js").write_text("const DATA = " + json.dumps(out) + ";\n")
print("web/data.js:", (ROOT / "web" / "data.js").stat().st_size, "bytes")
