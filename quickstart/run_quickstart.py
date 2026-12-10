"""Pan-Cancer quickstart: a short, reproducible pipeline on the real UCI TCGA RNA-Seq data.

It reproduces the *ideas* of the full study (code/ and paper/) in a few minutes:

  1. Baseline      - 5-fold cross-validated tumour-type classifier (ANOVA gene selection + logistic regression).
  2. Leakage audit - gene selection fitted on ALL samples ("leaky") versus inside each training fold ("in-fold"),
                     with real labels and with permuted labels.
  3. Calibration   - expected calibration error (ECE) of the predicted probabilities.
  4. Conformal     - split-conformal prediction sets: empirical coverage at 90 / 95 / 99 % nominal.
  5. Data efficiency - macro-F1 as a function of training tumours per class.

Outputs: results/quickstart_results.json and PNG figures in figures/.
Run:  python run_quickstart.py            (about 2-4 minutes on 8 CPU cores)
      python run_quickstart.py --quick    (smoke test, about 30 seconds)

Numbers from this script are produced by THIS script on the data in ../data/. The full study (code/run_all.py)
uses a larger set of models, repeats and statistics, so values can differ slightly.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
warnings.filterwarnings("ignore")  # constant-gene warnings inside CV folds are harmless
SEED = 42
K_GENES = 100  # number of genes kept by the ANOVA filter


def load():
    """Load expression matrix (801 x 20,531) and tumour labels (BRCA, COAD, KIRC, LUAD, PRAD)."""
    X = pd.read_csv(DATA / "data.csv", index_col=0)
    X = X.loc[:, X.std() > 0]  # drop genes that are constant across all tumours (they carry no signal)
    y = pd.read_csv(DATA / "labels.csv", index_col=0)["Class"].loc[X.index]
    classes = sorted(y.unique())
    return X.to_numpy(dtype=np.float32), y.map({c: i for i, c in enumerate(classes)}).to_numpy(), classes


def make_model(k=K_GENES):
    """Gene selection + scaling + logistic regression, all fitted on training data only."""
    return make_pipeline(
        SelectKBest(f_classif, k=k),
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0),
    )


def ece(proba, y, n_bins=10):
    """Expected calibration error with equal-width confidence bins."""
    conf, pred = proba.max(1), proba.argmax(1)
    err = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def cv_baseline(X, y, n_splits=5):
    """Out-of-fold probabilities, accuracy and macro-F1 with in-fold gene selection."""
    oof = np.zeros((len(y), len(np.unique(y))))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(X, y):
        oof[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])
    pred = oof.argmax(1)
    return oof, float((pred == y).mean()), float(f1_score(y, pred, average="macro"))


def leakage_audit(X, y, ks=(10, 100), permute=False, n_splits=5):
    """Accuracy when genes are chosen on all data (leaky) versus inside each training fold."""
    rng = np.random.RandomState(SEED)
    yy = rng.permutation(y) if permute else y
    out = {}
    for k in ks:
        # leaky: selector fitted on every sample, then cross-validated
        Xs = SelectKBest(f_classif, k=k).fit_transform(X, yy)
        leaky, infold = [], []
        for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(X, yy):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xs[tr], yy[tr])
            leaky.append((m.predict(Xs[te]) == yy[te]).mean())
            m = make_model(k).fit(X[tr], yy[tr])
            infold.append((m.predict(X[te]) == yy[te]).mean())
        out[str(k)] = {"leaky_acc": float(np.mean(leaky)), "infold_acc": float(np.mean(infold))}
    return out


def conformal_coverage(X, y, alphas=(0.10, 0.05, 0.01), n_repeats=5):
    """Split-conformal prediction with the softmax score 1 - p(true class)."""
    cover = {a: [] for a in alphas}
    size = {a: [] for a in alphas}
    for r in range(n_repeats):
        X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, stratify=y, random_state=SEED + r)
        X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED + r)
        model = make_model().fit(X_tr, y_tr)
        s_cal = 1 - model.predict_proba(X_cal)[np.arange(len(y_cal)), y_cal]
        p_te = model.predict_proba(X_te)
        for a in alphas:
            q = np.quantile(s_cal, min(1.0, np.ceil((len(s_cal) + 1) * (1 - a)) / len(s_cal)), method="higher")
            sets = (1 - p_te) <= q
            cover[a].append(sets[np.arange(len(y_te)), y_te].mean())
            size[a].append(sets.sum(1).mean())
    return {f"{int((1 - a) * 100)}": {"coverage": float(np.mean(cover[a])), "mean_set_size": float(np.mean(size[a]))}
            for a in alphas}


def data_efficiency(X, y, sizes=(2, 5, 10, 20, 40, 80), n_repeats=5):
    """Macro-F1 on a fixed held-out test set as the number of training tumours per class grows."""
    out = {}
    for n in sizes:
        scores = []
        for r in range(n_repeats):
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED + r)
            rng = np.random.RandomState(SEED + r)
            idx = np.concatenate([rng.choice(np.where(y_tr == c)[0], min(n, (y_tr == c).sum()), replace=False)
                                  for c in np.unique(y_tr)])
            m = make_model(min(K_GENES, X.shape[1])).fit(X_tr[idx], y_tr[idx])
            scores.append(f1_score(y_te, m.predict(X_te), average="macro"))
        out[str(n)] = {"macro_f1_mean": float(np.mean(scores)), "macro_f1_sd": float(np.std(scores))}
    return out


def make_figures(res, fig_dir):
    fig_dir.mkdir(exist_ok=True)
    # Data efficiency
    de = res["data_efficiency"]
    ns = [int(k) for k in de]
    plt.figure(figsize=(6, 4))
    plt.errorbar(ns, [de[str(n)]["macro_f1_mean"] for n in ns], yerr=[de[str(n)]["macro_f1_sd"] for n in ns],
                 marker="o", color="#3E6FD8", ecolor="#8FA8F0", capsize=3)
    plt.xscale("log"); plt.ylim(0.5, 1.01)
    plt.xlabel("training tumours per class"); plt.ylabel("macro-F1 (held-out test)")
    plt.title("Data efficiency (quickstart)"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(fig_dir / "quickstart_data_efficiency.png", dpi=150); plt.close()
    # Conformal coverage
    cf = res["conformal"]
    nom = [int(k) for k in cf]
    plt.figure(figsize=(6, 4))
    plt.plot([85, 100], [85, 100], "--", color="#8FA8F0", label="ideal")
    plt.plot(nom, [100 * cf[str(n)]["coverage"] for n in nom], "o-", color="#3E6FD8", label="empirical")
    plt.xlabel("nominal coverage (%)"); plt.ylabel("empirical coverage (%)")
    plt.title("Split-conformal coverage (quickstart)"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(fig_dir / "quickstart_conformal.png", dpi=150); plt.close()
    # Leakage audit
    la = res["leakage_permuted_labels"]
    ks = list(la)
    x = np.arange(len(ks))
    plt.figure(figsize=(6, 4))
    plt.bar(x - .18, [100 * la[k]["leaky_acc"] for k in ks], .36, color="#6495ED", label="leaky selection")
    plt.bar(x + .18, [100 * la[k]["infold_acc"] for k in ks], .36, color="#C9D6FA", label="in-fold selection")
    plt.axhline(100 * res["majority_class_rate"], ls="--", color="#1E3A6E", lw=1, label="majority-class rate")
    plt.xticks(x, [f"{k} genes" for k in ks]); plt.ylabel("CV accuracy (%) on PERMUTED labels")
    plt.title("Leakage audit (quickstart)"); plt.legend(); plt.tight_layout()
    plt.savefig(fig_dir / "quickstart_leakage_permuted.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: fewer repeats")
    args = ap.parse_args()
    t0 = time.time()
    X, y, classes = load()
    print(f"data: {X.shape[0]} tumours x {X.shape[1]} genes, classes={classes}")
    rep = 2 if args.quick else 5

    oof, acc, f1 = cv_baseline(X, y)
    print(f"[1] 5-fold CV (in-fold selection, {K_GENES} genes): accuracy={acc:.4f} macro-F1={f1:.4f}")
    res = {"majority_class_rate": float(np.bincount(y).max() / len(y)), "n_samples": int(X.shape[0]), "n_genes": int(X.shape[1]), "classes": classes, "k_genes": K_GENES,
           "baseline_cv": {"accuracy": acc, "macro_f1": f1, "ece": ece(oof, y)}}
    print(f"[3] ECE = {res['baseline_cv']['ece']:.4f}")

    res["leakage_real_labels"] = leakage_audit(X, y)
    print("[2] real labels:", res["leakage_real_labels"])
    res["leakage_permuted_labels"] = leakage_audit(X, y, permute=True)
    print("[2] permuted labels:", res["leakage_permuted_labels"])

    res["conformal"] = conformal_coverage(X, y, n_repeats=rep)
    print("[4] conformal:", res["conformal"])
    res["data_efficiency"] = data_efficiency(X, y, n_repeats=rep)
    print("[5] data efficiency:", {k: round(v["macro_f1_mean"], 4) for k, v in res["data_efficiency"].items()})

    (HERE / "results").mkdir(exist_ok=True)
    out = "quickstart_results_quick.json" if args.quick else "quickstart_results.json"
    (HERE / "results" / out).write_text(json.dumps(res, indent=2))
    if not args.quick:
        make_figures(res, HERE / "figures")
    print(f"done in {time.time() - t0:.0f}s -> results/{out}")


if __name__ == "__main__":
    main()
