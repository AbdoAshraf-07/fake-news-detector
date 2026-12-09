"""Replication of the 2026 paper's ISOT pipeline on OUR cleaned data + our improvement.

Paper: Dell'Oglio, Bondielli, Marcelloni, Passaro (2026), "An Experimental Comparison of the Most Popular
Approaches to Fake News Detection", Information Sciences, doi:10.1016/j.ins.2026.123407, arXiv:2603.25501.

What it does (everything uses ONLY the project's cleaned data in data/processed/):
  1. Paper protocol: stratified 60/20/20 train/val/test split.
  2. Paper baselines (TF-IDF + LR / SVM / NB) with the paper's best ISOT hyper-parameters (paper, Appendix B).
  3. Our improvement, selected on the VALIDATION set only, then evaluated once on TEST:
       a) keep letter case (paper Sec. 3.2: capitalization is a fake-news signal)  + word 1-2 grams + sublinear TF
       b) add 10 cheap stylometric features (caps ratio, "!" / "?" rate, quotes, digits, ...)
  4. Fair comparison: same split, McNemar test, bootstrap 95% CI of the F1 gain, repeated over several split seeds.

Usage (from the project root):
    python research_paper/paper_replication.py                 # seed 42, full tables
    python research_paper/paper_replication.py --seeds 43 44   # extra seeds (appended to results/seed_runs.csv)
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results"


def load(proc_dir=ROOT / "data" / "processed"):
    df = pd.concat([pd.read_csv(Path(proc_dir) / f"{n}.csv") for n in ("train", "val", "test")], ignore_index=True).fillna("")
    return df


def paper_split(df, seed):
    """Paper protocol: stratified 60% train / 20% val / 20% test."""
    tv, te = train_test_split(df, test_size=0.20, stratify=df.label, random_state=seed)
    tr, va = train_test_split(tv, test_size=0.25, stratify=tv.label, random_state=seed)
    return tr, va, te


def style_features(s):
    w = s.split(); n = max(len(w), 1); L = max(len(s), 1)
    return [np.log1p(len(w)), sum(c.isupper() for c in s) / L, sum(1 for x in w if x.isupper() and len(x) > 1) / n,
            s.count("!") / n, s.count("?") / n, s.count('"') / n, sum(c.isdigit() for c in s) / L, s.count("...") / n,
            sum(1 for x in w if x[:1].isupper()) / n, float(np.mean([len(x) for x in w])) if w else 0.0]


def metrics(y, pred, score):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score), "mcc": matthews_corrcoef(y, pred)}


def score_of(clf, X):
    return clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X)


def mcnemar_exact(y, p_a, p_b):
    a_ok, b_ok = p_a == y, p_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())      # only A right / only B right
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"only_baseline_correct": n01, "only_improved_correct": n10, "p_value": float(p)}


def bootstrap_f1_gain(y, p_a, p_b, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        d.append(f1_score(y[s], p_b[s]) - f1_score(y[s], p_a[s]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def run_seed(df, S, seed, full=True):
    tr, va, te = paper_split(df, seed)
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values
    Str, Sva, Ste = S[tr.index], S[va.index], S[te.index]
    res, preds = {}, {}

    # ---- 1) paper baselines: default TF-IDF (lower-cased), paper's best ISOT hyper-parameters
    t0 = time.time(); vb = TfidfVectorizer(); Xtr, Xva, Xte = (vb.fit_transform(tr.content_clean), vb.transform(va.content_clean), vb.transform(te.content_clean))
    paper = {"Paper LR (TF-IDF)": LogisticRegression(penalty=None, solver="lbfgs", max_iter=300),
             "Paper SVM (TF-IDF)": LinearSVC(penalty="l1", loss="squared_hinge", dual=False, C=1.0),
             "Paper NB (TF-IDF)": MultinomialNB(alpha=0.01, fit_prior=True)}
    if not full:
        paper = {k: v for k, v in paper.items() if "SVM" in k}
    for name, clf in paper.items():
        clf.fit(Xtr, ytr); p = clf.predict(Xte); res[name] = metrics(yte, p, score_of(clf, Xte)); preds[name] = p
    print(f"  [seed {seed}] paper baselines done ({time.time()-t0:.0f}s)", flush=True)

    # ---- 2) our improvement: cased word 1-2 grams + sublinear TF (+ stylometric block)
    t0 = time.time(); vc = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, lowercase=False)
    Ctr, Cva, Cte = vc.fit_transform(tr.content_clean), vc.transform(va.content_clean), vc.transform(te.content_clean)
    sc = StandardScaler().fit(Str)
    mk = lambda C, St: sp.hstack([C, sp.csr_matrix(sc.transform(St) * 0.3)]).tocsr()
    Mtr, Mva, Mte = mk(Ctr, Str), mk(Cva, Sva), mk(Cte, Ste)
    variants = {"cased": (Ctr, Cva, Cte), "cased+style": (Mtr, Mva, Mte)}
    chosen = {}
    for vname, (A, B, C_) in variants.items():
        for mname, make, grid in (("SVM", lambda c: LinearSVC(C=c), [0.5, 1.0, 2.0]),
                                  ("LR", lambda c: LogisticRegression(C=c, max_iter=2000), [10.0, 30.0, 100.0])):
            if not full and mname == "LR":
                continue
            best = max(((f1_score(yva, make(c).fit(A, ytr).predict(B)), c) for c in grid))   # choose C on VALIDATION only
            clf = make(best[1]).fit(A, ytr); p = clf.predict(C_)
            name = f"Ours {mname} ({vname})"; res[name] = metrics(yte, p, score_of(clf, C_)); res[name]["val_f1"] = best[0]
            res[name]["C"] = best[1]; preds[name] = p; chosen[name] = best[1]
    print(f"  [seed {seed}] our variants done ({time.time()-t0:.0f}s)", flush=True)
    return res, preds, yte


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[42]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(); print("articles:", len(df)); S = np.array([style_features(s) for s in df.content_clean])
    for seed in a.seeds:
        full = seed == 42
        res, preds, yte = run_seed(df, S, seed, full=full)
        rows = pd.DataFrame(res).T
        if full:
            rows.round(4).to_csv(OUT / "replication_results.csv")
            base, best = "Paper SVM (TF-IDF)", "Ours SVM (cased+style)"
            sig = {"comparison": f"{base} vs {best}", "n_test": int(len(yte)),
                   "f1_baseline": float(rows.loc[base, "f1"]), "f1_improved": float(rows.loc[best, "f1"]),
                   "f1_gain": float(rows.loc[best, "f1"] - rows.loc[base, "f1"]),
                   "bootstrap_95ci_f1_gain": bootstrap_f1_gain(yte, preds[base], preds[best]),
                   "mcnemar_exact": mcnemar_exact(yte, preds[base], preds[best]),
                   "errors_baseline": int((preds[base] != yte).sum()), "errors_improved": int((preds[best] != yte).sum())}
            json.dump(sig, open(OUT / "significance.json", "w"), indent=1); print(json.dumps(sig, indent=1))
            print(rows.round(4)[["accuracy", "precision", "recall", "f1", "roc_auc", "mcc"]])
        f = OUT / "seed_runs.csv"
        keep = rows.loc[[i for i in ("Paper SVM (TF-IDF)", "Ours SVM (cased)", "Ours SVM (cased+style)") if i in rows.index], ["accuracy", "f1", "mcc"]].copy()
        keep.insert(0, "seed", seed); keep.index.name = "model"
        keep = keep.reset_index(); old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        pd.concat([old[old.seed != seed] if len(old) else old, keep]).round(4).to_csv(f, index=False)


if __name__ == "__main__":
    main()
