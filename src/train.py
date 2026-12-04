"""Train the LSTM and a TF-IDF + Logistic Regression baseline, evaluate both on the test split, save everything."""
import json, pickle, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, matthews_corrcoef, confusion_matrix, roc_curve)
from src.encoding import VOCAB_SIZE, MAX_LEN, build_vocab, encode

SEED = 42
ARTIFACTS = ("lstm_model.keras", "vocab.json", "baseline.pkl", "metrics.json")
LSTM_NAME, BASE_NAME = "LSTM", "TF-IDF + Logistic Regression"


def is_trained(model_dir):
    return all((Path(model_dir) / a).is_file() and (Path(model_dir) / a).stat().st_size > 0 for a in ARTIFACTS)


def score(y, p):
    yp = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp), "recall": recall_score(y, yp),
            "f1": f1_score(y, yp), "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "mcc": matthews_corrcoef(y, yp), "confusion": confusion_matrix(y, yp).tolist()}


def _plots(results_dir, hist, probs, y):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        d = Path(results_dir) / "plots"; d.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(5, 3.5)); plt.plot(hist["loss"], label="train"); plt.plot(hist["val_loss"], label="val")
        plt.title("LSTM loss"); plt.xlabel("epoch"); plt.legend(); plt.tight_layout(); plt.savefig(d / "lstm_loss.png", dpi=130); plt.close()
        plt.figure(figsize=(4.5, 4))
        for name, p in probs.items():
            fpr, tpr, _ = roc_curve(y, p); plt.plot(fpr, tpr, label=name)
        plt.plot([0, 1], [0, 1], "--", c="grey"); plt.title("ROC (test)"); plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(d / "roc.png", dpi=130); plt.close()
    except Exception as e:
        print("  (plots skipped:", type(e).__name__, ")")


def run(proc_dir, model_dir, results_dir, epochs=10, batch_size=64, demo=False):
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    proc_dir, model_dir, results_dir = Path(proc_dir), Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True); results_dir.mkdir(parents=True, exist_ok=True)
    try:
        tr, va, te = [pd.read_csv(proc_dir / f"{n}.csv").fillna("") for n in ("train", "val", "test")]
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read processed train/val/test CSV files from {proc_dir}: {exc}") from exc
    for name, frame in zip(("train", "val", "test"), (tr, va, te)):
        if frame.empty or not {"text_proc", "label"} <= set(frame.columns):
            raise ValueError(f"{name}.csv must be non-empty and contain text_proc and label columns")
        labels = pd.to_numeric(frame["label"], errors="coerce")
        if labels.isna().any() or not set(labels.unique()) <= {0, 1}:
            raise ValueError(f"{name}.csv labels must contain only 0 and 1")
        if labels.nunique() < 2:
            raise ValueError(f"{name}.csv must contain both label classes")
        frame["label"] = labels.astype("int32")
        frame["text_proc"] = frame["text_proc"].astype(str).str.strip()
        if frame["text_proc"].eq("").any():
            raise ValueError(f"{name}.csv contains empty processed text")
    ytr, yva, yte = (d["label"].values for d in (tr, va, te))
    metrics = {"demo": demo, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "dataset": {"train": len(tr), "val": len(va), "test": len(te)}, "models": {}}
    probs = {}

    print("  [1/2] baseline: TF-IDF + Logistic Regression")
    vec = TfidfVectorizer(max_features=30000, min_df=2 if demo else 5)
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(vec.fit_transform(tr["text_proc"]), ytr)
    probs[BASE_NAME] = lr.predict_proba(vec.transform(te["text_proc"]))[:, 1]
    metrics["models"][BASE_NAME] = score(yte, probs[BASE_NAME])
    with open(model_dir / "baseline.pkl", "wb") as f:
        pickle.dump({"vec": vec, "lr": lr}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"        test F1 = {metrics['models'][BASE_NAME]['f1']:.4f}")

    print("  [2/2] LSTM")
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(SEED)
    vocab = build_vocab(tr["text_proc"]); stoi = {w: i for i, w in enumerate(vocab)}
    X = {k: encode(d["text_proc"].tolist(), stoi) for k, d in (("tr", tr), ("va", va), ("te", te))}
    model = keras.Sequential([
        layers.Input(shape=(MAX_LEN,)), layers.Embedding(len(vocab), 128, mask_zero=True), layers.LSTM(64),
        layers.Dropout(0.4), layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(X["tr"], ytr, validation_data=(X["va"], yva), epochs=epochs, batch_size=batch_size, verbose=2,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5)])
    probs[LSTM_NAME] = model.predict(X["te"], batch_size=256, verbose=0).ravel()
    m = score(yte, probs[LSTM_NAME])
    m.update(epochs_run=len(h.history["loss"]), train_minutes=round((time.time() - t0) / 60, 1),
             params=int(model.count_params()), history={k: [float(v) for v in vs] for k, vs in h.history.items()})
    metrics["models"][LSTM_NAME] = m
    print(f"        test F1 = {m['f1']:.4f} | accuracy = {m['accuracy']:.4f} | {m['train_minutes']} min")
    if m["accuracy"] < 0.7:
        print("  WARNING: LSTM accuracy is low. Try more epochs: python app.py --retrain --epochs 15")

    model.save(model_dir / "lstm_model.keras")
    json.dump({"vocab": vocab, "max_len": MAX_LEN}, open(model_dir / "vocab.json", "w", encoding="utf-8"))
    _plots(results_dir, m["history"], probs, yte)
    json.dump(metrics, open(model_dir / "metrics.json", "w"), indent=1, default=float)
    rows = {k: {kk: round(v, 4) for kk, v in d.items() if kk in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc")}
            for k, d in metrics["models"].items()}
    pd.DataFrame(rows).T.to_csv(results_dir / "final_results.csv")
