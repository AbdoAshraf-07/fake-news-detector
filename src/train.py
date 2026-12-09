"""Train the LSTM and a TF-IDF + Logistic Regression baseline, evaluate both on the test split, save everything."""
import json, pickle, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from src.encoding import MAX_LEN, build_text_encoder, build_vocab, encode
from src.data import class_distribution, fingerprint_texts

SEED = 42
ARTIFACTS = ("lstm_model.keras", "vocab.json", "baseline.pkl", "metrics.json")
LSTM_NAME, BASE_NAME = "LSTM", "TF-IDF + Logistic Regression"


def is_trained(model_dir, proc_dir):
    model_dir = Path(model_dir)
    if not all(
        (model_dir / artifact).is_file() and (model_dir / artifact).stat().st_size > 0
        for artifact in ARTIFACTS
    ):
        return False
    try:
        metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            return False
        fingerprints = {}
        for name in ("train", "val", "test"):
            frame = pd.read_csv(Path(proc_dir) / f"{name}.csv", usecols=["content_clean"])
            fingerprints[name] = fingerprint_texts(frame["content_clean"].fillna("").astype(str))
    except (OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    return metrics.get("split_fingerprints") == fingerprints


def score(y, p, threshold=0.5):
    yp = (p >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp), "recall": recall_score(y, yp),
            "f1": f1_score(y, yp), "macro_f1": f1_score(y, yp, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y, yp), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "mcc": matthews_corrcoef(y, yp), "threshold": float(threshold),
            "confusion": confusion_matrix(y, yp).tolist()}


def _best_threshold(y, probabilities):
    candidates = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y, probabilities >= threshold, average="macro") for threshold in candidates]
    best = max(range(len(candidates)), key=lambda index: (scores[index], -abs(candidates[index] - 0.5)))
    return float(candidates[best])


def _fit_temperature(y, probabilities):
    from scipy.optimize import minimize_scalar
    from scipy.special import expit, logit
    from sklearn.metrics import log_loss

    logits = logit(np.clip(probabilities, 1e-6, 1 - 1e-6))

    def objective(log_temperature):
        calibrated = expit(logits / np.exp(log_temperature))
        return log_loss(y, calibrated, labels=[0, 1])

    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Validation temperature calibration failed: {result.message}")
    return float(np.exp(result.x))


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
        if frame.empty or not {"content_clean", "text_proc", "label"} <= set(frame.columns):
            raise ValueError(
                f"{name}.csv must be non-empty and contain content_clean, text_proc, and label columns"
            )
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
    manifest_path = proc_dir / "split_manifest.json"
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = {"demo": demo, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "split_strategy": split_manifest["strategy"],
               "dataset": {"train": len(tr), "val": len(va), "test": len(te)},
               "class_distribution": {
                   name: class_distribution(frame["label"].to_numpy())
                   for name, frame in (("train", tr), ("val", va), ("test", te))
               },
               "split_fingerprints": {
                   name: fingerprint_texts(frame["content_clean"].fillna("").astype(str))
                   for name, frame in (("train", tr), ("val", va), ("test", te))
               },
               "models": {}, "extra_models": {}}
    probs = {}

    print("  [1/2] hybrid word/character TF-IDF + regularized Logistic Regression")
    vec = build_text_encoder(min_df=2 if demo else 3)
    x_train = vec.fit_transform(tr["content_clean"])
    x_val = vec.transform(va["content_clean"])
    best = None
    for c in (0.05, 0.2, 0.5, 1.0):
        candidate = LogisticRegression(
            max_iter=1500, C=c, class_weight="balanced", solver="liblinear", random_state=SEED
        ).fit(x_train, ytr)
        validation_probabilities = candidate.predict_proba(x_val)[:, 1]
        threshold = _best_threshold(yva, validation_probabilities)
        validation = score(yva, validation_probabilities, threshold)
        key = (validation["macro_f1"], -c)
        if best is None or key > best[0]:
            best = (key, c, threshold, candidate, validation)
    _, best_c, baseline_threshold, lr, baseline_validation = best
    baseline_train = score(ytr, lr.predict_proba(x_train)[:, 1], baseline_threshold)
    probs[BASE_NAME] = lr.predict_proba(vec.transform(te["content_clean"]))[:, 1]
    metrics["models"][BASE_NAME] = score(yte, probs[BASE_NAME], baseline_threshold)
    metrics["extra_models"][BASE_NAME] = {
        "selected_params": {"C": best_c, "class_weight": "balanced"},
        "train": baseline_train,
        "validation": baseline_validation,
    }
    with open(model_dir / "baseline.pkl", "wb") as f:
        pickle.dump({
            "vec": vec, "lr": lr, "threshold": baseline_threshold,
            "encoding": "word-char-tfidf-v1", "C": best_c,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"        test F1 = {metrics['models'][BASE_NAME]['f1']:.4f}")

    print("  [2/2] LSTM")
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(SEED)
    vocab = build_vocab(tr["text_proc"]); stoi = {w: i for i, w in enumerate(vocab)}
    X = {k: encode(d["text_proc"].tolist(), stoi) for k, d in (("tr", tr), ("va", va), ("te", te))}
    label_counts = np.bincount(ytr, minlength=2)
    class_weight = {label: len(ytr) / (2 * count) for label, count in enumerate(label_counts)}
    model = keras.Sequential([
        layers.Input(shape=(MAX_LEN,)),
        layers.Embedding(
            len(vocab), 64, mask_zero=True,
            embeddings_regularizer=keras.regularizers.l2(1e-6),
        ),
        layers.SpatialDropout1D(0.25),
        layers.LSTM(48, dropout=0.25),
        layers.Dropout(0.5),
        layers.Dense(24, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.Dropout(0.25),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="binary_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(X["tr"], ytr, validation_data=(X["va"], yva), epochs=epochs, batch_size=batch_size, verbose=2,
                  class_weight=class_weight,
                  callbacks=[keras.callbacks.EarlyStopping(
                                 monitor="val_loss", min_delta=1e-3, patience=3, restore_best_weights=True
                             ),
                             keras.callbacks.ReduceLROnPlateau(
                                 monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5
                             )])
    val_probabilities = model.predict(X["va"], batch_size=256, verbose=0).ravel()
    temperature = _fit_temperature(yva, val_probabilities)
    from scipy.special import expit, logit
    calibrated_validation = expit(logit(np.clip(val_probabilities, 1e-6, 1 - 1e-6)) / temperature)
    lstm_threshold = _best_threshold(yva, calibrated_validation)
    lstm_validation = score(yva, calibrated_validation, lstm_threshold)
    train_probabilities = model.predict(X["tr"], batch_size=256, verbose=0).ravel()
    calibrated_train = expit(logit(np.clip(train_probabilities, 1e-6, 1 - 1e-6)) / temperature)
    lstm_train = score(ytr, calibrated_train, lstm_threshold)
    test_probabilities = model.predict(X["te"], batch_size=256, verbose=0).ravel()
    probs[LSTM_NAME] = expit(logit(np.clip(test_probabilities, 1e-6, 1 - 1e-6)) / temperature)
    m = score(yte, probs[LSTM_NAME], lstm_threshold)
    m.update(epochs_run=len(h.history["loss"]), train_minutes=round((time.time() - t0) / 60, 1),
             params=int(model.count_params()),
             validation=lstm_validation,
             history={k: [float(v) for v in vs] for k, vs in h.history.items()})
    metrics["models"][LSTM_NAME] = m
    metrics["extra_models"][LSTM_NAME] = {
        "selected_params": {"temperature": temperature, "class_weight": class_weight},
        "train": lstm_train,
        "validation": lstm_validation,
    }
    print(f"        test F1 = {m['f1']:.4f} | accuracy = {m['accuracy']:.4f} | {m['train_minutes']} min")
    if m["accuracy"] < 0.7:
        print("  WARNING: LSTM accuracy is low. Try more epochs: python app.py --retrain --epochs 15")

    model.save(model_dir / "lstm_model.keras")
    json.dump({
        "vocab": vocab,
        "max_len": MAX_LEN,
        "threshold": lstm_threshold,
        "temperature": temperature,
    }, open(model_dir / "vocab.json", "w", encoding="utf-8"))
    _plots(results_dir, m["history"], probs, yte)
    json.dump(metrics, open(model_dir / "metrics.json", "w"), indent=1, default=float)
    rows = {k: {kk: round(v, 4) for kk, v in d.items() if kk in (
                "accuracy", "balanced_accuracy", "macro_f1", "precision", "recall", "f1",
                "roc_auc", "pr_auc", "brier", "mcc")}
            for k, d in metrics["models"].items()}
    pd.DataFrame(rows).T.to_csv(results_dir / "final_results.csv")
