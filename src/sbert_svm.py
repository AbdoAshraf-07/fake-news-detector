"""Train, evaluate, and serve a calibrated SVM over Sentence-BERT embeddings."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from src.data import SPLIT_STRATEGY, class_distribution, fingerprint_texts as _fingerprint

MODEL_NAME = "SBERT + SVM"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 256
ARTIFACT_NAME = "sbert_svm.joblib"
MANIFEST_NAME = "sbert_svm_manifest.json"
SEED = 42
CS = (0.1, 1.0, 10.0, 100.0)


def _read_splits(proc_dir):
    splits = {}
    for name in ("train", "val", "test"):
        path = Path(proc_dir) / f"{name}.csv"
        try:
            frame = pd.read_csv(path, usecols=["content_clean", "label"]).fillna("")
        except (OSError, ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not read content_clean and label from {path}: {exc}") from exc
        if frame.empty or frame["content_clean"].astype(str).str.strip().eq("").any():
            raise ValueError(f"{path} must contain non-empty processed article text")
        labels = pd.to_numeric(frame["label"], errors="coerce")
        if labels.isna().any() or not set(labels.unique()) <= {0, 1} or labels.nunique() != 2:
            raise ValueError(f"{path} labels must contain both classes and only 0 and 1")
        frame["content_clean"] = frame["content_clean"].astype(str)
        frame["label"] = labels.astype("int32")
        splits[name] = frame
    return splits


def _valid_embeddings(arrays, splits):
    if set(arrays) != set(splits):
        return False
    dimensions = set()
    for name, array in arrays.items():
        if (array.ndim != 2 or array.shape[0] != len(splits[name])
                or not np.isfinite(array).all()):
            return False
        dimensions.add(array.shape[1])
    return len(dimensions) == 1


def load_cached_embeddings(proc_dir, results_dir):
    """Load embeddings only when their text fingerprints match the current split files."""
    proc_dir, embedding_dir = Path(proc_dir), Path(results_dir) / "embeddings"
    try:
        texts = {
            name: pd.read_csv(proc_dir / f"{name}.csv", usecols=["content_clean"])
            ["content_clean"].fillna("").astype(str).tolist()
            for name in ("train", "val", "test")
        }
        manifest = json.loads((embedding_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        return None, f"Sentence-BERT cache unavailable: {type(exc).__name__}: {exc}"

    fingerprints = {name: _fingerprint(items) for name, items in texts.items()}
    if (manifest.get("model") != EMBEDDING_MODEL
            or manifest.get("max_seq_length") != MAX_SEQ_LENGTH
            or manifest.get("fingerprints") != fingerprints):
        return None, "Sentence-BERT cache does not match the current processed splits."
    try:
        arrays = {
            name: np.load(embedding_dir / f"sbert_{name}.npy", allow_pickle=False)
            for name in texts
        }
    except (OSError, ValueError) as exc:
        return None, f"Could not load Sentence-BERT cache: {type(exc).__name__}: {exc}"
    if not _valid_embeddings(arrays, texts):
        return None, "Sentence-BERT cache contains invalid shapes or values."
    return arrays, None


def is_trained_for_splits(model_dir, proc_dir):
    """Return whether the saved classifier was evaluated on these exact split texts."""
    model_dir = Path(model_dir)
    if not (model_dir / ARTIFACT_NAME).is_file():
        return False
    try:
        details = json.loads((model_dir / "sbert_svm_metrics.json").read_text(encoding="utf-8"))
        splits = _read_splits(proc_dir)
    except (OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    fingerprints = {
        name: _fingerprint(frame["content_clean"].tolist())
        for name, frame in splits.items()
    }
    return (
        details.get("embedding_model") == EMBEDDING_MODEL
        and details.get("split_fingerprints") == fingerprints
    )


def _embeddings(splits, results_dir, reuse_existing=False):
    results_dir = Path(results_dir) / "embeddings"
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / MANIFEST_NAME
    fingerprints = {
        name: _fingerprint(frame["content_clean"].tolist())
        for name, frame in splits.items()
    }

    arrays = {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = {}
    if (manifest.get("model") == EMBEDDING_MODEL
            and manifest.get("max_seq_length") == MAX_SEQ_LENGTH
            and manifest.get("fingerprints") == fingerprints):
        try:
            arrays = {name: np.load(results_dir / f"sbert_{name}.npy") for name in splits}
        except (OSError, ValueError):
            arrays = {}
        if _valid_embeddings(arrays, splits):
            return arrays

    if reuse_existing and not manifest:
        try:
            arrays = {name: np.load(results_dir / f"sbert_{name}.npy") for name in splits}
        except (OSError, ValueError) as exc:
            raise ValueError("Could not load the existing SBERT embedding files") from exc
        if not _valid_embeddings(arrays, splits):
            raise ValueError("Existing SBERT embedding files do not match the current split sizes")
    else:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(EMBEDDING_MODEL)
        encoder.max_seq_length = MAX_SEQ_LENGTH
        for name, frame in splits.items():
            arrays[name] = encoder.encode(
                frame["content_clean"].tolist(),
                batch_size=64,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            np.save(results_dir / f"sbert_{name}.npy", arrays[name])

    if not _valid_embeddings(arrays, splits):
        raise ValueError("SBERT embeddings are invalid or do not match the current splits")
    manifest_path.write_text(json.dumps({
        "model": EMBEDDING_MODEL,
        "max_seq_length": MAX_SEQ_LENGTH,
        "fingerprints": fingerprints,
    }, indent=2), encoding="utf-8")
    return arrays


def _best_threshold(labels, probabilities):
    candidates = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(labels, probabilities >= threshold, average="macro") for threshold in candidates]
    best = max(range(len(candidates)), key=lambda index: (scores[index], -abs(candidates[index] - 0.5)))
    return float(candidates[best]), float(scores[best])


def _score(labels, probabilities, threshold):
    predictions = probabilities >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "confusion": confusion_matrix(labels, predictions).tolist(),
    }


def _classifier(scale, c):
    svm = LinearSVC(C=c, dual="auto", max_iter=10000, random_state=SEED, class_weight="balanced")
    estimator = make_pipeline(StandardScaler(), svm) if scale else svm
    return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3, n_jobs=-1)


def run(proc_dir, model_dir, results_dir, reuse_existing_embeddings=False):
    """Train using train/val splits and report once on the held-out test split."""
    splits = _read_splits(proc_dir)
    arrays = _embeddings(splits, results_dir, reuse_existing_embeddings)
    y_train = splits["train"]["label"].to_numpy()
    y_val = splits["val"]["label"].to_numpy()
    y_test = splits["test"]["label"].to_numpy()
    best = None

    for scale in (False, True):
        for c in CS:
            estimator = _classifier(scale, c)
            estimator.fit(arrays["train"], y_train)
            probabilities = estimator.predict_proba(arrays["val"])[:, 1]
            threshold, val_f1 = _best_threshold(y_val, probabilities)
            val_auc = roc_auc_score(y_val, probabilities)
            candidate = (val_f1, val_auc, scale, c, threshold, estimator, probabilities)
            if best is None or candidate[:2] > best[:2]:
                best = candidate

    val_f1, val_auc, scale, c, threshold, estimator, val_probabilities = best
    validation_metrics = _score(y_val, val_probabilities, threshold)
    probabilities = estimator.predict_proba(arrays["test"])[:, 1]
    test_metrics = _score(y_test, probabilities, threshold)
    details = {
        "model": MODEL_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "max_seq_length": MAX_SEQ_LENGTH,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {name: len(frame) for name, frame in splits.items()},
        "class_distribution": {
            name: class_distribution(frame["label"].to_numpy())
            for name, frame in splits.items()
        },
        "split_fingerprints": {
            name: _fingerprint(frame["content_clean"].tolist())
            for name, frame in splits.items()
        },
        "selected_params": {"scaler": scale, "C": c, "threshold": threshold},
        "validation": validation_metrics,
        "test": test_metrics,
    }

    model_dir, results_dir = Path(model_dir), Path(results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "estimator": estimator,
        "threshold": threshold,
        "embedding_model": EMBEDDING_MODEL,
        "max_seq_length": MAX_SEQ_LENGTH,
    }, model_dir / ARTIFACT_NAME)
    (model_dir / "sbert_svm_metrics.json").write_text(
        json.dumps(details, indent=2), encoding="utf-8"
    )

    metrics_path = model_dir / "metrics.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metrics = {}
    if not isinstance(metrics, dict):
        metrics = {}
    metrics["dataset"] = details["dataset"]
    metrics["class_distribution"] = details["class_distribution"]
    metrics["split_strategy"] = SPLIT_STRATEGY
    metrics.setdefault("models", {})[MODEL_NAME] = test_metrics
    metrics.setdefault("extra_models", {})[MODEL_NAME] = {
        "selected_params": details["selected_params"],
        "validation": details["validation"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    results_path = results_dir / "final_results.csv"
    row = pd.DataFrame({
        MODEL_NAME: {key: round(test_metrics[key], 4) for key in
                     ("accuracy", "balanced_accuracy", "macro_f1", "precision", "recall",
                      "f1", "roc_auc", "pr_auc", "brier", "mcc")}
    }).T
    if results_path.exists():
        previous = pd.read_csv(results_path, index_col=0).drop(index=MODEL_NAME, errors="ignore")
        row = pd.concat([previous, row])
    row.to_csv(results_path)

    embedding_results_path = results_dir / "embeddings" / "results_summary.csv"
    if embedding_results_path.exists():
        summary = pd.read_csv(embedding_results_path, index_col=0)
        summary = summary.drop(index=MODEL_NAME, errors="ignore")
        if "Scaler" not in summary:
            summary["Scaler"] = ""
        summary.loc[MODEL_NAME] = {
            "best_C": c,
            "Scaler": "StandardScaler" if scale else "none",
            "val_F1": val_f1,
            "Accuracy": test_metrics["accuracy"],
            "Precision": test_metrics["precision"],
            "Recall": test_metrics["recall"],
            "F1": test_metrics["f1"],
            "ROC-AUC": test_metrics["roc_auc"],
            "PR-AUC": test_metrics["pr_auc"],
            "MCC": test_metrics["mcc"],
        }
        summary.to_csv(embedding_results_path)

    print(json.dumps(details, indent=2))
    return details


def load_for_serving(model_dir):
    """Load the classifier and its Sentence-BERT encoder, or return None."""
    model_path = Path(model_dir) / ARTIFACT_NAME
    if not model_path.is_file():
        return None
    saved = joblib.load(model_path)
    required = {"estimator", "threshold", "embedding_model", "max_seq_length"}
    if not isinstance(saved, dict) or not required <= set(saved):
        raise ValueError(f"{model_path} is missing required SBERT-SVM metadata")
    threshold = float(saved["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("SBERT-SVM threshold must be between 0 and 1")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(saved["embedding_model"], device="cpu")
    encoder.max_seq_length = int(saved["max_seq_length"])
    return {**saved, "encoder": encoder}


def predict(bundle, content):
    """Return the calibrated fake-news probability for one cleaned article."""
    embedding = bundle["encoder"].encode(
        [content],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    probabilities = np.asarray(bundle["estimator"].predict_proba(embedding))
    return float(probabilities[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proc-dir", default="data/processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--reuse-existing-embeddings",
        action="store_true",
        help="reuse legacy results/embeddings/sbert_{train,val,test}.npy files",
    )
    args = parser.parse_args()
    run(args.proc_dir, args.model_dir, args.results_dir, args.reuse_existing_embeddings)


if __name__ == "__main__":
    main()
