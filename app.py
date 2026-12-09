#!/usr/bin/env python3
"""One command runs the data, model, and web-app pipeline:  python app.py

  1. gets the ISOT dataset (data/raw/ if present, otherwise downloads it)
  2. cleans it and builds train/val/test splits (skipped if already done)
  3. trains the LSTM, TF-IDF baseline, and SBERT + SVM
  4. starts the web app without opening a browser tab
"""
import argparse, json, os, pickle, sys, threading, warnings, webbrowser
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore", message=".*passed an input with a mask.*")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.encoding import MAX_LEN, encode
from src.preprocessing import clean_light, preprocess_heavy
from src.recommender import NewsRecommender

LSTM_NAME, BASE_NAME = "LSTM", "TF-IDF + Logistic Regression"


class Predictor:
    """Load available models and apply the same text processing used in training."""

    def __init__(self, model_dir):
        d = Path(model_dir)
        self.lstm = self.base = self.sbert_svm = self.metrics = None
        self.errors, self.lock, self.max_len = [], threading.Lock(), MAX_LEN
        if (d / "lstm_model.keras").exists() and (d / "vocab.json").exists():
            try:
                from tensorflow import keras
                with (d / "vocab.json").open(encoding="utf-8") as f:
                    meta = json.load(f)
                self.stoi, self.max_len = {w: i for i, w in enumerate(meta["vocab"])}, meta["max_len"]
                self.lstm_threshold = float(meta.get("threshold", 0.5))
                self.lstm_temperature = float(meta.get("temperature", 1.0))
                self.lstm = keras.models.load_model(d / "lstm_model.keras", compile=False)
            except Exception as e:
                self.errors.append(f"LSTM: {type(e).__name__}: {e}")
        if (d / "baseline.pkl").exists():
            try:
                with (d / "baseline.pkl").open("rb") as f:
                    self.base = pickle.load(f)
                self.names = np.array(self.base["vec"].get_feature_names_out())
                self.base_threshold = float(self.base.get("threshold", 0.5))
            except Exception as e:
                self.errors.append(f"Baseline: {type(e).__name__}: {e}")
        if (d / "sbert_svm.joblib").exists():
            try:
                from src.sbert_svm import load_for_serving
                self.sbert_svm = load_for_serving(d)
            except Exception as e:
                self.errors.append(f"SBERT + SVM: {type(e).__name__}: {e}")
        if (d / "metrics.json").exists():
            try:
                with (d / "metrics.json").open(encoding="utf-8") as f:
                    self.metrics = json.load(f)
                if not isinstance(self.metrics, dict):
                    raise ValueError("metrics must be a JSON object")
                if isinstance(self.metrics.get("models"), dict):
                    self.metrics["models"].pop("BiRNN", None)
                if isinstance(self.metrics.get("extra_models"), dict):
                    self.metrics["extra_models"].pop("BiRNN", None)
                self.validation_scores = {
                    name: float(details["validation"].get("macro_f1", details["validation"].get("f1", 0.0)))
                    for name, details in self.metrics.get("extra_models", {}).items()
                    if name in (LSTM_NAME, BASE_NAME, "SBERT + SVM")
                    and isinstance(details, dict)
                    and isinstance(details.get("validation"), dict)
                }
            except (OSError, json.JSONDecodeError, ValueError) as e:
                self.errors.append(f"Metrics: {type(e).__name__}: {e}")
                self.validation_scores = {}
        else:
            self.validation_scores = {}

    @property
    def ready(self):
        return self.lstm is not None or self.base is not None or self.sbert_svm is not None

    def _top_words(self, proc, k=6):
        X = self.base["vec"].transform([proc]).tocsr()
        contrib = X.data * self.base["lr"].coef_[0][X.indices]
        word_positions = np.array([
            index for index, feature in enumerate(self.names[X.indices])
            if not str(feature).startswith("char__")
        ])
        order = word_positions[np.argsort(contrib[word_positions])] if len(word_positions) else np.array([], dtype=int)

        def word(position):
            feature = str(self.names[X.indices[position]])
            if feature.startswith("word__"):
                feature = feature[len("word__"):]
            return [feature, round(float(contrib[position]), 3)]

        return ([word(j) for j in order[::-1][:k] if contrib[j] > 0],
                [word(j) for j in order[:k] if contrib[j] < 0])

    def predict(self, title, text):
        content = (clean_light(title) + ". " + clean_light(text)).strip(". ").strip()
        proc = preprocess_heavy(content)
        tokens = proc.split()
        if len(tokens) < 5:
            raise ValueError("Text is too short after cleaning. Paste at least a few sentences.")
        models, out = {}, {}
        if self.lstm is not None:
            x = encode([proc], self.stoi, self.max_len)
            with self.lock:
                raw_probability = float(self.lstm.predict(x, verbose=0)[0][0])
            raw_probability = float(np.clip(raw_probability, 1e-6, 1 - 1e-6))
            logit = np.log(raw_probability / (1 - raw_probability)) / self.lstm_temperature
            p = float(1 / (1 + np.exp(-np.clip(logit, -40, 40))))
            models[LSTM_NAME] = p
            out["unknown_rate"] = float(np.mean([self.stoi.get(w, 1) == 1 for w in tokens[:self.max_len]]))
        if self.base is not None:
            models[BASE_NAME] = float(self.base["lr"].predict_proba(self.base["vec"].transform([content]))[0, 1])
            out["top_fake"], out["top_real"] = self._top_words(content)
        if self.sbert_svm is not None:
            from src.sbert_svm import predict as predict_sbert_svm
            models["SBERT + SVM"] = predict_sbert_svm(self.sbert_svm, content)
        thresholds = {
            LSTM_NAME: getattr(self, "lstm_threshold", 0.5),
            BASE_NAME: getattr(self, "base_threshold", 0.5),
            "SBERT + SVM": self.sbert_svm["threshold"] if self.sbert_svm is not None else 0.5,
        }
        if self.validation_scores:
            primary = max(
                models,
                key=lambda name: (self.validation_scores.get(name, -1.0), -[LSTM_NAME, BASE_NAME, "SBERT + SVM"].index(name)),
            )
        else:
            primary = next(name for name in (LSTM_NAME, BASE_NAME, "SBERT + SVM") if name in models)
        labels = {
            name: ("fake" if probability >= thresholds.get(name, 0.5) else "real")
            for name, probability in models.items()
        }
        out.setdefault("unknown_rate", 0.0)
        out.update(primary=primary, label=labels[primary], p_fake=models[primary], p_real=1 - models[primary],
                   models={name: {"p_fake": probability, "label": labels[name]}
                           for name, probability in models.items()},
                   agree=len(set(labels.values())) == 1, words=len(content.split()), tokens=len(tokens),
                   truncated=len(tokens) > self.max_len)
        if "SBERT + SVM" in out["models"]:
            out["models"]["SBERT + SVM"]["threshold"] = thresholds["SBERT + SVM"]
        return out


def create_app(model_dir):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 1_000_000
    pred = Predictor(model_dir)
    processed_dir = Path(model_dir).parent / "data" / "processed"
    recommender, recommendation_error = None, None
    try:
        semantic_encoder = pred.sbert_svm.get("encoder") if pred.sbert_svm is not None else None
        recommender = NewsRecommender(
            processed_dir,
            encoder=semantic_encoder,
            results_dir=Path(model_dir).parent / "results",
        )
    except (OSError, ValueError) as exc:
        recommendation_error = f"{type(exc).__name__}: {exc}"

    @app.get("/")
    def index():
        return send_from_directory(ROOT, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(model_loaded=pred.ready, lstm=pred.lstm is not None, baseline=pred.base is not None,
                       sbert_svm=pred.sbert_svm is not None,
                       demo=bool(pred.metrics and pred.metrics.get("demo")), errors=pred.errors,
                       recommendations_available=recommender is not None,
                       recommendation_documents=recommender.document_count if recommender else 0,
                       recommendation_error=recommendation_error,
                       recommendation_method=recommender.method if recommender else None,
                       recommendation_warning=recommender.semantic_warning if recommender else None)

    @app.get("/api/metrics")
    def metrics():
        return (jsonify(pred.metrics), 200) if pred.metrics else (jsonify(error="No metrics yet."), 404)

    @app.get("/api/sample")
    def sample():
        if recommender is None:
            return jsonify(error=f"Test samples are unavailable: {recommendation_error}"), 503
        return jsonify(recommender.sample_test_article())

    @app.post("/api/predict")
    def predict():
        if not pred.ready:
            return jsonify(error="No trained model found. Run: python app.py"), 503
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        text = str(d.get("text", "")).strip()
        if not text:
            return jsonify(error="Paste the article text first."), 400
        try:
            return jsonify(pred.predict(str(d.get("title", ""))[:500], text[:50000]))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    @app.post("/api/recommendations")
    def recommendations():
        if recommender is None:
            return jsonify(error=f"News recommendations are unavailable: {recommendation_error}"), 503
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        title = str(d.get("title", ""))[:500]
        text = str(d.get("text", ""))[:50000]
        if not title.strip() and not text.strip():
            return jsonify(error="Enter a headline or article text first."), 400
        try:
            return jsonify(recommender.recommend(title, text))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    return app


def step(msg):
    print(f"\n=== {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="tiny synthetic dataset, ~1 minute, NOT a real model (kept in demo_run/)")
    ap.add_argument("--retrain", action="store_true", help="train the models again")
    ap.add_argument("--rebuild-data", action="store_true", help="redo cleaning and splits")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5057)
    browser = ap.add_mutually_exclusive_group()
    browser.add_argument("--open-browser", dest="open_browser", action="store_true",
                         help="open the app in your default browser")
    browser.add_argument("--no-browser", dest="open_browser", action="store_false",
                         help=argparse.SUPPRESS)
    ap.set_defaults(open_browser=False)
    ap.add_argument("--no-serve", action="store_true", help="only prepare data and train")
    a = ap.parse_args()

    base = ROOT / "demo_run" if a.demo else ROOT
    raw, proc, models, results = (base / p for p in ("data/raw", "data/processed", "models", "results"))
    from src import data, train

    step("1/4 Dataset")
    if a.demo:
        from src.demo_data import make_demo
        make_demo(raw)
        print("  using synthetic demo data")
    else:
        data.ensure_raw(raw)

    step("2/4 Cleaning and splits")
    if a.rebuild_data or not data.splits_exist(proc):
        data.build_splits(raw, proc)
        a.retrain = True        # new splits invalidate old models
    else:
        print("  already done (use --rebuild-data to redo)")

    step("3/4 Training")
    if a.retrain or not train.is_trained(models, proc):
        train.run(proc, models, results, epochs=a.epochs, batch_size=a.batch_size, demo=a.demo)
    else:
        print("  trained models found (use --retrain to train again)")

    if not a.demo:
        from src.sbert_svm import is_trained_for_splits, run as train_sbert_svm
        step("3b/4 SBERT + SVM")
        if a.retrain or not is_trained_for_splits(models, proc):
            train_sbert_svm(proc, models, results)
        else:
            print("  trained model matches current chronological splits")

    if a.no_serve:
        return
    step("4/4 Web app")
    app = create_app(models)
    url = f"http://{a.host}:{a.port}"
    print(f"  open {url}   (Ctrl+C to stop)")
    if a.open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        app.run(host=a.host, port=a.port, threaded=True)
    except OSError as e:
        raise SystemExit(f"Cannot start on port {a.port}: {e}\nTry: python app.py --port {a.port + 1}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
