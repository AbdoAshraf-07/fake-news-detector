import json, pickle, threading, warnings
from pathlib import Path
import numpy as np
from src.encoding import MAX_LEN, encode
from src.preprocessing import clean_light, preprocess_heavy

warnings.filterwarnings("ignore", message=".*passed an input with a mask.*")
LSTM_NAME, BASE_NAME = "LSTM", "TF-IDF + Logistic Regression"


class Predictor:
    """Loads whatever models exist in model_dir; same cleaning + encoding as training."""

    def __init__(self, model_dir):
        d = Path(model_dir)
        self.lstm = self.base = self.birnn = self.metrics = None
        self.errors, self.lock, self.max_len = [], threading.Lock(), MAX_LEN
        if (d / "lstm_model.keras").exists() and (d / "vocab.json").exists():
            try:
                from tensorflow import keras
                meta = json.load(open(d / "vocab.json", encoding="utf-8"))
                self.stoi, self.max_len = {w: i for i, w in enumerate(meta["vocab"])}, meta["max_len"]
                self.lstm = keras.models.load_model(d / "lstm_model.keras", compile=False)
            except Exception as e:
                self.errors.append(f"LSTM: {type(e).__name__}: {e}")
        if (d / "baseline.pkl").exists():
            try:
                with open(d / "baseline.pkl", "rb") as f:
                    self.base = pickle.load(f)
                self.names = np.array(self.base["vec"].get_feature_names_out())
            except Exception as e:
                self.errors.append(f"Baseline: {type(e).__name__}: {e}")
        if (d / "best_model.pt.zip").exists():
            try:
                from src.birnn import load_for_serving
                self.birnn_bundle = load_for_serving(d)
                self.birnn = self.birnn_bundle["model"]
            except Exception as e:
                self.errors.append(f"BiRNN: {type(e).__name__}: {e}")
        if (d / "metrics.json").exists():
            try:
                with (d / "metrics.json").open(encoding="utf-8") as f:
                    self.metrics = json.load(f)
                if not isinstance(self.metrics, dict):
                    raise ValueError("metrics must be a JSON object")
            except (OSError, json.JSONDecodeError, ValueError) as e:
                self.errors.append(f"Metrics: {type(e).__name__}: {e}")

    @property
    def ready(self):
        return self.lstm is not None or self.base is not None or self.birnn is not None

    def _top_words(self, proc, k=6):
        X = self.base["vec"].transform([proc]).tocsr()
        contrib = X.data * self.base["lr"].coef_[0][X.indices]
        order = np.argsort(contrib)
        word = lambda j: [str(self.names[X.indices[j]]), round(float(contrib[j]), 3)]
        return ([word(j) for j in order[::-1][:k] if contrib[j] > 0], [word(j) for j in order[:k] if contrib[j] < 0])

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
                p = float(self.lstm.predict(x, verbose=0)[0][0])
            models[LSTM_NAME] = p
            out["unknown_rate"] = float(np.mean([self.stoi.get(w, 1) == 1 for w in tokens[: self.max_len]]))
        if self.base is not None:
            models[BASE_NAME] = float(self.base["lr"].predict_proba(self.base["vec"].transform([proc]))[0, 1])
            out["top_fake"], out["top_real"] = self._top_words(proc)
        if self.birnn is not None:
            from src.birnn import predict as predict_birnn
            models["BiRNN"] = float(predict_birnn(self.birnn_bundle, [proc])[0])
        primary = LSTM_NAME if LSTM_NAME in models else (
            BASE_NAME if BASE_NAME in models else "BiRNN"
        )
        labels = {k: ("fake" if p >= 0.5 else "real") for k, p in models.items()}
        out.setdefault("unknown_rate", 0.0)
        out.update(primary=primary, label=labels[primary], p_fake=models[primary], p_real=1 - models[primary],
                   models={k: {"p_fake": p, "label": labels[k]} for k, p in models.items()},
                   agree=len(set(labels.values())) == 1, words=len(content.split()), tokens=len(tokens),
                   truncated=len(tokens) > self.max_len)
        return out
