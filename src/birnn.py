"""Load and evaluate the team's PyTorch BiRNN checkpoint for deployment."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

MODEL_NAME = "BiRNN"
CHECKPOINT_NAME = "best_model.pt.zip"
VOCAB_NAME = "birnn_vocab.json"
META_NAME = "birnn_meta.json"
MAX_VOCAB, MAX_LEN, MIN_FREQ = 30000, 300, 2
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_vocab(train_path):
    frame = pd.read_csv(train_path, usecols=["text_proc", "label"])
    frame = frame.dropna(subset=["text_proc", "label"]).drop_duplicates(subset=["text_proc"])
    counts = Counter(word for text in frame["text_proc"] for word in tokenize(text))
    # Keep the notebook's exact limit/order: take the 30k most common first,
    # then discard words below MIN_FREQ.
    return ["<pad>", "<unk>"] + [word for word, count in counts.most_common(MAX_VOCAB) if count >= MIN_FREQ]


def _load_checkpoint(checkpoint, torch):
    # The checkpoint is a state_dict plus primitive config. Avoid unrestricted
    # pickle loading for the teammate-supplied artifact.
    return torch.load(checkpoint, map_location="cpu", weights_only=True)


def _make_model(config, checkpoint_state, torch):
    from torch.nn.utils.rnn import pack_padded_sequence

    class BiRNNClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            rnn_class = {"RNN": torch.nn.RNN, "GRU": torch.nn.GRU, "LSTM": torch.nn.LSTM}[config["cell"]]
            self.cell = config["cell"]
            self.emb = torch.nn.Embedding(config["vocab"], config["emb"], padding_idx=0)
            self.rnn = rnn_class(config["emb"], config["hid"], num_layers=config["num_layers"],
                                 bidirectional=True, batch_first=True,
                                 dropout=config["dropout"] if config["num_layers"] > 1 else 0.0)
            self.drop = torch.nn.Dropout(config["dropout"])
            self.fc = torch.nn.Linear(config["hid"] * 2, 1)

        def forward(self, x, lengths):
            embedded = self.drop(self.emb(x))
            packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.rnn(packed)
            if self.cell == "LSTM":
                hidden = hidden[0]
            features = torch.cat([hidden[-2], hidden[-1]], dim=1)
            return self.fc(self.drop(features)).squeeze(1)

    model = BiRNNClassifier()
    model.load_state_dict(checkpoint_state)
    model.eval()
    return model


def _encode_batch(texts, stoi, max_len, torch):
    sequences = [[stoi.get(word, 1) for word in tokenize(text)[:max_len]] or [1] for text in texts]
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    batch = torch.zeros((len(sequences), int(lengths.max())), dtype=torch.long)
    for i, seq in enumerate(sequences):
        batch[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return batch, lengths


def _predict(model, texts, stoi, max_len, torch, batch_size=64):
    output = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch, lengths = _encode_batch(texts[start:start + batch_size], stoi, max_len, torch)
            output.extend(torch.sigmoid(model(batch, lengths)).cpu().numpy().tolist())
    return np.asarray(output, dtype=float)


def load_for_serving(model_dir):
    """Return model, vocabulary and metadata; return None if no checkpoint exists."""
    model_dir = Path(model_dir)
    checkpoint = model_dir / CHECKPOINT_NAME
    vocab_path, meta_path = model_dir / VOCAB_NAME, model_dir / META_NAME
    if not checkpoint.is_file():
        return None

    import torch
    payload = _load_checkpoint(checkpoint, torch)
    config = payload["config"]
    if config.get("max_len") != MAX_LEN:
        raise ValueError(f"Unsupported BiRNN max_len: {config.get('max_len')}")
    with vocab_path.open(encoding="utf-8") as f:
        vocab = json.load(f)
    if len(vocab) != config["vocab"]:
        raise ValueError("BiRNN vocabulary size does not match the checkpoint")
    model = _make_model(config, payload["state_dict"], torch)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {"model": model, "torch": torch, "stoi": {word: i for i, word in enumerate(vocab)},
            "max_len": config["max_len"], "meta": meta}


def predict(model_bundle, texts):
    return _predict(model_bundle["model"], texts, model_bundle["stoi"],
                    model_bundle["max_len"], model_bundle["torch"])


def _score(y_true, probabilities):
    y_pred = (probabilities >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, probabilities)),
            "pr_auc": float(average_precision_score(y_true, probabilities)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
            "confusion": confusion_matrix(y_true, y_pred).tolist()}


def integrate_checkpoint(proc_dir, model_dir, results_dir):
    """Rebuild the matching vocabulary, score the checkpoint on test.csv, and cache it."""
    model_dir, results_dir = Path(model_dir), Path(results_dir)
    checkpoint = model_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        return False

    proc_dir = Path(proc_dir)
    train_path, test_path = proc_dir / "train.csv", proc_dir / "test.csv"
    checkpoint_digest = _file_digest(checkpoint)
    vocab_path, meta_path = model_dir / VOCAB_NAME, model_dir / META_NAME
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta = {}
    metrics_path = model_dir / "metrics.json"
    try:
        current_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        current_metrics = {}
    # The checkpoint has a fixed word-to-id mapping. Build it once from the
    # matching training split, then keep it with the checkpoint across rebuilds.
    if meta.get("checkpoint_digest") != checkpoint_digest or not vocab_path.is_file():
        vocab = _build_vocab(train_path)
        payload = _load_checkpoint(checkpoint, __import__("torch"))
        if len(vocab) != payload["config"].get("vocab"):
            raise ValueError(f"Rebuilt BiRNN vocabulary ({len(vocab)}) does not match checkpoint ({payload['config'].get('vocab')})")
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    vocab_digest = _file_digest(vocab_path)
    test_stat = test_path.stat()
    signature = f"{checkpoint_digest}:{vocab_digest}:{test_stat.st_size}:{test_stat.st_mtime_ns}"
    if (meta.get("signature") == signature
            and MODEL_NAME in current_metrics.get("models", {})):
        return False

    bundle = load_for_serving(model_dir)
    test = pd.read_csv(test_path, usecols=["text_proc", "label"]).dropna(subset=["text_proc", "label"])
    texts = test["text_proc"].astype(str).tolist()
    labels = pd.to_numeric(test["label"], errors="raise").astype(int).to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("BiRNN evaluation requires both classes in test.csv")
    probabilities = predict(bundle, texts)
    score = _score(labels, probabilities)
    score["best_val_acc"] = float(_load_checkpoint(checkpoint, bundle["torch"])["best_val_acc"])

    metrics = current_metrics if isinstance(current_metrics, dict) else {"models": {}}
    metrics.setdefault("models", {})[MODEL_NAME] = score
    metrics.setdefault("extra_models", {})[MODEL_NAME] = {"signature": signature}
    metrics_path.write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "final_results.csv"
    rows = pd.DataFrame({MODEL_NAME: {key: round(score[key], 4) for key in
                           ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc")}}).T
    if results_path.exists():
        old = pd.read_csv(results_path, index_col=0)
        old = old.drop(index=MODEL_NAME, errors="ignore")
        rows = pd.concat([old, rows])
    rows.to_csv(results_path)

    meta_path.write_text(json.dumps({"checkpoint_digest": checkpoint_digest,
                                     "vocab_digest": vocab_digest,
                                     "signature": signature}, indent=2), encoding="utf-8")
    return True
