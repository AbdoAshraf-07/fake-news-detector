"""Token -> id encoding used by BOTH training and the web app, so they can never drift apart."""
from collections import Counter
import numpy as np

VOCAB_SIZE, MAX_LEN = 20000, 300


def build_vocab(texts, size=VOCAB_SIZE):
    counts = Counter(w for t in texts for w in t.split())
    return ["", "[UNK]"] + [w for w, _ in counts.most_common(size - 2)]   # 0 = pad, 1 = unknown


def encode(texts, stoi, max_len=MAX_LEN):
    """Right-padded ids; long articles keep their first max_len tokens."""
    X = np.zeros((len(texts), max_len), dtype="int32")
    for i, t in enumerate(texts):
        ids = [stoi.get(w, 1) for w in t.split()][:max_len]
        X[i, : len(ids)] = ids
    return X
