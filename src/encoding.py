"""Text encoders shared by model training, prediction, and news retrieval."""
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

VOCAB_SIZE, MAX_LEN = 12000, 300


def build_vocab(texts, size=VOCAB_SIZE):
    counts = Counter(w for t in texts for w in t.split())
    return ["", "[UNK]"] + [w for w, _ in counts.most_common(size - 2)]


def build_text_encoder(min_df=2, word_features=80000, char_features=80000):
    """Build a regularized-friendly lexical encoder with word and character views."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=word_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=np.float32,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=max(2, min_df),
                    max_features=char_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=False,
                    dtype=np.float32,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": 0.6},
        n_jobs=1,
    )


def encode(texts, stoi, max_len=MAX_LEN):
    """Right-padded IDs for the compact LSTM; long articles keep their first tokens."""
    X = np.zeros((len(texts), max_len), dtype="int32")
    for i, t in enumerate(texts):
        ids = [stoi.get(w, 1) for w in t.split()][:max_len]
        X[i, : len(ids)] = ids
    return X
