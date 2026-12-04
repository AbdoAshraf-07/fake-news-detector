import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_light, preprocess_heavy
from src.encoding import build_vocab, encode
from src.demo_data import make_demo
from src import data
from webapp.server import create_app


def test_cleaning_removes_source_leak():
    assert "reuters" not in clean_light("WASHINGTON (Reuters) - The Senate voted.").lower()
    assert preprocess_heavy("The U.S. isn't ready; they're voting on 3 bills.") == "usa not ready vote bill"


def test_encoding_pads_right_and_truncates():
    stoi = {w: i for i, w in enumerate(build_vocab(["a b c", "a b"], 10))}
    X = encode(["a b zzz", "a " * 10], stoi, max_len=4)
    assert X[0].tolist() == [stoi["a"], stoi["b"], 1, 0] and X.shape == (2, 4) and X[1].tolist() == [stoi["a"]] * 4


def test_splits_are_stratified_and_disjoint(tmp_path):
    make_demo(tmp_path / "raw", n=200)
    data.build_splits(tmp_path / "raw", tmp_path / "proc")
    import pandas as pd
    tr, va, te = (pd.read_csv(tmp_path / "proc" / f"{n}.csv") for n in ("train", "val", "test"))
    assert abs(len(tr) / (len(tr) + len(va) + len(te)) - 0.7) < 0.02
    assert not set(tr.content_clean) & set(te.content_clean)
    assert not tr.content_clean.str.contains("Reuters").any()


def test_api_without_models(tmp_path):
    c = create_app(tmp_path).test_client()
    assert c.get("/api/health").json["model_loaded"] is False
    assert c.post("/api/predict", json={"text": "hello"}).status_code == 503


def test_api_loads_pickle_baseline(tmp_path):
    import pickle
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = [
        "officials announced new public transportation policy today",
        "the government confirmed new transit plans this week",
        "secret aliens control every government and market",
        "miracle cure secretly replaces all public health services",
    ]
    labels = [0, 0, 1, 1]
    vec = TfidfVectorizer().fit(texts)
    lr = LogisticRegression().fit(vec.transform(texts), labels)
    with open(tmp_path / "baseline.pkl", "wb") as f:
        pickle.dump({"vec": vec, "lr": lr}, f)

    c = create_app(tmp_path).test_client()
    assert c.get("/api/health").json["baseline"] is True
    result = c.post("/api/predict", json={
        "title": "Local update",
        "text": "The government announced new public transportation plans after a public meeting today.",
    })
    assert result.status_code == 200
    assert result.json["primary"] == "TF-IDF + Logistic Regression"
