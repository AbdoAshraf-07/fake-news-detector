import sys
from pathlib import Path
import pytest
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
    assert c.post("/api/predict", data="[]", content_type="application/json").status_code == 400


def test_predict_uses_birnn_when_it_is_the_only_model(tmp_path, monkeypatch):
    from webapp import predictor as predictor_module

    monkeypatch.setattr(predictor_module, "clean_light", lambda text: text)
    monkeypatch.setattr(predictor_module, "preprocess_heavy", lambda text: "one two three four five six")
    monkeypatch.setattr("src.birnn.predict", lambda bundle, texts: [0.8])
    pred = predictor_module.Predictor(tmp_path)
    pred.birnn = object()
    pred.birnn_bundle = {}

    result = pred.predict("", "article text")

    assert result["primary"] == "BiRNN"
    assert result["label"] == "fake"


def test_splits_exist_rejects_invalid_csv(tmp_path):
    import pandas as pd
    for name in ("train", "val", "test"):
        pd.DataFrame({"wrong": ["value"]}).to_csv(tmp_path / f"{name}.csv", index=False)
    assert data.splits_exist(tmp_path) is False


def test_app_does_not_open_browser_by_default(monkeypatch, tmp_path):
    import app as launcher
    from src import data, train

    class StopServer(Exception):
        pass

    class StubApp:
        def run(self, **kwargs):
            assert kwargs["port"] == 5057
            raise StopServer

    timer = lambda *args, **kwargs: pytest.fail("Browser timer should not be started")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(data, "ensure_raw", lambda path: None)
    monkeypatch.setattr(data, "splits_exist", lambda path: True)
    monkeypatch.setattr(train, "is_trained", lambda path: True)
    monkeypatch.setattr("webapp.server.create_app", lambda path: StubApp())
    monkeypatch.setattr(launcher.threading, "Timer", timer)
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: pytest.fail("Browser should not open"))
    monkeypatch.setattr(sys, "argv", ["app.py"])

    with pytest.raises(StopServer):
        launcher.main()
