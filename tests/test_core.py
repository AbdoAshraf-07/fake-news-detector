import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_light, preprocess_heavy
from src.encoding import build_text_encoder, build_vocab, encode
from src.demo_data import make_demo
from src import data
from app import Predictor, create_app


def test_cleaning_removes_source_leak():
    assert "reuters" not in clean_light("WASHINGTON (Reuters) - The Senate voted.").lower()
    assert preprocess_heavy("The U.S. isn't ready; they're voting on 3 bills.") == "usa not ready vote bill"


def test_encoding_pads_right_and_truncates():
    stoi = {w: i for i, w in enumerate(build_vocab(["a b c", "a b"], 10))}
    X = encode(["a b zzz", "a " * 10], stoi, max_len=4)
    assert X[0].tolist() == [stoi["a"], stoi["b"], 1, 0] and X.shape == (2, 4) and X[1].tolist() == [stoi["a"]] * 4


def test_hybrid_text_encoder_has_word_and_character_features():
    encoder = build_text_encoder(min_df=1, word_features=200, char_features=200)
    matrix = encoder.fit_transform([
        "Official report: new transit route approved today.",
        "Official report: transit route opens next week.",
        "Shocking claim about a hidden medical cure.",
        "Shocking claim says secret medicine works instantly.",
    ])
    names = encoder.get_feature_names_out()

    assert matrix.shape[0] == 4
    assert any(name.startswith("word__") for name in names)
    assert any(name.startswith("char__") for name in names)


def test_class_distribution_reports_both_classes_and_imbalance():
    assert data.class_distribution([0, 0, 1]) == {
        "real": 2, "fake": 1, "fake_ratio": pytest.approx(1 / 3)
    }


def test_trained_artifacts_must_match_current_split_texts(tmp_path):
    import json
    import pandas as pd
    from src import train

    proc = tmp_path / "processed"
    model_dir = tmp_path / "models"
    proc.mkdir()
    model_dir.mkdir()
    for split in ("train", "val", "test"):
        pd.DataFrame({
            "content_clean": [f"{split} first article", f"{split} second article"],
            "label": [0, 1],
        }).to_csv(proc / f"{split}.csv", index=False)
    for artifact in train.ARTIFACTS:
        path = model_dir / artifact
        if artifact == "metrics.json":
            fingerprints = {
                split: train.fingerprint_texts(
                    pd.read_csv(proc / f"{split}.csv")["content_clean"]
                )
                for split in ("train", "val", "test")
            }
            path.write_text(json.dumps({"split_fingerprints": fingerprints}), encoding="utf-8")
        else:
            path.write_bytes(b"trained")

    assert train.is_trained(model_dir, proc) is True
    frame = pd.read_csv(proc / "test.csv")
    frame.loc[0, "content_clean"] = "changed after training"
    frame.to_csv(proc / "test.csv", index=False)
    assert train.is_trained(model_dir, proc) is False


def test_splits_are_chronological_title_grouped_and_disjoint(tmp_path):
    make_demo(tmp_path / "raw", n=200)
    data.build_splits(tmp_path / "raw", tmp_path / "proc")
    import pandas as pd
    tr, va, te = (pd.read_csv(tmp_path / "proc" / f"{n}.csv") for n in ("train", "val", "test"))
    assert abs(len(tr) / (len(tr) + len(va) + len(te)) - 0.7) < 0.02
    assert not set(tr.content_clean) & set(te.content_clean)
    assert not tr.content_clean.str.contains("Reuters").any()
    assert data.splits_exist(tmp_path / "proc")
    assert (tmp_path / "proc" / data.SPLIT_MANIFEST).is_file()
    import json
    manifest = json.loads((tmp_path / "proc" / data.SPLIT_MANIFEST).read_text(encoding="utf-8"))
    assert set(manifest["class_distribution"]) == {"train", "val", "test"}


def test_title_group_split_never_separates_duplicate_headlines():
    import pandas as pd

    rows = [
        {"title_key": f"story-{index}", "split_date": pd.Timestamp("2016-01-01") + pd.Timedelta(days=index),
         "label": index % 2, "text": f"article {index}"}
        for index in range(60)
    ]
    rows.append({
        "title_key": "story-0",
        "split_date": pd.Timestamp("2018-01-01"),
        "label": 0,
        "text": "later version",
    })

    splits, _ = data._chronological_title_splits(pd.DataFrame(rows))
    title_sets = {name: set(frame.title_key) for name, frame in splits.items()}

    assert not title_sets["train"] & title_sets["val"]
    assert not title_sets["train"] & title_sets["test"]
    assert not title_sets["val"] & title_sets["test"]
    assert "story-0" in title_sets["test"]


def test_api_without_models(tmp_path):
    c = create_app(tmp_path).test_client()
    health = c.get("/api/health").json
    assert health["model_loaded"] is False
    assert "birnn" not in health
    assert c.post("/api/predict", json={"text": "hello"}).status_code == 503


def test_homepage_serves_self_contained_ui(tmp_path):
    response = create_app(tmp_path).test_client().get("/")

    assert response.status_code == 200
    assert b"<style>" in response.data
    assert b"<script>" in response.data
    assert b"app.js" not in response.data
    assert b"style.css" not in response.data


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


def test_content_based_recommendations_rank_cleaned_articles(tmp_path):
    import pandas as pd
    from src.recommender import NewsRecommender

    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    frames = {
        "train": [
            ("City council approves public transit plan after meeting", "city council approve public transit plan public meeting", 0),
            ("Government unveils public transport funding policy", "government unveil public transport fund policy", 0),
        ],
        "val": [
            ("New bus routes announced by local officials", "new bus route announce local official", 0),
        ],
        "test": [
            ("Aliens secretly control every major world government", "alien secretly control every major world government", 1),
        ],
    }
    for split, rows in frames.items():
        pd.DataFrame(rows, columns=["content_clean", "text_proc", "label"]).to_csv(
            proc / f"{split}.csv", index=False
        )

    recommender = NewsRecommender(proc)
    result = recommender.recommend(
        "City council transit update",
        "Officials announced a public transportation plan after a meeting with local leaders.",
    )

    assert recommender.document_count == 4
    assert result["results"][0]["label"] == "real"
    assert "transit" in result["results"][0]["snippet"].lower()
    assert all(item["similarity"] > 0 for item in result["results"])
    assert result["method"] == "word-bigram TF-IDF"


def test_hybrid_recommender_uses_semantic_and_lexical_signals(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from src.recommender import NewsRecommender

    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    frames = {
        "train": [
            ("City transit bus route planning council report today", "city transit bus route planning council report today", 0),
            ("Doctors discuss new vaccine and hospital research today", "doctor discuss new vaccine hospital research today", 1),
        ],
        "val": [
            ("City transit routes receive fresh public funding", "city transit route receive fresh public funding", 0),
        ],
        "test": [
            ("Officials review another city transit route", "official review another city transit route", 0),
        ],
    }
    for split, rows in frames.items():
        pd.DataFrame(rows, columns=["content_clean", "text_proc", "label"]).to_csv(
            proc / f"{split}.csv", index=False
        )

    cached = {
        "train": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "val": np.array([[1.0, 0.0]], dtype=np.float32),
        "test": np.array([[1.0, 0.0]], dtype=np.float32),
    }
    monkeypatch.setattr("src.sbert_svm.load_cached_embeddings", lambda *_: (cached, None))

    class Encoder:
        def encode(self, texts, **kwargs):
            return np.array([[0.0, 1.0]], dtype=np.float32)

    recommender = NewsRecommender(proc, encoder=Encoder(), results_dir=tmp_path)
    result = recommender.recommend("", "City transit bus route planning council report today")

    assert result["method"] == "Sentence-BERT + word-bigram TF-IDF"
    assert result["results"][0]["semantic_similarity"] == 1.0
    assert "vaccine" in result["results"][0]["snippet"].lower()


def test_recommendations_endpoint_is_independent_of_classifier(tmp_path):
    import pandas as pd

    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    for split, content in (
        ("train", [("Public officials announce new transit policy", "public official announce new transit policy", 0),
                   ("City leaders discuss bus routes", "city leader discuss bus route", 0)]),
        ("val", [("Government updates public transport plans", "government update public transport plan", 0)]),
        ("test", [("New local transit funding approved", "new local transit fund approve", 0)]),
    ):
        pd.DataFrame(content, columns=["content_clean", "text_proc", "label"]).to_csv(
            proc / f"{split}.csv", index=False
        )

    client = create_app(tmp_path / "models").test_client()
    response = client.post("/api/recommendations", json={
        "title": "Public transit update",
        "text": "Officials announced new plans for city transportation after a council meeting.",
    })

    assert response.status_code == 200
    assert response.json["results"]
    assert client.get("/api/health").json["recommendations_available"] is True


def test_random_sample_endpoint_uses_only_test_split(tmp_path):
    import pandas as pd

    proc = tmp_path / "data" / "processed"
    proc.mkdir(parents=True)
    splits = {
        "train": [("Training article about the economy", "training article economy", 0)],
        "val": [("Validation article about science", "validation article science", 0)],
        "test": [
            ("Held out test story about elections", "held test story election", 1),
            ("Another unseen test report from officials", "unseen test report official", 0),
        ],
    }
    for split, rows in splits.items():
        pd.DataFrame(rows, columns=["content_clean", "text_proc", "label"]).to_csv(
            proc / f"{split}.csv", index=False
        )

    client = create_app(tmp_path / "models").test_client()
    response = client.get("/api/sample")

    assert response.status_code == 200
    assert response.json["title"] == ""
    assert response.json["text"] in {row[0] for row in splits["test"]}
    assert response.json["text"] not in {row[0] for row in splits["train"] + splits["val"]}


def test_predictor_ignores_birnn_checkpoint_and_metrics(tmp_path):
    import json

    (tmp_path / "best_model.pt.zip").touch()
    (tmp_path / "metrics.json").write_text(json.dumps({
        "models": {"BiRNN": {"f1": 0.9}, "LSTM": {"f1": 0.8}},
        "extra_models": {"BiRNN": {"signature": "old"}},
    }), encoding="utf-8")

    predictor = Predictor(tmp_path)

    assert not hasattr(predictor, "birnn")
    assert "BiRNN" not in predictor.metrics["models"]
    assert "BiRNN" not in predictor.metrics["extra_models"]


def test_predict_uses_sbert_svm_when_it_is_the_only_model(tmp_path, monkeypatch):
    import app as predictor_module

    class Encoder:
        def encode(self, texts, **kwargs):
            assert texts == ["A cleaned title. A cleaned article with enough words to classify"]
            return [[0.1, 0.2]]

    class Estimator:
        def predict_proba(self, embeddings):
            assert embeddings == [[0.1, 0.2]]
            return [[0.48, 0.52]]

    monkeypatch.setattr(predictor_module, "clean_light", lambda text: text)
    monkeypatch.setattr(predictor_module, "preprocess_heavy", lambda text: "one two three four five six")
    monkeypatch.setattr(
        "src.sbert_svm.load_for_serving",
        lambda model_dir: {
            "encoder": Encoder(),
            "estimator": Estimator(),
            "threshold": 0.55,
        },
    )
    (tmp_path / "sbert_svm.joblib").touch()
    predictor = predictor_module.Predictor(tmp_path)
    result = predictor.predict("A cleaned title", "A cleaned article with enough words to classify.")

    assert result["primary"] == "SBERT + SVM"
    assert result["label"] == "real"
    assert result["models"]["SBERT + SVM"]["threshold"] == 0.55


def test_splits_exist_rejects_invalid_csv(tmp_path):
    import pandas as pd
    for name in ("train", "val", "test"):
        pd.DataFrame({"wrong": ["value"]}).to_csv(tmp_path / f"{name}.csv", index=False)
    assert data.splits_exist(tmp_path) is False


def test_app_does_not_open_browser_by_default(monkeypatch, tmp_path):
    import app as launcher
    from src import data, sbert_svm, train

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
    monkeypatch.setattr(train, "is_trained", lambda model_dir, proc_dir: True)
    monkeypatch.setattr(sbert_svm, "is_trained_for_splits", lambda model_dir, proc_dir: True)
    monkeypatch.setattr(launcher, "create_app", lambda path: StubApp())
    monkeypatch.setattr(launcher.threading, "Timer", timer)
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url: pytest.fail("Browser should not open"))
    monkeypatch.setattr(sys, "argv", ["app.py"])

    with pytest.raises(StopServer):
        launcher.main()
