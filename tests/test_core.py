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
