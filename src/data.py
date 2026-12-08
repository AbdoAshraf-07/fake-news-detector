"""Get the ISOT files and build leakage-free train/val/test splits (same logic as notebook 01)."""
import shutil, urllib.request
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import clean_light, preprocess_heavy

SEED, MIN_WORDS, TEST_SIZE, VAL_SIZE = 42, 20, 0.15, 0.15
RAW_FILES = ("Fake.csv", "True.csv")
MIRROR = "https://huggingface.co/datasets/genesisqu/fake-real-news/resolve/main/{}"
HELP = ("Could not download the dataset automatically.\n"
        "Download Fake.csv and True.csv from\n"
        "  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
        "put them in {} and run again.")


def _valid(path):
    try:
        return path.stat().st_size > 1_000_000 and {"title", "text"} <= set(pd.read_csv(path, nrows=2).columns)
    except Exception:
        return False


def ensure_raw(raw_dir):
    raw_dir = Path(raw_dir); raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in RAW_FILES if not _valid(raw_dir / f)]
    if not missing:
        return print("  raw files found:", raw_dir)
    try:                                              # 1) Kaggle (public dataset, no login needed)
        import kagglehub
        print("  downloading from Kaggle ...")
        folder = Path(kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset"))
        for f in missing:
            shutil.copy(next(folder.rglob(f)), raw_dir / f)
    except Exception as e:
        print(f"  Kaggle download failed ({type(e).__name__}), trying mirror ...")
        for f in missing:                             # 2) public mirror
            try:
                urllib.request.urlretrieve(MIRROR.format(f), raw_dir / f)
            except Exception as e2:
                (raw_dir / f).unlink(missing_ok=True)
                raise SystemExit(f"{f}: {type(e2).__name__}\n" + HELP.format(raw_dir))
    bad = [f for f in RAW_FILES if not _valid(raw_dir / f)]
    if bad:
        raise SystemExit(f"Downloaded files look invalid: {bad}\n" + HELP.format(raw_dir))


def build_splits(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    try:
        true_df, fake_df = pd.read_csv(raw_dir / "True.csv"), pd.read_csv(raw_dir / "Fake.csv")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read the raw dataset in {raw_dir}: {exc}") from exc
    for filename, frame in (("True.csv", true_df), ("Fake.csv", fake_df)):
        missing = {"title", "text"} - set(frame.columns)
        if missing:
            raise ValueError(f"{filename} is missing required column(s): {', '.join(sorted(missing))}")
    true_df["label"], fake_df["label"] = 0, 1
    df = pd.concat([true_df, fake_df], ignore_index=True)
    for c in ("title", "text"):
        df[c] = df[c].fillna("").astype(str)
    print(f"  loaded {len(df)} articles; cleaning (removes Reuters datelines, links, boilerplate) ...")
    df["content_clean"] = (df["title"].map(clean_light) + ". " + df["text"].map(clean_light)).str.strip(". ").str.strip()
    n0 = len(df)
    df = df[df["content_clean"].str.split().str.len() >= MIN_WORDS]
    conflict = df.groupby("content_clean")["label"].nunique()
    df = df[~df["content_clean"].isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates(subset="content_clean").reset_index(drop=True)
    print(f"  quality filters: {n0} -> {len(df)} rows; lemmatizing (1-3 min) ...")
    df["text_proc"] = df["content_clean"].map(preprocess_heavy)
    df = df[df["text_proc"].str.split().str.len() >= 5].reset_index(drop=True)
    if df.empty or df["label"].nunique() != 2 or df["label"].value_counts().min() < 2:
        raise ValueError("Not enough usable examples from both classes to create stratified train/val/test splits.")
    cols = ["content_clean", "text_proc", "label"]
    tv, test = train_test_split(df[cols], test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)
    train, val = train_test_split(tv, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=tv["label"], random_state=SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.reset_index(drop=True).to_csv(out_dir / f"{name}.csv", index=False)
        print(f"  {name:5s} {len(part):6d} rows | fake ratio {part['label'].mean():.3f}")


def splits_exist(proc_dir):
    try:
        for name in ("train", "val", "test"):
            path = Path(proc_dir) / f"{name}.csv"
            if not path.is_file() or path.stat().st_size == 0:
                return False
            frame = pd.read_csv(path, nrows=2)
            if not {"text_proc", "label"} <= set(frame.columns):
                return False
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    return True
