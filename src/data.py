"""Get the ISOT files and build chronological, title-grouped train/val/test splits."""
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import clean_light, preprocess_heavy

MIN_WORDS, TRAIN_SIZE, TRAIN_VAL_SIZE = 20, 0.70, 0.85
RAW_FILES = ("Fake.csv", "True.csv")
SPLIT_MANIFEST = "split_manifest.json"
SPLIT_STRATEGY = "chronological-title-groups-v1"
TITLE_KEY_RE = re.compile(r"[^a-z0-9]+")
MIRROR = "https://huggingface.co/datasets/genesisqu/fake-real-news/resolve/main/{}"
HELP = ("Could not download the dataset automatically.\n"
        "Download Fake.csv and True.csv from\n"
        "  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
        "put them in {} and run again.")


def class_distribution(labels):
    labels = np.asarray(labels, dtype=int)
    fake_count = int(np.count_nonzero(labels == 1))
    return {
        "real": int(np.count_nonzero(labels == 0)),
        "fake": fake_count,
        "fake_ratio": float(fake_count / len(labels)) if len(labels) else 0.0,
    }


def fingerprint_texts(texts):
    digest = hashlib.sha256()
    for text in texts:
        encoded = str(text).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _valid(path):
    try:
        return path.stat().st_size > 1_000_000 and {"title", "text"} <= set(pd.read_csv(path, nrows=2).columns)
    except Exception:
        return False


def _title_key(title, row_id):
    key = TITLE_KEY_RE.sub(" ", clean_light(str(title)).casefold()).strip()
    return key or f"__empty_title_{row_id}"


def _chronological_title_splits(frame):
    """Keep title variants together and assign whole date groups in chronological order."""
    groups = frame.groupby("title_key", sort=False).agg(
        last_date=("split_date", "max"),
        rows=("label", "size"),
    )
    date_sizes = groups.groupby("last_date")["rows"].sum().sort_index()
    cumulative = date_sizes.cumsum().to_numpy()
    cutoffs = []
    for fraction in (TRAIN_SIZE, TRAIN_VAL_SIZE):
        index = int(np.searchsorted(cumulative, round(len(frame) * fraction), side="left"))
        if index >= len(date_sizes):
            index = len(date_sizes) - 1
        cutoffs.append(date_sizes.index[index])
    if cutoffs[0] >= cutoffs[1]:
        raise ValueError("Not enough distinct publication dates for chronological train/val/test splits.")

    group_split = groups["last_date"].map(
        lambda date: "train" if date <= cutoffs[0] else "val" if date <= cutoffs[1] else "test"
    )
    assignments = frame["title_key"].map(group_split)
    splits = {name: frame.loc[assignments == name].copy() for name in ("train", "val", "test")}
    for name, part in splits.items():
        if part.empty or part["label"].nunique() != 2:
            raise ValueError(
                f"The chronological {name} split must contain both classes; "
                "inspect the dataset dates or use a different dataset."
            )
    return splits, cutoffs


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
    if "date" not in df:
        raise ValueError("Chronological evaluation requires a 'date' column in both raw CSV files.")
    df["split_date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", utc=True)
    invalid_dates = int(df["split_date"].isna().sum())
    if invalid_dates:
        print(f"  excluding {invalid_dates} rows with missing or invalid dates")
        df = df.dropna(subset=["split_date"])
    print(f"  loaded {len(df)} articles; cleaning (removes Reuters datelines, links, boilerplate) ...")
    df["content_clean"] = (df["title"].map(clean_light) + ". " + df["text"].map(clean_light)).str.strip(". ").str.strip()
    n0 = len(df)
    df = df[df["content_clean"].str.split().str.len() >= MIN_WORDS]
    conflict = df.groupby("content_clean")["label"].nunique()
    df = df[~df["content_clean"].isin(conflict[conflict > 1].index)]
    df = df.sort_values("split_date", kind="stable").drop_duplicates(subset="content_clean", keep="last")
    df["title_key"] = [_title_key(title, index) for index, title in zip(df.index, df["title"])]
    title_conflict = df.groupby("title_key")["label"].nunique()
    df = df[~df["title_key"].isin(title_conflict[title_conflict > 1].index)].reset_index(drop=True)
    print(f"  quality filters: {n0} -> {len(df)} rows; lemmatizing (1-3 min) ...")
    df["text_proc"] = df["content_clean"].map(preprocess_heavy)
    df = df[df["text_proc"].str.split().str.len() >= 5].reset_index(drop=True)
    if df.empty or df["label"].nunique() != 2 or df["label"].value_counts().min() < 2:
        raise ValueError("Not enough usable examples from both classes to create stratified train/val/test splits.")
    splits, cutoffs = _chronological_title_splits(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    label_counts = {}
    for name, part in splits.items():
        output = part[["content_clean", "text_proc", "label"]].reset_index(drop=True)
        output.to_csv(out_dir / f"{name}.csv", index=False)
        counts[name] = len(output)
        label_counts[name] = class_distribution(part["label"].to_numpy())
        print(f"  {name:5s} {len(part):6d} rows | fake ratio {part['label'].mean():.3f}")
    (out_dir / SPLIT_MANIFEST).write_text(json.dumps({
        "strategy": SPLIT_STRATEGY,
        "grouped_by": "normalized title",
        "chronological_cutoffs": [cutoff.isoformat() for cutoff in cutoffs],
        "rows": counts,
        "class_distribution": label_counts,
        "excluded_invalid_dates": invalid_dates,
    }, indent=2), encoding="utf-8")


def splits_exist(proc_dir):
    try:
        proc_dir = Path(proc_dir)
        manifest = json.loads((proc_dir / SPLIT_MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("strategy") != SPLIT_STRATEGY:
            return False
        for name in ("train", "val", "test"):
            path = proc_dir / f"{name}.csv"
            if not path.is_file() or path.stat().st_size == 0:
                return False
            frame = pd.read_csv(path)
            if (not {"content_clean", "text_proc", "label"} <= set(frame.columns)
                    or len(frame) != manifest.get("rows", {}).get(name)
                    or frame["label"].nunique() != 2):
                return False
    except (OSError, ValueError, KeyError, pd.errors.ParserError, UnicodeDecodeError):
        return False
    return True
