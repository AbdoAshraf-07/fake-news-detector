"""Synthetic ISOT-shaped files for --demo. The resulting model is NOT real; it only proves the pipeline runs."""
import random
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

REAL = "committee minister statement spokesman parliament budget officials agency talks negotiations policy talks security report lawmakers court ministry".split()
FAKE = "shocking exposed elites media hiding wake share corrupt rigged truth patriots disgrace secret outrage banned conspiracy".split()
NEUTRAL = "president government country people election trump said vote state city week news house group plan year".split()


def _article(rng, pool, n=7):
    sents = [" ".join(rng.choices(pool, k=3) + rng.choices(NEUTRAL, k=7)).capitalize() + "." for _ in range(n)]
    return " ".join(sents)


def make_demo(raw_dir, n=600, seed=42):
    rng, raw_dir = random.Random(seed), Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = lambda pool, prefix: [{
        "title": " ".join(rng.choices(pool + NEUTRAL, k=6)).capitalize(),
        "text": prefix + _article(rng, pool), "subject": "news",
        "date": (datetime(2016, 1, 1) + timedelta(days=rng.randrange(730))).strftime("%B %d, %Y")
    } for _ in range(n)]
    pd.DataFrame(rows(REAL, "WASHINGTON (Reuters) - ")).to_csv(raw_dir / "True.csv", index=False)
    pd.DataFrame(rows(FAKE, "")).to_csv(raw_dir / "Fake.csv", index=False)
