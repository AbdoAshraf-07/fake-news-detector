"""Content-based retrieval of news articles from the cleaned ISOT dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import clean_light, preprocess_heavy


class NewsRecommender:
    """Rank dataset articles by TF-IDF cosine similarity to a user's query."""

    def __init__(self, processed_dir):
        processed_dir = Path(processed_dir)
        frames = []
        test_articles = None
        required = {"content_clean", "text_proc", "label"}
        for split in ("train", "val", "test"):
            path = processed_dir / f"{split}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Processed dataset split not found: {path}")
            frame = pd.read_csv(path)
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(
                    f"{path.name} is missing required column(s): {', '.join(sorted(missing))}"
                )
            frame = frame[list(required)]
            frames.append(frame)
            if split == "test":
                test_articles = frame.copy()

        articles = pd.concat(frames, ignore_index=True)
        articles["content_clean"] = articles["content_clean"].fillna("").astype(str).str.strip()
        articles["text_proc"] = articles["text_proc"].fillna("").astype(str).str.strip()
        articles["label"] = pd.to_numeric(articles["label"], errors="raise").astype(int)
        articles = articles[
            (articles["content_clean"] != "") & (articles["text_proc"] != "")
        ].drop_duplicates(subset="content_clean").reset_index(drop=True)
        if articles.empty:
            raise ValueError(f"No usable processed news articles found in {processed_dir}")

        self.articles = articles
        test_articles["content_clean"] = test_articles["content_clean"].fillna("").astype(str).str.strip()
        test_articles = test_articles[test_articles["content_clean"] != ""].reset_index(drop=True)
        if test_articles.empty:
            raise ValueError(f"No usable test articles found in {processed_dir}")
        self.test_articles = test_articles
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(articles["text_proc"])

    @property
    def document_count(self):
        return len(self.articles)

    def sample_test_article(self):
        article = self.test_articles.sample(n=1).iloc[0]
        return {"title": "", "text": article["content_clean"]}

    def recommend(self, title, text, limit=5):
        if not 1 <= limit <= 10:
            raise ValueError("The number of recommendations must be between 1 and 10.")

        content = (clean_light(title) + ". " + clean_light(text)).strip(". ").strip()
        processed = preprocess_heavy(content)
        if len(processed.split()) < 5:
            raise ValueError("Text is too short after cleaning. Enter at least a few words.")

        query = self.vectorizer.transform([processed])
        if query.nnz == 0:
            raise ValueError("The input has no terms found in the news dataset.")

        scores = (self.matrix @ query.T).toarray().ravel()
        normalized_query = " ".join(content.casefold().split())
        ranked_indices = np.argsort(-scores, kind="stable")
        results = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                break
            article = self.articles.iloc[int(index)]
            if " ".join(article["content_clean"].casefold().split()) == normalized_query:
                continue
            snippet = article["content_clean"]
            if len(snippet) > 420:
                snippet = snippet[:420].rsplit(" ", 1)[0] + "..."
            results.append({
                "rank": len(results) + 1,
                "similarity": round(score, 4),
                "label": "fake" if article["label"] == 1 else "real",
                "snippet": snippet,
            })
            if len(results) == limit:
                break
        return {"query_words": len(processed.split()), "results": results}
