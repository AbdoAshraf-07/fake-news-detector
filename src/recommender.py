"""Content-based retrieval of news articles from the cleaned ISOT dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import clean_light


class NewsRecommender:
    """Rank dataset articles with lexical TF-IDF and cached Sentence-BERT similarity."""

    def __init__(self, processed_dir, encoder=None, results_dir=None):
        processed_dir = Path(processed_dir)
        frames = []
        embedding_parts = []
        test_articles = None
        required = {"content_clean", "text_proc", "label"}
        self.encoder = encoder
        self.semantic_embeddings = None
        self.semantic_warning = None
        if encoder is not None:
            from src.sbert_svm import load_cached_embeddings

            results_dir = results_dir or processed_dir.parents[1] / "results"
            cached, self.semantic_warning = load_cached_embeddings(processed_dir, results_dir)
        else:
            cached = None
            self.semantic_warning = "Sentence-BERT encoder is unavailable; using lexical ranking only."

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
            frame = frame[["content_clean", "text_proc", "label"]].copy()
            frames.append(frame)
            if cached is not None:
                embedding_parts.append(cached[split])
            if split == "test":
                test_articles = frame.copy()

        articles = pd.concat(frames, ignore_index=True)
        articles["content_clean"] = articles["content_clean"].fillna("").astype(str).str.strip()
        articles["text_proc"] = articles["text_proc"].fillna("").astype(str).str.strip()
        articles["label"] = pd.to_numeric(articles["label"], errors="raise").astype(int)
        keep = (
            articles["content_clean"].ne("")
            & articles["text_proc"].ne("")
            & ~articles["content_clean"].duplicated()
        ).to_numpy()
        articles = articles.loc[keep].reset_index(drop=True)
        if articles.empty:
            raise ValueError(f"No usable processed news articles found in {processed_dir}")

        if cached is not None:
            all_embeddings = np.concatenate(embedding_parts, axis=0)
            if len(all_embeddings) != len(keep):
                raise ValueError("Sentence-BERT cache rows do not match the news article rows.")
            self.semantic_embeddings = all_embeddings[keep]

        self.articles = articles
        test_articles["content_clean"] = test_articles["content_clean"].fillna("").astype(str).str.strip()
        test_articles = test_articles[test_articles["content_clean"] != ""].reset_index(drop=True)
        if test_articles.empty:
            raise ValueError(f"No usable test articles found in {processed_dir}")
        self.test_articles = test_articles
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=100_000,
            sublinear_tf=True, strip_accents="unicode",
        )
        self.matrix = self.vectorizer.fit_transform(articles["content_clean"])
        self.method = (
            "Sentence-BERT + word-bigram TF-IDF"
            if self.semantic_embeddings is not None
            else "word-bigram TF-IDF"
        )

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
        if len(content.split()) < 5:
            raise ValueError("Text is too short after cleaning. Enter at least a few words.")

        query = self.vectorizer.transform([content])
        if query.nnz == 0 and self.semantic_embeddings is None:
            raise ValueError("The input has no terms found in the news dataset.")

        lexical_scores = (self.matrix @ query.T).toarray().ravel()
        semantic_scores = None
        if self.semantic_embeddings is not None:
            query_embedding = self.encoder.encode(
                [content],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            semantic_scores = np.clip(
                self.semantic_embeddings @ np.asarray(query_embedding, dtype=np.float32)[0],
                0.0,
                1.0,
            )
            scores = 0.4 * lexical_scores + 0.6 * semantic_scores
        else:
            scores = lexical_scores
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
                "lexical_similarity": round(float(lexical_scores[index]), 4),
                "semantic_similarity": (
                    round(float(semantic_scores[index]), 4) if semantic_scores is not None else None
                ),
                "label": "fake" if article["label"] == 1 else "real",
                "snippet": snippet,
            })
            if len(results) == limit:
                break
        return {
            "query_words": len(content.split()),
            "method": self.method,
            "warning": self.semantic_warning,
            "results": results,
        }
