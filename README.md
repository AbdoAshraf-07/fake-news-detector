# Fake News Detector (ISOT)

End-to-end fake news detection on the ISOT dataset: leakage-aware preprocessing, embedding and RNN experiments,
a trained LSTM, a TF-IDF baseline, SBERT + SVM, and a web app. **One command runs everything:**

```bash
pip install -r requirements.txt     # Python 3.10 - 3.12
python app.py
```

`python app.py` will: (1) get `Fake.csv` / `True.csv` (uses `data/raw/` if present, otherwise downloads them),
(2) clean the text and build chronological, title-grouped train/validation/test splits, (3) train the LSTM and
word/character TF-IDF baseline, train SBERT + SVM, and evaluate each model on the held-out test set,
(4) start the web app at http://127.0.0.1:5057 without opening a browser tab.
Open that URL in your existing tab. Add `--open-browser` only if you want Python to launch a browser.
Existing outputs are reused only when they match the current split manifest and text fingerprints.
The first startup can take a few minutes while the recommendation index is built.
The TF-IDF baseline is stored as `models/baseline.pkl`; the LSTM stays in Keras' native
`models/lstm_model.keras` format. Only load pickle/joblib model files from a trusted source.

| Command | What it does |
|---|---|
| `python app.py` | full pipeline, evaluates all available models, then starts the app |
| `python app.py --demo` | 1-minute check on synthetic data (kept in `demo_run/`, the UI shows a demo banner, scores are meaningless) |
| `python app.py --retrain --epochs 15` | train again (e.g. more epochs) |
| `python -m src.sbert_svm --reuse-existing-embeddings` | train and evaluate calibrated SVM on the existing SBERT vectors |
| `python app.py --rebuild-data` | redo cleaning and splits |
| `python app.py --open-browser` | open the app in your default browser |
| `python app.py --port 8000` | run on another port without opening a browser |
| `python app.py --no-serve` | prepare data and train only |
| `python -m pytest tests` | unit tests |

On the current machine, the full CPU run took about 7 minutes for the LSTM; first-time SBERT
embedding generation adds several more minutes. Timing depends on hardware and whether the verified
embedding cache already exists.

## Run all research notebooks
The `python app.py` pipeline does not run the comparison notebooks. To execute the notebooks manually, open
`notebooks/` in VS Code and use **Run All** in this order: 01, 02, 03, 04. Notebook 02 downloads GloVe and SBERT
weights when enabled; Notebook 03 trains several RNN models. Run `python app.py` afterward to build the final
serving models and start the web app.

## If the dataset download fails
Download `Fake.csv` and `True.csv` from
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset, put them in `data/raw/`, and run `python app.py` again.

## Structure
```
app.py                   one-command pipeline, Flask API, and model prediction
index.html               complete UI (HTML, CSS, and JavaScript in one file)
src/preprocessing.py     cleaning (removes Reuters datelines, links, boilerplate to avoid label leakage)
src/data.py              dataset download + chronological, title-grouped splits
src/encoding.py          word/character TF-IDF and LSTM token encoding
src/train.py             regularized LSTM + TF-IDF/LogReg training, metrics, plots
src/demo_data.py         synthetic data for --demo
src/birnn.py             retained team-model loader (not loaded by the web app)
src/recommender.py       hybrid TF-IDF/SBERT recommendations and random test samples
src/sbert_svm.py         SBERT + SVM training and prediction
notebooks/               the four team/model notebooks retained from the ZIP
research_paper/          2026 paper replication, notebook, and comparison results
data/  models/  results/ generated files (big files are git-ignored)
tests/                   unit tests
```

The four team notebooks and `research_paper/` are retained because they contain the team's experiments and the
2026 research-bonus replication/results. The extra standalone BiRNN notebook was removed; its existing
checkpoint/metrics are retained, but the web app does not load or display BiRNN. The separate `src/` modules
are active pipeline components; the old ZIP is a simpler snapshot and does not include all current serving
and research features.

## What the app shows
Verdicts from the LSTM, SBERT + SVM, and the baseline, a warning when they disagree,
the words that pushed the baseline toward fake or real, and held-out test-set metrics for each available model.
Use **Load random test article** to fill the form with an article from the held-out test split. **Find similar news**
gets a ranked list of cleaned ISOT articles using word-bigram TF-IDF and, when a verified cache is available,
Sentence-BERT similarity. This is content-based retrieval; the displayed real/fake labels are dataset labels,
not a fact-check, and match scores are not probabilities.
Collaborative filtering is not used because this dataset has no user-item ratings or interaction history.

## API
- `GET /api/health`, `GET /api/metrics`, `GET /api/sample`
- `POST /api/predict` with `{"title": "...", "text": "..."}` returns the verdict, per-model probabilities and top words
- `POST /api/recommendations` with `{"title": "...", "text": "..."}` returns up to five similar dataset articles,
  with ranking method and lexical/semantic score details where available

The split groups normalized duplicate headlines and assigns date groups chronologically; exact 70/15/15 sizes
are approximate. Model selection, thresholds, and calibration use validation data only. The test set is held out
for final reporting. This reduces common leakage and tuning errors, but cannot eliminate overfitting or prove
performance on publishers or datasets not represented in ISOT.

## Embedding experiments (test set, from notebook 02)
| Embedding | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|
| Word2Vec (mean) | 0.9592 | 0.9544 | 0.9929 | 0.9177 |
| SBERT (all-MiniLM-L6-v2) | 0.9591 | 0.9540 | 0.9924 | 0.9174 |
| SBERT + SVM (all-MiniLM-L6-v2) | 0.9591 | 0.9541 | 0.9925 | 0.9173 |
| Word2Vec (TF-IDF weighted) | 0.9484 | 0.9421 | 0.9894 | 0.8957 |
| GloVe 100d (mean) | 0.9261 | 0.9168 | 0.9772 | 0.8506 |

LSTM, baseline, and SBERT + SVM results are written to `results/final_results.csv`
and `models/metrics.json`. The SBERT-SVM training command selects scaling, regularization, and its
fake-news decision threshold on the validation split, then evaluates once on the held-out test split.
It saves `models/sbert_svm.joblib`; the web app loads it when present. The first run without
`--reuse-existing-embeddings` encodes the articles with `all-MiniLM-L6-v2` (network access may be
needed once). Reuse the legacy `.npy` vectors only when they were produced from the current splits.

## Research paper (2026)
The paper replication and its comparison against our SVM improvement use a separate 60/20/20 protocol.
See the [replication notes](./research_paper/README.md) and
[research notebook](./research_paper/notebooks/05_research_paper_2026.ipynb). These scores are not directly
comparable to the project's 70/15/15 results above, and they do not establish cross-dataset performance.

## Limits
ISOT is easy: real articles come from Reuters, fake ones from flagged sites, so the classes differ in topic and style.
High scores here do not mean the models detect falsehood in general. The models score writing style and do not check facts.
