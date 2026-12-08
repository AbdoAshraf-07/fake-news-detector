# Fake News Detector (ISOT)

End-to-end fake news detection on the ISOT dataset: leakage-aware preprocessing, embedding and RNN experiments,
a trained LSTM, the team's PyTorch BiRNN, a TF-IDF baseline, and a web app. **One command runs everything:**

```bash
pip install -r requirements.txt     # Python 3.10 - 3.12
python app.py
```

`python app.py` will: (1) get `Fake.csv` / `True.csv` (uses `data/raw/` if present, otherwise downloads them),
(2) clean the text and build train/val/test splits, (3) train the LSTM and the baseline and evaluate both on the test set,
(4) start the web app at http://127.0.0.1:5057 without opening a browser tab.
Open that URL in your existing tab. Add `--open-browser` only if you want Python to launch a browser.
Every step is skipped when its output already exists, so the next run starts the app in seconds.
The TF-IDF baseline is stored as `models/baseline.pkl`; the LSTM stays in Keras' native
`models/lstm_model.keras` format, and the BiRNN checkpoint is `models/best_model.pt.zip`.
The pipeline rebuilds its matching vocabulary from `data/processed/train.csv` and evaluates it on
`test.csv` before serving. PyTorch loads the state-dict checkpoint with restricted weights-only loading.
Only load the pickle file from a trusted source.

| Command | What it does |
|---|---|
| `python app.py` | full pipeline, evaluates all available models, then starts the app |
| `python app.py --demo` | 1-minute check on synthetic data (kept in `demo_run/`, the UI shows a demo banner, scores are meaningless) |
| `python app.py --retrain --epochs 15` | train again (e.g. more epochs) |
| `python app.py --rebuild-data` | redo cleaning and splits |
| `python app.py --open-browser` | open the app in your default browser |
| `python app.py --port 8000` | run on another port without opening a browser |
| `python app.py --no-serve` | prepare data and train only |
| `python -m pytest tests` | unit tests |

Training the LSTM on CPU takes roughly 15-40 minutes on the full dataset (a GPU is much faster).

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
app.py                   one-command pipeline + server
src/preprocessing.py     cleaning (removes Reuters datelines, links, boilerplate to avoid label leakage)
src/data.py              dataset download + stratified 70/15/15 splits
src/encoding.py          vocabulary + token ids (used by training AND serving)
src/train.py             LSTM + TF-IDF/LogReg training, metrics, plots
webapp/                  Flask API (server.py, predictor.py) and UI (static/: html, css, js)
notebooks/               01 preprocessing, 02 embeddings, 03 RNN, 04 LSTM (experiments and analysis)
data/  models/  results/ generated files (big files are git-ignored)
tests/                   unit tests
```

## What the app shows
Verdicts from the LSTM, the BiRNN, and the baseline, a warning when they disagree, the words that pushed the
baseline toward fake or real, and held-out test-set metrics for each available model.

## API
- `GET /api/health`, `GET /api/metrics`
- `POST /api/predict` with `{"title": "...", "text": "..."}` returns the verdict, per-model probabilities and top words

## Embedding experiments (test set, from notebook 02)
| Embedding | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|
| Word2Vec (mean) | 0.9592 | 0.9544 | 0.9929 | 0.9177 |
| SBERT (all-MiniLM-L6-v2) | 0.9591 | 0.9540 | 0.9924 | 0.9174 |
| Word2Vec (TF-IDF weighted) | 0.9484 | 0.9421 | 0.9894 | 0.8957 |
| GloVe 100d (mean) | 0.9261 | 0.9168 | 0.9772 | 0.8506 |

LSTM, BiRNN, and baseline results are written to `results/final_results.csv` and `models/metrics.json`.

## Limits
ISOT is easy: real articles come from Reuters, fake ones from flagged sites, so the classes differ in topic and style.
High scores here do not mean the models detect falsehood in general. The models score writing style and do not check facts.
