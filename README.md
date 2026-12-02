# Fake News Detection — Text Preprocessing & Embeddings

This repository contains the **Text Preprocessing** and **Text Embeddings** pipeline for Fake News Detection on the **ISOT Fake News Dataset**.

## Files

- `isot_text_preprocessing.ipynb`: Loads `True.csv` and `Fake.csv`, audits and removes source leakage (`subject`, `date`, `(Reuters)` datelines, boilerplate), filters short/duplicate articles (`44,898 -> 38,587` rows), produces `content_clean` and `text_proc`, runs a TF-IDF + Logistic Regression leakage sanity check, and exports stratified `train/val/test` splits (`70% / 15% / 15%`) to `processed/`.
- `isot_embeddings.ipynb`: Generates and compares four document embedding methods on the processed splits using a unified `StandardScaler + LogisticRegression` classifier, t-SNE visualization, and error analysis.
- `embeddings/results_summary.csv`: Test-set comparison summary across the four embedding methods.

## Results Summary (Test Set)

| Embedding | val_F1 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Word2Vec (mean) | 0.9599 | 0.9592 | 0.9629 | 0.9460 | 0.9544 | 0.9929 | 0.9920 | 0.9177 |
| SBERT (`all-MiniLM-L6-v2`) | 0.9614 | 0.9591 | 0.9666 | 0.9417 | 0.9540 | 0.9924 | 0.9917 | 0.9174 |
| Word2Vec (TF-IDF weighted) | 0.9485 | 0.9484 | 0.9522 | 0.9322 | 0.9421 | 0.9894 | 0.9883 | 0.8957 |
| GloVe 100d (mean) | 0.9212 | 0.9261 | 0.9302 | 0.9038 | 0.9168 | 0.9772 | 0.9745 | 0.8506 |

## How to Run

1. Download the ISOT Fake News Dataset (`Fake.csv` and `True.csv`) from Kaggle (`clmentbisaillon/fake-and-real-news-dataset`) and place them in the project root.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn nltk gensim sentence-transformers
   ```
3. Run `isot_text_preprocessing.ipynb` first, then `isot_embeddings.ipynb`.
   ##LSTM
   | LSTM (learned) | 0.9631 | 0.9632 | 0.9796 | 0.9379 | 0.9583 | 0.9934 | 0.9925 | 0.9261 |
