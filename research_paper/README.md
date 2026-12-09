# research_paper/ - 2026 paper, our replication, and our improvement (for the bonus)

Everything about the research paper lives here. **No file outside this folder was changed** (except one pointer line in the root README).

| Path | What it is |
|---|---|
| `paper/PAPER_2026_SUMMARY.md` | The paper (Dell'Oglio et al., *Information Sciences* 2026, arXiv:2603.25501), its protocol, how its model families map to our project |
| `paper_replication.py` | Script: paper's ISOT pipeline on our data (60/20/20 split) + our improvement + significance tests |
| `notebooks/05_research_paper_2026.ipynb` | Executed notebook that presents everything (loads the saved results; `RERUN=True` recomputes) |
| `results/replication_results.csv` | Test metrics for paper LR/SVM/NB and our variants (seed 42) |
| `results/significance.json` | McNemar test + bootstrap CI for paper-SVM vs our best SVM |
| `results/seed_runs.csv`, `seed_summary.csv` | Same comparison over 5 split seeds (42-46) |
| `results/paper_reported_isot.csv` | ISOT F1 values reported in the paper (for reference) |
| `results/f1_comparison.png` | Figure for the report |

## Result (test set = 7,718 articles, paper protocol, our leakage-cleaned ISOT)
| Model | F1 (seed 42) | F1 mean +- std (5 seeds) | test errors (seed 42) |
|---|---:|---:|---:|
| Paper SVM (TF-IDF, paper's ISOT hyper-parameters) | 0.9831 | 0.9820 +- 0.0013 | 117 |
| + cased, word 1-2 grams, sublinear TF | 0.9937 | 0.9937 +- 0.0009 | 44 |
| + 10 stylometric features (**our improvement**) | **0.9947** | **0.9957 +- 0.0011** | **37** |

Seed 42: F1 gain +0.0115, 95 % bootstrap CI [+0.0087, +0.0149], McNemar exact p = 5.5e-14.

## How to run
```bash
python research_paper/paper_replication.py              # seed 42 (about 3 min on one CPU core)
python research_paper/paper_replication.py --seeds 43 44 45 46
# then open research_paper/notebooks/05_research_paper_2026.ipynb
```
Needs only numpy, pandas, scikit-learn, scipy, matplotlib (already in `requirements.txt` except scipy/matplotlib are installed with scikit-learn/matplotlib).

## What to say (and not say) in the report
* Say: we replicated the paper's ISOT pipeline on the same protocol and improved it by keeping case + n-grams + stylometric cues, with a significant, seed-stable gain.
* Do **not** say we beat the paper's reported .99/1.0: those numbers are on raw ISOT, ours are on leakage-cleaned data.
* Do **not** claim better fake-news detection in general: ISOT is easy, the paper shows ISOT-trained models fall to about 0.5 F1 on other datasets, and we ran no cross-dataset test.
* Not executed: the paper's CNN/BiLSTM (Word2Vec) and BERT/DeBERTa. An optional, unexecuted Transformer cell is at the end of the notebook.
