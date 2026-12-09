# The 2026 paper this folder is built on

**An Experimental Comparison of the Most Popular Approaches to Fake News Detection**
Pietro Dell'Oglio, Alessandro Bondielli, Francesco Marcelloni, Lucia C. Passaro (University of Pisa)
*Information Sciences*, 2026 - doi: https://doi.org/10.1016/j.ins.2026.123407
Preprint: arXiv:2603.25501 (26 Mar 2026) - https://arxiv.org/abs/2603.25501 (CC BY-NC-ND 4.0, so we link to it instead of copying the PDF)

## Why this paper fits our project
It uses the **same dataset (ISOT)** and the **same model families** as our project, under one unified protocol.

| Paper family | Paper models | Where it lives in our project |
|---|---|---|
| Traditional ML on TF-IDF | LR, SVM, NB | `baseline.pkl` (TF-IDF + LR), `src/train.py` |
| DL trained from scratch | CNN, BiLSTM (Word2Vec), CNN-BERT | LSTM (`lstm_model.keras`), BiRNN (`best_model.pt.zip`), notebooks 02-04 |
| Fine-tuned Transformers | BERT, DeBERTa | not in the project (optional cell in notebook 05) |

## The paper's protocol (what we copy)
* Binary task (Fake = 1 / Real = 0), text only, English.
* Datasets without official splits: **stratified 60 % train / 20 % val / 20 % test**.
* Hyper-parameters tuned once per dataset on the validation split (Optuna). Best ISOT values (paper, Appendix B):
  LR: no penalty, lbfgs - SVM: L1 penalty, C=1, squared hinge, dual=False - NB: alpha=0.01, fit_prior=True.
* Main metric: **F1**. Neural models are repeated over 5 seeds.
* Cased BERT is used because "capitalization can be a relevant signal for fake news detection" (Sec. 3.2).

## What the paper reports for ISOT (Table 5, dataset-specific F1)
LR .99 - SVM .99 - NB .96 - CNN .96 - BiLSTM .97 - CNN-BERT .99 - BERT 1.0 - DeBERTa 1.0
(see `results/paper_reported_isot.csv`)

## The paper's own warnings (we repeat them in our report)
* ISOT is "relatively simple"; the paper notes it "contains strong, dataset-specific artifacts".
* Models trained on one dataset collapse on others (cross-dataset median F1 about 0.50-0.53), so high in-domain
  scores do **not** prove the model detects falsehood.
* Their ISOT numbers come from the raw dataset. **Our data has Reuters datelines/boilerplate removed**, so the paper's
  numbers are a reference, not a number to "beat" directly. The fair comparison is paper-pipeline vs our change on the *same* split.

## Other supplied 2026 papers (not the fake-news benchmark)
These papers are from the same journal issue, but they do not evaluate fake-news detection or compare SVM with BERT.
They are listed here as related reading, not as baselines for this project.

* **Bridging training and merging through momentum-aware optimization** — Alireza Moayedikia and Alicia Troncoso,
  *Information Sciences* 745 (2026), article 123402. Introduces UMTAM, a curvature-aware model-merging approach using
  momentum and curvature statistics from training. [DOI](https://doi.org/10.1016/j.ins.2026.123402)
* **Dawid-Skene-model-based label-noise mitigation for federated learning** — Jia Dong, Rui Zhu, Xinyi Shang, and
  Jing-Hao Xue, *Information Sciences* 745 (2026), article 123425. Introduces FedDS to estimate client reliability
  and improve aggregation under heterogeneous label noise. [DOI](https://doi.org/10.1016/j.ins.2026.123425)
* **Divided We Fall: Defending against adversarial attacks via soft-gated fractional mixture-of-experts with
  randomized adversarial training** — Mohammad Meymani and Roozbeh Razavi-Far, *Information Sciences* 745 (2026),
  article 123427. Evaluates a soft-gated expert model with randomized adversarial training on image-classification
  datasets. [DOI](https://doi.org/10.1016/j.ins.2026.123427)
* **Neural corrective machine unranking** — Jingrui Hou, Axel Finke, and Georgina Cosma, *Information Sciences* 745
  (2026), article 123366. Uses teacher–student distillation to forget selected query-document rankings while
  preserving other ranking behavior. [DOI](https://doi.org/10.1016/j.ins.2026.123366)

The supplied **Editorial Board** PDF is a journal listing, not a research paper, so it is not included as a study.
