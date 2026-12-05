# RACE Quiz Lab: reading-comprehension quiz generation with classical ML

Give it a passage and it builds a multiple-choice quiz: a question, the correct answer, three distractors and three graduated hints. Every step runs on classical machine learning and NLP features (no large language model), trained on the [RACE](https://www.cs.cmu.edu/~glai1/data/race/) dataset of ~100,000 English exam questions.

Built for the AI Lab course at FAST-NUCES Islamabad (Spring 2026) by **Fatima Khursheed** and **Minahil Kashif**.

## What it does

| Component | Task | Approach |
|---|---|---|
| **Model A** · answer verification | Given passage, question and one option, decide whether the option is correct | Each MCQ is expanded into 4 binary examples. Features: one-hot and TF-IDF text vectors plus hand-built lexical overlap features. Models: Logistic Regression, calibrated linear SVM, XGBoost, and soft/hard voting and stacking ensembles |
| **Model A** · semi-supervised | How much does unlabeled data help when only 10% is labeled? | Label Propagation over PCA-50 features, compared against supervised LR at 10% and 100% labels |
| **Question generator** | Pick a good question from the passage | Template candidates ranked by a Random Forest on sentence features |
| **Model B** · distractors | Produce three plausible wrong options | Candidate pool from the passage and other options, cosine similarity features, a learned ranker, then a diversity filter (λ adjustable in the UI) |
| **Model B** · hints | Three hints from vague to specific | Extractive: article sentences ranked by relevance to the question and answer |
| **Streamlit app** | Use it end to end | Article → Quiz → Hints → Analytics tabs, a session log you can export as CSV, and offline evaluation snapshots |

## Results

Test split, answer verification (one row per option, so 25% of rows are positive):

| Model | Accuracy | Macro F1 | Exact match (picks the right option) |
|---|---|---|---|
| Logistic Regression | 0.556 | 0.510 | 0.339 |
| Linear SVM (calibrated) | 0.749 | 0.429 | 0.345 |
| XGBoost | 0.589 | 0.535 | 0.343 |
| Hard voting (LR + SVM + XGB), dev split | 0.644 | **0.553** | 0.346 |

The SVM's high accuracy comes from predicting the majority class (its recall on the positive class is near zero), which is why the project reports macro F1. Random choice gives an exact match of 0.25.

Semi-supervised (validation macro F1): Label Propagation with 10% labels 0.496, supervised LR with 10% labels 0.511, supervised LR with all labels 0.519. With these features, more labels help only a little.

Distractor ranker: recall 0.986 on the binary "is this a distractor" check over ~522k candidates, with low precision (0.059) by design, since the final three are chosen by ranking plus the diversity filter. The project report gives test F1@3 ≈ 0.54. Snapshot: [`report/eval_snapshots/model_b_distractor.json`](report/eval_snapshots/model_b_distractor.json).

Source tables: `models/model_a/traditional/phase3_comparison_table.csv`, `models/model_a/traditional/ensemble_comparison.csv`, `models/model_a/unsupervised/phase4_comparison.csv`.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run ui/app.py
```

Trained models are in `models/`, so the app runs without retraining. To load sample passages from RACE, put the dataset CSVs (`train.csv`, `dev.csv`, `test.csv` with columns `id, article, question, A, B, C, D, answer`) in `data/raw/`. They are not in the repository because of their size.

Retrain from scratch:

```bash
python src/preprocessing.py          # builds data/processed/ (features and labels)
python src/model_a_train.py --model all
python src/model_a_phase4.py         # semi-supervised experiments
python src/model_b_train.py          # distractor and hint rankers
python src/evaluate.py               # Model A metrics
python src/evaluate_distractor.py    # Model B distractor metrics
python src/evaluate_hints.py         # BLEU / ROUGE / METEOR for hints (needs nltk and rouge-score)
```

## Layout

```
src/
  preprocessing.py         cleaning, MCQ → binary expansion, lexical + one-hot + TF-IDF features
  model_a_train.py         LR / SVM / XGBoost training and tuning
  model_a_phase4.py        Label Propagation and PCA experiments
  model_b_train.py         distractor and hint ranker training
  distractor_generator.py  candidate pool, features, diversity selection
  hint_generator.py        extractive graduated hints
  question_generator.py    template questions + Random Forest ranker
  inference.py             end-to-end pipeline used by the app
  evaluate*.py             metrics and confusion-matrix plots
ui/app.py                  Streamlit app
notebooks/                 EDA, experiments, phase 3 and phase 4 notebooks
models/                    trained artifacts and result tables
report/                    final report and evaluation snapshots
```

## Limits

- Exact match around 0.34 is well above chance (0.25) but far below transformer models on RACE; the project's aim was to see how far classical features go.
- Generated questions come from templates, so they are simpler than real exam questions.
