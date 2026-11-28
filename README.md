# Psychological Analysis (NLP text classification)

Predicts which mental-health category a short piece of text most likely belongs to (for example *Anxiety*, *Depression* or *Stress*). It is an end-to-end NLP project: text cleaning, feature engineering, class-imbalance handling, model selection, honest evaluation and a command-line predictor.

**Result:** Logistic Regression on TF-IDF features reaches **74.9% accuracy and 0.69 macro-F1 across 7 classes** on a held-out test set of 10,215 statements, against a 31.4% majority-class baseline.

> Portfolio project. It is a triage-style classifier, not a medical diagnosis tool.

## Dataset

[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (Kaggle): 53,043 statements collected from public sources, each labelled with one of 7 categories. After dropping empty and duplicate statements, **51,073** remain:

| category | statements |
|---|---|
| Normal | 16,039 |
| Depression | 15,087 |
| Suicidal | 10,641 |
| Anxiety | 3,617 |
| Bipolar | 2,501 |
| Stress | 2,293 |
| Personality disorder | 895 |

The classes are heavily imbalanced (18x between the largest and smallest), which is why macro-F1 is the main metric. Download instructions are in [data/README.md](data/README.md).

> The first version of this project (2024) used a smaller private patient dataset with age and gender. That file was lost, so the project was rebuilt on this public dataset. The code still uses age and gender as extra features if a dataset has them.

## Approach

| step | what | library |
|---|---|---|
| Text cleaning | lowercase, remove stopwords and punctuation, lemmatize | spaCy (`en_core_web_sm`) |
| Features | TF-IDF on 1–2-grams (plus scaled age and one-hot gender when the dataset has them) | scikit-learn `ColumnTransformer` |
| Imbalance | `RandomOverSampler` applied **inside** the training pipeline only | imbalanced-learn |
| Models | Logistic Regression, Linear SVM, Random Forest | scikit-learn |
| Tuning | stratified k-fold `GridSearchCV` (3 folds for this dataset), scored on macro-F1 | scikit-learn |
| Evaluation | held-out 20% test set: accuracy, macro-F1, per-class report, confusion matrix, majority-class baseline | scikit-learn |

The test set is split off **before** oversampling. An earlier version oversampled first, which let duplicated rows appear in both train and test and inflated accuracy to ~99%; this version fixes that.

## Results

Held-out test set: 10,215 statements (20%, stratified), never oversampled or seen during tuning.

| model | best params | CV macro-F1 | test accuracy | test macro-F1 |
|---|---|---|---|---|
| **Logistic Regression** | C = 1 | 0.690 | **0.749** | **0.693** |
| Linear SVM | C = 0.1 | 0.686 | 0.747 | 0.687 |
| Random Forest | 300 trees, min_samples_leaf = 2 | 0.618 | 0.731 | 0.623 |
| Majority-class baseline | always "Normal" | | 0.314 | |

Per-class F1 for the best model: Normal 0.90, Anxiety 0.79, Bipolar 0.72, Depression 0.68, Suicidal 0.67, Stress 0.55, Personality disorder 0.54.

![Confusion matrix](results/confusion_matrix.png)

**What the errors say.** Most mistakes are between **Depression and Suicidal**: 22% of depression posts are predicted as suicidal and 21% of suicidal posts as depression. The two share much of their vocabulary, so bag-of-words features struggle to separate them. The smallest classes (Stress, Personality disorder) are the weakest. A natural next step is a fine-tuned transformer (e.g. DistilBERT), which reads context rather than word counts.

Full numbers, best hyperparameters and the confusion matrix are written to [`results/metrics.json`](results/metrics.json).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python -m src.train --data "data/Combined Data.csv" --text-col statement --label-col status --cv 3 --cache data/clean.pkl
python -m src.predict --text "I am having trouble focusing on the job"
```

Or open `notebooks/psychological_analysis.ipynb` for the walkthrough with exploration and charts.

## Project structure

```
src/text.py        text cleaning (spaCy lemmatization, gender normalisation)
src/train.py       leakage-safe training, tuning and evaluation
src/predict.py     command-line prediction with the saved model
notebooks/         exploratory walkthrough
data/              dataset (CSV)
results/           metrics.json and confusion matrix from the latest run
```

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, spaCy, matplotlib, Jupyter.
