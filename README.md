# Psychological Analysis (NLP text classification)

Predicts the psychological category a patient's concern most likely falls into (for example *Anxiety*) from three inputs: **age**, **gender** and a **free-text problem description**. It is a small end-to-end NLP project: text cleaning, feature engineering, class-imbalance handling, model selection and a command-line predictor.

> Portfolio project. It is a triage-style classifier, not a medical diagnosis tool.

## Dataset

`data/preprocessed_data.csv` with columns `Age`, `Gender`, `Problem_description` and `psychological_catehory` (see [data/README.md](data/README.md)).

<!-- RESULTS_DATASET: rows / classes filled in from results/metrics.json -->

## Approach

| step | what | library |
|---|---|---|
| Text cleaning | lowercase, remove stopwords and punctuation, lemmatize | spaCy (`en_core_web_sm`) |
| Features | TF-IDF on 1–2-grams + scaled age + one-hot gender | scikit-learn `ColumnTransformer` |
| Imbalance | `RandomOverSampler` applied **inside** the training pipeline only | imbalanced-learn |
| Models | Logistic Regression, Linear SVM, Random Forest | scikit-learn |
| Tuning | stratified 5-fold `GridSearchCV`, scored on macro-F1 | scikit-learn |
| Evaluation | held-out 20% test set: accuracy, macro-F1, per-class report, confusion matrix, majority-class baseline | scikit-learn |

The test set is split off **before** oversampling. An earlier version oversampled first, which let duplicated rows appear in both train and test and inflated accuracy to ~99%; this version fixes that.

## Results

<!-- RESULTS_TABLE: filled in from results/metrics.json after running src/train.py -->

Full numbers, best hyperparameters and the confusion matrix are written to [`results/metrics.json`](results/metrics.json).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

python -m src.train --data data/preprocessed_data.csv     # trains, prints and saves metrics + best model
python -m src.predict --age 27 --gender m --text "I am having trouble focusing on the job"
```

Or open `notebooks/psychological_analysis.ipynb` for the walkthrough with exploration and charts.

## Project structure

```
src/text.py        text cleaning (spaCy lemmatization, gender normalisation)
src/train.py       leakage-safe training, tuning and evaluation
src/predict.py     command-line prediction with the saved model
notebooks/         exploratory walkthrough
data/              dataset (CSV)
results/           metrics.json from the latest run
```

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, spaCy, matplotlib, Jupyter.
