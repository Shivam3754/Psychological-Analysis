"""Train and evaluate the psychological-category classifier.

Usage:
    python -m src.train --data data/preprocessed_data.csv

Leakage-safe workflow: the held-out test set is split off first, and random
oversampling happens *inside* the training pipeline, so duplicated rows never
reach the validation folds or the test set.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.text import lemmatize, normalize_gender

TEXT, AGE, GENDER, TARGET = "Problem_description", "Age", "Gender", "psychological_catehory"
SEED = 42


def load(path, text_col=TEXT, label_col=TARGET, cache=None):
    """Load a CSV with a text column and a label column.

    Age and Gender columns are optional: they are used as extra features when
    present (the original patient dataset) and skipped otherwise.
    """
    df = pd.read_csv(path)
    missing = {text_col, label_col} - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in {path}: {sorted(missing)}")
    df = df.rename(columns={text_col: TEXT, label_col: TARGET})
    df = df.dropna(subset=[TEXT, TARGET]).drop_duplicates(subset=[TEXT]).copy()
    if GENDER in df:
        df[GENDER] = df[GENDER].map(normalize_gender)
    if AGE in df:
        df[AGE] = pd.to_numeric(df[AGE], errors="coerce")
        df[AGE] = df[AGE].fillna(df[AGE].median())
    if cache and Path(cache).exists():
        cached = pd.read_pickle(cache)
        if cached.index.equals(df.index):
            df["clean_text"] = cached
            return df
    df["clean_text"] = lemmatize(df[TEXT])
    if cache:
        df["clean_text"].to_pickle(cache)
    return df


def feature_columns(df):
    return ["clean_text"] + [c for c in (AGE, GENDER) if c in df]


def features(columns):
    parts = [("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                      sublinear_tf=True), "clean_text")]
    if AGE in columns:
        parts.append(("age", StandardScaler(), [AGE]))
    if GENDER in columns:
        parts.append(("gender", OneHotEncoder(handle_unknown="ignore"), [GENDER]))
    return ColumnTransformer(parts)


CANDIDATES = {
    "Logistic Regression": (LogisticRegression(max_iter=5000, random_state=SEED),
                            {"clf__C": [0.1, 1, 10]}),
    "Linear SVM": (LinearSVC(random_state=SEED),
                   {"clf__C": [0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                      {"clf__n_estimators": [300], "clf__min_samples_leaf": [1, 2]}),
}


def majority_baseline(y_train, y_test):
    most_common = y_train.value_counts().idxmax()
    return accuracy_score(y_test, [most_common] * len(y_test))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/preprocessed_data.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-path", default="models/best_model.joblib")
    ap.add_argument("--text-col", default=TEXT)
    ap.add_argument("--label-col", default=TARGET)
    ap.add_argument("--cache", help="optional pickle path to cache lemmatized text between runs")
    ap.add_argument("--cv", type=int, default=5, help="cross-validation folds")
    args = ap.parse_args()

    df = load(args.data, args.text_col, args.label_col, args.cache)
    cols = feature_columns(df)
    X, y = df[cols], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    n_splits = int(min(args.cv, y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=SEED)

    results = {
        "dataset": {"rows": int(len(df)), "classes": int(y.nunique()),
                    "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
                    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                    "features": cols},
        "majority_class_baseline_accuracy": round(majority_baseline(y_train, y_test), 4),
        "models": {},
    }

    best_name, best_model, best_f1 = None, None, -1.0
    for name, (clf, grid) in CANDIDATES.items():
        pipe = Pipeline([("features", features(cols)),
                         ("oversample", RandomOverSampler(random_state=SEED)),
                         ("clf", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X_train, y_train)
        pred = search.best_estimator_.predict(X_test)
        acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
        results["models"][name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            "cv_macro_f1": round(float(search.best_score_), 4),
            "test_accuracy": round(float(acc), 4),
            "test_macro_f1": round(float(f1), 4),
        }
        print(f"{name:20s} test accuracy={acc:.3f}  macro-F1={f1:.3f}  {search.best_params_}")
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, search.best_estimator_, f1

    pred = best_model.predict(X_test)
    labels = sorted(y.unique())
    results["best_model"] = best_name
    results["classification_report"] = classification_report(
        y_test, pred, output_dict=True, zero_division=0)
    results["confusion_matrix"] = {"labels": [str(l) for l in labels],
                                   "matrix": confusion_matrix(y_test, pred, labels=labels).tolist()}
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_test, pred, zero_division=0))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, args.model_path)
    print(f"Saved metrics to {out / 'metrics.json'} and model to {args.model_path}")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
