"""Predict the psychological category for one patient description.

Usage:
    python -m src.predict --text "I can't focus at work and feel restless"  [--age 27 --gender m]
"""
import argparse

import joblib
import pandas as pd

from src.text import lemmatize, normalize_gender
from src.train import AGE, GENDER


def predict(model, text, age=None, gender=None):
    row = {"clean_text": lemmatize([text])}
    used = set(model.named_steps["features"].feature_names_in_)
    if AGE in used:
        row[AGE] = [float(age if age is not None else 30)]
    if GENDER in used:
        row[GENDER] = [normalize_gender(gender)]
    return model.predict(pd.DataFrame(row))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--age", type=float)
    ap.add_argument("--gender")
    ap.add_argument("--text", required=True)
    ap.add_argument("--model-path", default="models/best_model.joblib")
    args = ap.parse_args()
    model = joblib.load(args.model_path)
    print(f"Predicted category: {predict(model, args.text, args.age, args.gender)}")


if __name__ == "__main__":
    main()
