"""Predict the psychological category for one patient description.

Usage:
    python -m src.predict --age 27 --gender m --text "I can't focus at work and feel restless"
"""
import argparse

import joblib
import pandas as pd

from src.text import lemmatize, normalize_gender
from src.train import AGE, GENDER


def predict(model, age, gender, text):
    row = pd.DataFrame({"clean_text": lemmatize([text]), AGE: [float(age)],
                        GENDER: [normalize_gender(gender)]})
    return model.predict(row)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--age", type=float, required=True)
    ap.add_argument("--gender", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--model-path", default="models/best_model.joblib")
    args = ap.parse_args()
    model = joblib.load(args.model_path)
    print(f"Predicted category: {predict(model, args.age, args.gender, args.text)}")


if __name__ == "__main__":
    main()
