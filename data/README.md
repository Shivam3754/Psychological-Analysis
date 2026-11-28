# Data

This project uses the public Kaggle dataset
[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health).
It is not committed here (about 31 MB). To reproduce the results:

1. Download the dataset from Kaggle and unzip it.
2. Put `Combined Data.csv` in this folder.

Columns used: `statement` (text) and `status` (label, 7 categories).

Any CSV with a text column and a label column works: pass `--text-col` and `--label-col`.
If it also has `Age` and `Gender` columns (like the original 2024 patient dataset), they are used as extra features.
