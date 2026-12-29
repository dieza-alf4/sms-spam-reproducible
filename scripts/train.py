"""Train four spam classifiers over several seeds and write the metrics."""
import re
import tomllib
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

CONFIG = tomllib.loads(Path("config/config.toml").read_text())
EXPECTED = Path("metadata/expected_metrics.csv")


def clean(text):
    return " ".join(re.sub("[^a-zA-Z]", " ", text).lower().split())


def load(path="data/raw/spam.csv"):
    data = pd.read_csv(path, encoding="latin-1")[["v1", "v2"]]
    data.columns = ["label", "text"]
    data = data[data["text"].str.len() < CONFIG["max_length"]]
    return data["text"].map(clean), (data["label"] == "spam").astype(int)


def models(seed):
    return {
        "NaiveBayes": MultinomialNB(),
        "RandomForest": RandomForestClassifier(random_state=seed),
        "KNeighbors": KNeighborsClassifier(),
        "SVC": SVC(),
    }


def main():
    texts, labels = load()
    rows = []
    for seed in CONFIG["seeds"]:
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=CONFIG["test_size"], random_state=seed, stratify=labels
        )
        for name, model in models(seed).items():
            # TF-IDF is fitted on the training data only (no leakage)
            pipeline = make_pipeline(TfidfVectorizer(stop_words="english"), model)
            predicted = pipeline.fit(x_train, y_train).predict(x_test)
            rows.append(
                {
                    "seed": seed,
                    "model": name,
                    "accuracy": accuracy_score(y_test, predicted),
                    "precision": precision_score(y_test, predicted, zero_division=0),
                    "recall": recall_score(y_test, predicted),
                    "f1": f1_score(y_test, predicted),
                }
            )
    metrics = pd.DataFrame(rows).round(4)
    Path("results").mkdir(exist_ok=True)
    metrics.to_csv("results/metrics.csv", index=False)

    if EXPECTED.exists():
        keys = ["seed", "model"]
        expected = pd.read_csv(EXPECTED).set_index(keys).sort_index()
        current = metrics.set_index(keys).sort_index()
        worst = (current - expected).abs().max().max()
        if not current.index.equals(expected.index) or not worst <= CONFIG["tolerance"]:
            raise SystemExit(f"Results differ from {EXPECTED} (max difference {worst})")
        print(f"Results match {EXPECTED}")
    else:
        metrics.to_csv(EXPECTED, index=False)
        print(f"Expected results recorded in {EXPECTED}: commit this file")


if __name__ == "__main__":
    main()
