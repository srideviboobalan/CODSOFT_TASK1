"""Movie genre classification from plot summaries (TF-IDF + linear classifiers).

Usage:
    python movie_genre_classifier.py train            # compare models, fit best, predict test set
    python movie_genre_classifier.py predict --text "A detective hunts a killer..."
    python movie_genre_classifier.py predict --file plot.txt
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Genre Classification Dataset"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "movie_genre_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def clean_text(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation noise."""
    text = str(text).lower()
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data(data_dir: Path):
    """Read train, test and test-solution files in ':::' separated format."""
    train = pd.read_csv(
        data_dir / "train_data.txt",
        sep=":::",
        engine="python",
        header=None,
        names=["id", "title", "genre", "description"],
    )
    test = pd.read_csv(
        data_dir / "test_data.txt",
        sep=":::",
        engine="python",
        header=None,
        names=["id", "title", "description"],
    )
    solution = pd.read_csv(
        data_dir / "test_data_solution.txt",
        sep=":::",
        engine="python",
        header=None,
        names=["id", "title", "genre", "description"],
    )
    for df in (train, test, solution):
        df["description"] = df["description"].fillna("")
        df["title"] = df["title"].fillna("")
    # Drop exact duplicate plot summaries that carry conflicting labels.
    train = train.drop_duplicates(subset=["description"], keep="first").reset_index(drop=True)
    return train, test, solution


def build_text(df: pd.DataFrame) -> pd.Series:
    """Combine title and plot summary into one input string."""
    return (df["title"].fillna("") + " " + df["description"].fillna("")).map(clean_text)


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=100_000,
        sublinear_tf=True,
    )


def candidate_models() -> dict:
    return {
        "MultinomialNB": MultinomialNB(alpha=0.1),
        "LogisticRegression": LogisticRegression(
            C=5.0, max_iter=1000, random_state=RANDOM_STATE
        ),
        "LinearSVC": LinearSVC(C=0.5, random_state=RANDOM_STATE),
    }


def train() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    train_df, test_df, solution_df = load_data(DATA_DIR)
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)} | Genres: {train_df['genre'].nunique()}")

    # Dataset overview.
    dist = train_df["genre"].value_counts().rename_axis("genre").reset_index(name="count")
    dist["share_%"] = (dist["count"] / len(train_df) * 100).round(2)
    dist.to_csv(OUT_DIR / "class_distribution.csv", index=False)

    texts = build_text(train_df)
    labels = train_df["genre"].values

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"Split: {len(X_train)} train / {len(X_val)} validation")

    print("Vectorizing with TF-IDF (word 1-2 grams, max 100k features)...")
    t0 = time.time()
    vectorizer = make_vectorizer()
    Xtr = vectorizer.fit_transform(X_train)
    Xval = vectorizer.transform(X_val)
    print(f"TF-IDF matrix: {Xtr.shape[0]} x {Xtr.shape[1]} features ({time.time() - t0:.1f}s)")

    results = []
    fitted = {}
    for name, clf in candidate_models().items():
        t0 = time.time()
        clf.fit(Xtr, y_train)
        elapsed = time.time() - t0
        pred = clf.predict(Xval)
        acc = accuracy_score(y_val, pred)
        macro_f1 = f1_score(y_val, pred, average="macro")
        weighted_f1 = f1_score(y_val, pred, average="weighted")
        results.append(
            {
                "model": name,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "fit_seconds": round(elapsed, 1),
            }
        )
        fitted[name] = clf
        print(f"  {name:<20} accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}  ({elapsed:.1f}s)")

    results_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    results_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["model"]
    best_clf = fitted[best_name]
    print(f"\nBest validation model: {best_name}")

    # Validation report for the winning model.
    val_pred = best_clf.predict(Xval)
    report = classification_report(y_val, val_pred, digits=4, zero_division=0)
    (OUT_DIR / "validation_report.txt").write_text(
        f"Model: {best_name}\nTrain size: {len(X_train)} | Validation size: {len(X_val)}\n\n{report}",
        encoding="utf-8",
    )

    # Refit on all training data, including validation rows, with a fresh vectorizer.
    print("Refitting the best model on the full training set...")
    full_texts = build_text(train_df)
    full_vectorizer = make_vectorizer()
    X_full = full_vectorizer.fit_transform(full_texts)
    final_clf = candidate_models()[best_name]
    final_clf.fit(X_full, labels)
    pipeline = Pipeline([("tfidf", full_vectorizer), ("clf", final_clf)])
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # Predict on the provided test set and score against the solution file.
    print("Predicting on test data...")
    test_texts = build_text(test_df)
    test_pred = pipeline.predict(test_texts)

    predictions = pd.DataFrame(
        {"id": test_df["id"], "title": test_df["title"], "predicted_genre": test_pred}
    )
    predictions.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    merged = test_df[["id", "title"]].merge(
        solution_df[["id", "genre"]], on="id", how="left"
    )
    merged["predicted_genre"] = test_pred
    y_true = merged["genre"].values
    test_acc = accuracy_score(y_true, test_pred)
    test_macro_f1 = f1_score(y_true, test_pred, average="macro")
    test_weighted_f1 = f1_score(y_true, test_pred, average="weighted")
    test_report = classification_report(y_true, test_pred, digits=4, zero_division=0)

    metrics = {
        "best_model": best_name,
        "validation_accuracy": float(results_df.iloc[0]["accuracy"]),
        "validation_macro_f1": float(results_df.iloc[0]["macro_f1"]),
        "validation_weighted_f1": float(results_df.iloc[0]["weighted_f1"]),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_weighted_f1": float(test_weighted_f1),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_genres": int(train_df["genre"].nunique()),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT_DIR / "test_report.txt").write_text(
        f"Model: {best_name}\nAccuracy: {test_acc:.4f}\nMacro F1: {test_macro_f1:.4f}\n"
        f"Weighted F1: {test_weighted_f1:.4f}\n\n{test_report}",
        encoding="utf-8",
    )

    labels_sorted = sorted(solution_df["genre"].unique())
    cm = confusion_matrix(y_true, test_pred, labels=labels_sorted, normalize="true")
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels_sorted)), labels_sorted, rotation=90)
    ax.set_yticks(range(len(labels_sorted)), labels_sorted)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")
    ax.set_title(f"Normalized confusion matrix — {best_name} (test set)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    print(f"Test accuracy: {test_acc:.4f} | Macro F1: {test_macro_f1:.4f} | Weighted F1: {test_weighted_f1:.4f}")
    print(f"Outputs written to {OUT_DIR}")


def predict_texts(texts: list[str], top_k: int = 3) -> list[list[tuple[str, float]]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python movie_genre_classifier.py train")
    pipeline = joblib.load(MODEL_PATH)
    clf = pipeline.named_steps["clf"]
    classes = pipeline.named_steps["clf"].classes_
    cleaned = [clean_text(t) for t in texts]
    if hasattr(clf, "predict_proba"):
        scores = pipeline.predict_proba(cleaned)
    else:
        scores = pipeline.decision_function(cleaned)
    results = []
    for row in np.atleast_2d(scores):
        order = np.argsort(row)[::-1][:top_k]
        results.append([(str(classes[i]), float(row[i])) for i in order])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie genre classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="Train, evaluate and predict the test set")
    p_pred = sub.add_parser("predict", help="Predict genre for new text")
    group = p_pred.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Plot summary text")
    group.add_argument("--file", help="Path to a text file with a plot summary")
    p_pred.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.command == "train":
        train()
    elif args.command == "predict":
        text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
        for genre, score in predict_texts([text], top_k=args.top_k)[0]:
            print(f"{genre:<15} {score:.4f}")


if __name__ == "__main__":
    main()
