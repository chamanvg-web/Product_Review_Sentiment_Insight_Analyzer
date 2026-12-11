from pathlib import Path
import re
import sys
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

REVIEW_CANDIDATES = [
    "review", "reviews", "review_text", "reviewtext", "content",
    "text", "comment", "comments", "customer_review", "review_body"
]
LABEL_CANDIDATES = ["sentiment", "label", "polarity", "class"]
RATING_CANDIDATES = ["rating", "ratings", "score", "stars", "overall"]


def normalized_column_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(df, candidates):
    normalized = {normalized_column_name(c): c for c in df.columns}
    for candidate in candidates:
        key = normalized_column_name(candidate)
        if key in normalized:
            return normalized[key]
    return None


def locate_dataset():
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {DATA_DIR}\n"
            "Download your Kaggle CSV and place it inside the dataset folder."
        )
    # Prefer a file whose name includes review or flipkart.
    preferred = [p for p in csv_files if "review" in p.name.lower() or "flipkart" in p.name.lower()]
    return preferred[0] if preferred else csv_files[0]


def convert_labels(df, label_col, rating_col):
    if label_col:
        raw = df[label_col].astype(str).str.strip().str.lower()
        mapping = {
            "positive": "positive", "pos": "positive", "1": "positive",
            "negative": "negative", "neg": "negative", "0": "negative",
            "neutral": "neutral", "neu": "neutral"
        }
        labels = raw.map(mapping)
        # Handle numeric sentiment values such as 1-5 if they are not simple 0/1.
        if labels.notna().mean() < 0.5:
            numeric = pd.to_numeric(df[label_col], errors="coerce")
            if numeric.notna().mean() > 0.7:
                labels = numeric.map(lambda x: "positive" if x >= 4 else ("negative" if x <= 2 else "neutral"))
        return labels

    if rating_col:
        rating = pd.to_numeric(df[rating_col], errors="coerce")
        return rating.map(lambda x: "positive" if x >= 4 else ("negative" if x <= 2 else "neutral"))

    raise ValueError(
        "Could not find a sentiment/label column or a rating column.\n"
        f"Columns found: {list(df.columns)}"
    )


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    csv_path = locate_dataset()
    print(f"Reading dataset: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
    review_col = find_column(df, REVIEW_CANDIDATES)
    label_col = find_column(df, LABEL_CANDIDATES)
    rating_col = find_column(df, RATING_CANDIDATES)

    if not review_col:
        raise ValueError(
            "Could not identify the review-text column.\n"
            f"Columns found: {list(df.columns)}\n"
            "Edit REVIEW_CANDIDATES in train.py to add your column name."
        )

    if not label_col and not rating_col:
        raise ValueError(
            "No sentiment or rating column found.\n"
            f"Columns found: {list(df.columns)}"
        )

    # work = pd.DataFrame({
    #     "review": df[review_col].astype(str),
    #     "sentiment": convert_labels(df, label_col, rating_col)
    # })

    # Combine Review and Summary for better sentiment analysis
    if "Summary" in df.columns:
        review_text = (
            df["Review"].fillna("").astype(str)
            + " "
            + df["Summary"].fillna("").astype(str)
        )
    else:
        review_text = df[review_col].fillna("").astype(str)

    work = pd.DataFrame({
        "review": review_text,
        "sentiment": convert_labels(df, label_col, rating_col)
    })

    print("\nDataset rows before cleaning:", len(work))

    work["review"] = work["review"].str.replace(r"\s+", " ", regex=True).str.strip()
    work = work.dropna()
    work = work[work["review"].str.len() >= 3]
    work = work[work["sentiment"].isin(["positive", "negative", "neutral"])]
    work = work.drop_duplicates(subset=["review"])

    if work["sentiment"].nunique() < 2:
        raise ValueError("At least two sentiment classes are required to train the model.")
    if work["sentiment"].value_counts().min() < 2:
        raise ValueError("Each sentiment class needs at least two examples.")

    print("\nDataset rows after cleaning:", len(work))
    print("\nColumns in the dataset:", list(df.columns))
    print("\nSentiment distribution:\n", work["sentiment"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        work["review"], work["sentiment"],
        test_size=0.20, random_state=42, stratify=work["sentiment"]
    )

    vectorizer = TfidfVectorizer(     #Term Frequency Inverse Document Frequency
        stop_words="english", max_features=30000,
        ngram_range=(1, 2), min_df=1, sublinear_tf=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )

    print("\n===== TEST RESULTS =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification report:\n", classification_report(y_test, predictions, zero_division=0))

    joblib.dump(model, MODEL_DIR / "sentiment_model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

    metrics = pd.DataFrame([{
        "model": "TF-IDF + Logistic Regression",
        "accuracy": accuracy, "precision_weighted": precision,
        "recall_weighted": recall, "f1_weighted": f1,
        "training_rows": len(X_train), "testing_rows": len(X_test)
    }])
    metrics.to_csv(RESULTS_DIR / "model_metrics.csv", index=False)

    output = pd.DataFrame({
        "review": X_test.reset_index(drop=True),
        "actual_sentiment": y_test.reset_index(drop=True),
        "predicted_sentiment": pd.Series(predictions)
    })
    output.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    print("\nSaved model files in:", MODEL_DIR)
    print("Saved evaluation files in:", RESULTS_DIR)
    print("Training complete. You can now run the Streamlit app.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nTRAINING ERROR:", error)
        sys.exit(1)
