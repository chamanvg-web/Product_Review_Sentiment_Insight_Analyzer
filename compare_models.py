"""
Optional Transformer comparison.
Install the extra packages first using:
    pip install -r requirements-transformers.txt

This uses a ready-made Hugging Face sentiment model. It is a comparison
baseline, not a transformer fine-tuned specifically on Flipkart reviews.
"""
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from train import locate_dataset, find_column, convert_labels, REVIEW_CANDIDATES, LABEL_CANDIDATES, RATING_CANDIDATES

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

def main():
    try:
        from transformers import pipeline
    except ImportError:
        raise SystemExit(
            "Transformers is not installed. In the VS Code terminal run:\n"
            "pip install -r requirements-transformers.txt"
        )

    csv_path = locate_dataset()
    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
    review_col = find_column(df, REVIEW_CANDIDATES)
    label_col = find_column(df, LABEL_CANDIDATES)
    rating_col = find_column(df, RATING_CANDIDATES)

    if not review_col or (not label_col and not rating_col):
        raise ValueError(f"Required review and label/rating columns not found. Columns: {list(df.columns)}")

    data = pd.DataFrame({
        "review": df[review_col].astype(str),
        "actual": convert_labels(df, label_col, rating_col)
    }).dropna()
    data = data[data["actual"].isin(["positive", "negative"])]
    data = data[data["review"].str.len() >= 3].head(200)

    if len(data) < 2:
        raise ValueError("Not enough positive/negative rows for Transformer comparison.")

    print("Loading Hugging Face model. First run may download model files...")
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True
    )

    predicted = []
    texts = data["review"].tolist()
    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        outputs = classifier(batch)
        predicted.extend(["positive" if item["label"].upper() == "POSITIVE" else "negative" for item in outputs])

    y_true = data["actual"].tolist()
    accuracy = accuracy_score(y_true, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="weighted", zero_division=0
    )
    row = {
        "model": "Hugging Face DistilBERT (pretrained)",
        "accuracy": accuracy, "precision_weighted": precision,
        "recall_weighted": recall, "f1_weighted": f1,
        "evaluation_rows": len(data)
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / "transformer_metrics.csv"
    pd.DataFrame([row]).to_csv(output_path, index=False)
    print("\nTransformer evaluation:", row)
    print("Saved:", output_path)
    print("Note: this model is pretrained on general sentiment data, not fine-tuned on this dataset.")

if __name__ == "__main__":
    main()
