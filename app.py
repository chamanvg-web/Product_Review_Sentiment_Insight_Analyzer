from pathlib import Path
import os
import re
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
load_dotenv(BASE_DIR / ".env")

st.set_page_config(page_title="Product Review Analyzer", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
.main-title {font-size: 2.2rem; font-weight: 800; color: #087f75;}
.subtitle {color: #64748b; font-size: 1rem;}
div[data-testid="stMetric"] {background: #f5f8fa; padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_dataset_files():
    return sorted(DATA_DIR.glob("*.csv")) if DATA_DIR.exists() else []

@st.cache_data
def load_csv(file_path):
    try:
        return pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin-1", on_bad_lines="skip")

def find_review_column(df):
    options = ["review", "reviews", "review_text", "reviewtext", "content", "text", "comment", "customer_review", "review_body"]
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for option in options:
        if option in normalized:
            return normalized[option]
    return None

def sentiment_column(df):
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for option in ["sentiment", "label", "polarity", "class"]:
        if option in normalized:
            return normalized[option]
    return None

def aspect_counts(reviews):
    aspects = {
        "Price & value": ["price", "cost", "expensive", "cheap", "value", "worth"],
        "Quality": ["quality", "durable", "build", "material", "damaged", "broken"],
        "Delivery": ["delivery", "delivered", "shipping", "late", "courier", "packaging"],
        "Performance": ["performance", "working", "works", "battery", "speed", "slow"],
        "Design & appearance": ["design", "look", "looks", "colour", "color", "style"],
        "Customer service": ["service", "support", "return", "refund", "replacement"]
    }
    counts = {}
    for aspect, words in aspects.items():
        counts[aspect] = sum(
            any(re.search(r"\b" + re.escape(word) + r"\b", str(review).lower()) for word in words)
            for review in reviews
        )
    return pd.DataFrame({"Aspect": list(counts.keys()), "Mentions": list(counts.values())}).sort_values("Mentions", ascending=False)

@st.cache_resource
def load_model():
    model_path = MODEL_DIR / "sentiment_model.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    if model_path.exists() and vectorizer_path.exists():
        return joblib.load(model_path), joblib.load(vectorizer_path)
    return None, None

def predict_reviews(texts, model, vectorizer):
    matrix = vectorizer.transform(texts)
    labels = model.predict(matrix)
    probabilities = model.predict_proba(matrix) if hasattr(model, "predict_proba") else None
    return labels, probabilities

def gemini_summary(reviews, sentiment):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        return "Gemini API key is not configured. Add your key to the .env file to enable AI summaries."
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        sample = "\n".join("- " + str(item)[:500] for item in reviews[:40])
        prompt = f"""
You are analyzing customer feedback for an e-commerce product.
Sentiment group: {sentiment}
Review examples:
{sample}

Write a concise report with:
1. Main themes/aspects mentioned.
2. What customers appreciate or dislike.
3. Practical product or seller improvements.
4. A short note that this is an automated summary and may miss context.
Do not invent facts not supported by the reviews.
"""
        response = client.models.generate_content(model=model_name, contents=prompt)
        return response.text or "Gemini returned an empty response."
    except Exception as error:
        return f"Gemini request failed: {error}"

st.sidebar.title("🛍️ Review Analyzer")
page = st.sidebar.radio("Navigate", ["Home", "Review Analysis", "Dashboard", "Dataset", "Model Results"])

st.markdown('<div class="main-title">Product Review Sentiment & Insight Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Understand what customers like, dislike, and want improved.</div>', unsafe_allow_html=True)

files = get_dataset_files()
if files:
    file_names = [p.name for p in files]
    selected_name = st.sidebar.selectbox("Choose dataset CSV", file_names)
    selected_path = DATA_DIR / selected_name
    df = load_csv(str(selected_path))
else:
    df = None
    st.warning(f"No CSV file found in: {DATA_DIR}. Put your downloaded dataset CSV in the dataset folder.")

model, vectorizer = load_model()
if page == "Home":
    a, b, c = st.columns(3)
    a.metric("Dataset", "Loaded" if df is not None else "Not found")
    b.metric("Trained model", "Ready" if model is not None else "Not trained")
    c.metric("AI summary", "Gemini" if os.getenv("GEMINI_API_KEY") else "Not configured")
    st.subheader("Project workflow")
    st.markdown("""
    1. **Design:** define positive, negative and (where available) neutral sentiment labels.
    2. **Implementation:** train TF-IDF + Logistic Regression; optionally compare a Hugging Face Transformer.
    3. **Testing:** evaluate held-out reviews using accuracy, precision, recall and F1-score; manually inspect examples.
    4. **Results:** explore sentiment charts, frequent review aspects and AI-generated summaries.
    """)
    if model is None:
        st.info("Next: add your dataset to the dataset folder and run train.py from the VS Code terminal.")
    else:
        st.success("The baseline model is ready. Open Review Analysis to test a review.")


elif page == "Review Analysis":
    st.subheader("Analyze one customer review")
    review = st.text_area("Enter a product review", placeholder="Example: The product quality is excellent and delivery was fast...", height=140)
    if st.button("Analyze review", type="primary"):
        if not review.strip():
            st.warning("Please enter a review first.")
        elif model is None:
            st.error("The model has not been trained. Run train.py first.")
        else:
            labels, probs = predict_reviews([review], model, vectorizer)
            st.success(f"Predicted sentiment: **{str(labels[0]).upper()}**")
            if probs is not None:
                confidence = float(probs.max()) * 100
                st.metric("Model confidence", f"{confidence:.1f}%")
                st.caption("Confidence is the model's estimated probability, not a guarantee that the prediction is correct.")

    st.divider()
    st.subheader("Analyze a batch of reviews")
    uploaded = st.file_uploader("Upload a CSV with a review-text column", type=["csv"], key="batch")
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        column = find_review_column(batch_df)
        if not column:
            st.error(f"Could not find a review column. Available columns: {list(batch_df.columns)}")
        elif model is None:
            st.error("Train the model before batch prediction.")
        else:
            texts = batch_df[column].fillna("").astype(str)
            valid = texts.str.strip().ne("")
            labels, _ = predict_reviews(texts[valid].tolist(), model, vectorizer)
            batch_df.loc[valid, "Predicted_Sentiment"] = labels
            st.dataframe(batch_df.head(100), use_container_width=True)
            st.download_button("Download predictions CSV", batch_df.to_csv(index=False).encode("utf-8"), "review_predictions.csv", "text/csv")

elif page == "Dashboard":
    st.subheader("Sentiment dashboard")
    if df is None:
        st.info("Add a dataset CSV to the dataset folder to view the dashboard.")
    else:
        review_col = find_review_column(df)
        label_col = sentiment_column(df)
        if label_col:
            chart_data = df[label_col].fillna("Unknown").astype(str).value_counts().reset_index()
            chart_data.columns = ["Sentiment", "Reviews"]
            left, right = st.columns(2)
            left.metric("Total reviews", f"{len(df):,}")
            right.metric("Sentiment categories", chart_data["Sentiment"].nunique())
            st.plotly_chart(px.pie(chart_data, names="Sentiment", values="Reviews", title="Sentiment distribution", hole=0.4), use_container_width=True)
        elif model is not None and review_col:
            texts = df[review_col].fillna("").astype(str)
            labels, _ = predict_reviews(texts.tolist(), model, vectorizer)
            chart_data = pd.Series(labels).value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
            st.plotly_chart(px.pie(chart_data, names="Sentiment", values="Reviews", title="Predicted sentiment distribution", hole=0.4), use_container_width=True)
        else:
            st.warning("A sentiment column or a trained model plus review-text column is required.")
        if review_col:
            aspects = aspect_counts(df[review_col].fillna("").astype(str).tolist())
            st.plotly_chart(px.bar(aspects, x="Aspect", y="Mentions", title="Common review aspects"), use_container_width=True)
            st.caption("Aspect counts use simple keyword matching. They are indicators, not a full aspect-based sentiment model.")

elif page == "Dataset":
    st.subheader("Dataset explorer")
    if df is None:
        st.info("No dataset loaded yet.")
    else:
        st.write("Dataset shape:", df.shape)
        st.write("Column names:", list(df.columns))
        st.dataframe(df.head(50), use_container_width=True)
        st.subheader("Missing values")
        missing = df.isna().sum().reset_index()
        missing.columns = ["Column", "Missing values"]
        st.dataframe(missing, use_container_width=True)
        st.subheader("Numeric summary")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

elif page == "Model Results":
    st.subheader("Model evaluation results")
    metrics_path = RESULTS_DIR / "model_metrics.csv"
    transformer_path = RESULTS_DIR / "transformer_metrics.csv"
    tables = []
    for path in [metrics_path, transformer_path]:
        if path.exists():
            tables.append(pd.read_csv(path))
    if tables:
        metrics = pd.concat(tables, ignore_index=True)
        st.dataframe(metrics, use_container_width=True)
        metric_cols = [c for c in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"] if c in metrics.columns]
        if metric_cols:
            chart = metrics.melt(id_vars="model", value_vars=metric_cols, var_name="Metric", value_name="Score")
            st.plotly_chart(px.bar(chart, x="Metric", y="Score", color="model", barmode="group", title="Model comparison"), use_container_width=True)
    else:
        st.info("No model results yet. Run train.py, and optionally compare_models.py.")
    if df is not None and find_review_column(df) and model is not None:
        st.subheader("Review aspect summary")
        review_col = find_review_column(df)
        sample_reviews = df[review_col].dropna().astype(str).head(40).tolist()
        st.write(gemini_summary(sample_reviews, "all available sentiments"))

st.sidebar.caption("Academic project prototype. Predictions and summaries can be wrong; do not use them for medical or other high-stakes decisions.")
