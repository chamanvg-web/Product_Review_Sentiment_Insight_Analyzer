# Product Review Sentiment & Insight Analyzer

An academic project that analyzes Flipkart product reviews using a TF-IDF + Logistic Regression baseline, an optional pretrained Hugging Face sentiment model, a Streamlit dashboard, and optional Gemini summaries.

## 1. Requirements
- Windows 10/11
- Python 3.10 or 3.11 recommended
- Visual Studio Code
- Internet connection for package installation and optional Hugging Face/Gemini features

## 2. Put the dataset in the project
Download the CSV from the Kaggle dataset page supplied for this project. Extract the downloaded ZIP if necessary. Copy the actual `.csv` file into `dataset/`.

The code looks for CSV files in `dataset/`. Do not put the ZIP file there without extracting it. Do not rename the CSV unless you want to.

The training script attempts to detect common review columns (such as `Review`, `review_text`, `content`, `text`) and sentiment columns (`Sentiment`, `label`) or rating columns (`rating`, `score`, `stars`). If your columns have different names, add them to the candidate lists near the top of `train.py`.

## 3. Open in VS Code
Choose File > Open Folder, then select the `product_review_analyzer` folder. The Explorer icon is the first icon on the left; shortcut: Ctrl+Shift+E.

## 4. Create a virtual environment
Open the VS Code integrated terminal: Terminal > New Terminal.

Run these commands one at a time:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run this once in the VS Code terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
Then activate again:
```powershell
.\.venv\Scripts\Activate.ps1
```

## 5. Train the baseline model
In the VS Code terminal:
```powershell
python train.py
```
This creates:
- `models/sentiment_model.pkl`
- `models/tfidf_vectorizer.pkl`
- `results/model_metrics.csv`
- `results/test_predictions.csv`

The training script uses a stratified 80/20 train/test split and reports accuracy, weighted precision, weighted recall and weighted F1-score.

## 6. Start the app
```powershell
streamlit run app.py
```
A browser tab should open. If not, the terminal prints a local address; Ctrl+click it.

## 7. Optional Hugging Face comparison
Install the additional packages:
```powershell
pip install -r requirements-transformers.txt
```
Then:
```powershell
python compare_models.py
```
This evaluates a pretrained DistilBERT sentiment model on up to 200 positive/negative examples. It is not fine-tuned on Flipkart data, so explain this limitation in your report.

## 8. Optional Gemini summary
1. Copy `.env.example` and name the copy `.env`.
2. Open `.env` in VS Code.
3. Replace the placeholder with your own Gemini API key.
4. Do not share the key or upload `.env` to GitHub.
5. Restart Streamlit.

The app uses the Google GenAI Python SDK. If the selected model name is unavailable to your API key, change `GEMINI_MODEL` in `.env` to a model currently available in your Google AI Studio account.

## 9. Four syllabus stages
### Design
- Define labels: positive, negative and neutral (when the dataset supports it).
- Aspect categories in this prototype: price/value, quality, delivery, performance, design, customer service.
- Test plan: positive, negative, neutral, very short, empty, misspelled and mixed/sarcastic reviews.

### Implementation
- Clean text and labels.
- TF-IDF converts text into numerical features.
- Logistic Regression learns to classify those features.
- Streamlit provides the interface.
- Optional DistilBERT comparison and Gemini summaries.

### Testing
- Use the held-out 20% test split.
- Report accuracy, precision, recall and F1-score.
- Inspect at least 50 predictions manually when your dataset is large enough.
- Test edge cases such as short text, spelling errors, sarcasm and mixed opinions.

### Results
- Compare model metrics in the Model Results page.
- Discuss the best and worst aspects found.
- Mention limitations: keyword aspect detection is simple, the pretrained Transformer is general-domain, and sentiment predictions can be wrong.

## 10. Common errors
- **No CSV found:** ensure a real `.csv` file is inside `dataset/`, not only a ZIP.
- **Review column not detected:** check the CSV column names and add the actual name to `REVIEW_CANDIDATES` in `train.py` and the app's `find_review_column`.
- **No sentiment/rating column:** add the actual label/rating column name to the candidate lists in `train.py`.
- **Module not found:** activate `.venv` and run `pip install -r requirements.txt`.
- **Model not trained:** run `python train.py` successfully before opening prediction features.
- **Gemini unavailable:** the app still works without a Gemini key; only the AI summary feature needs it.

## Academic note
This is an educational prototype, not a product safety or medical decision system. Do not treat model outputs as verified facts.
