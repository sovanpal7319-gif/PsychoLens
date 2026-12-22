# PsychoLens

**Understanding consumer experiences with refurbished electronics through review analysis.**

PsychoLens is a term project that combines text analytics, machine learning, and psychological constructs to explore customer reviews. A Streamlit dashboard connects to a FastAPI backend to estimate star ratings, identify constructs in individual sentences, and explore precomputed Apriori association rules.

## Features

- **Explore a rating:** View individual constructs and construct combinations associated with one- to five-star reviews, including support, confidence, lift, and significance statistics.
- **Analyze a review:** Estimate a star rating and identify psychological constructs with supporting sentences from the review.
- **Inspect rating adjustments:** See when a feedback rule changes the model's rating estimate and why.
- **Evaluate models:** Compare Logistic Regression and Linear SVM rating predictors using held-out data.

The sentence classifier covers eight constructs: `SDT_Competence`, `SDT_Relatedness`, `SET_Benefit`, `SET_Cost`, `SET_Value`, `Expectation_Violation`, `Satisfaction`, and `Frustration`.

## Technology

Python 3.11, Streamlit, FastAPI, scikit-learn, Sentence Transformers, NLTK, pandas, and NumPy. Sentence classification uses the `BAAI/bge-small-en-v1.5` encoder and trained classifier weights stored in the repository.

## Getting started

Run the following commands in PowerShell. Install Python 3.11 and Git first.

### 1. Clone the repository

```powershell
git clone https://github.com/sovanpal7319-gif/PsychoLens.git
cd PsychoLens
```

If you already have the project locally, open a terminal in its root folder instead.

### 2. Create an environment and install dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-review.txt
.\.venv\Scripts\python.exe -m nltk.downloader punkt_tab
```

`requirements-review.txt` includes the base dependencies from `requirements.txt` as well as the sentence-classification dependencies. An internet connection is needed for installation and the encoder's first download; the first review analysis may take longer while the encoder loads.

### 3. Start the backend

In the first terminal, from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8010
```

### 4. Start the dashboard

Open a second terminal in the same folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Keep both terminals running, then open:

- **Dashboard:** http://localhost:8501
- **API documentation:** http://localhost:8010/docs
- **Backend health:** http://localhost:8010/health

Use **Explore a rating** to browse existing association rules, or **Analyze a review** to enter customer feedback such as "The battery drains quickly, but the screen looks great."

## Project structure

```text
PsychoLens/
|-- backend/                  # FastAPI endpoints, input checks, and rating rules
|-- frontend/                 # Streamlit dashboard
|-- models/                   # Trained models, vocabulary, and training scripts
|-- results/                  # Association rules and evaluation results
|-- Term_Project_*.ipynb       # Research notebooks
|-- TermProject6.ipynb         # Additional research notebook
|-- Total_Dataset.xlsx        # Dataset used for rating evaluation
|-- requirements.txt          # Base application dependencies
|-- requirements-review.txt   # Full review-analysis dependencies
`-- review_psychology_report.tex
```

Keep these files available when running the application:

- `models/rating_predictor.joblib`
- `models/review_classifier.json`
- `models/review_words.txt`
- `results/Term_Project_Apriori_Association_Rules.csv`

## Model evaluation and training

### Evaluate star-rating models

```powershell
.\.venv\Scripts\python.exe models/train_total_rating.py Total_Dataset.xlsx --evaluate-only
```

This compares Logistic Regression and Linear SVM with a stratified 80/20 train/test split and random seed 42. It writes precision, recall, F1, and support to `results/rating_f1.csv` without replacing the deployed predictor. Scores describe model predictions before the application's rating adjustments. Macro F1 weights rating classes equally; weighted F1 accounts for their frequency.

### Rebuild the sentence classifier

Supply the manually annotated Notebook 4 workbook:

```powershell
.\.venv\Scripts\python.exe models/train_constructs.py "path/to/Total_Dataset_with_manual_annotations.xlsx"
```

The workbook must contain `Sentence`, `_match_key`, and binary columns for all eight constructs. Training selects prediction thresholds on validation data, prints held-out scores, and replaces `models/review_classifier.json`.

## Interpreting the results

**Sentence predictions and association rules answer different questions.** The sentence classifier identifies constructs in the submitted text. Apriori rules describe patterns in the research dataset for a selected rating. Rule confidence is the proportion of reviews at that rating containing a construct or combination; it is not the classifier's certainty about a new review, and an association does not establish causation.

**Star ratings can include a rule-based adjustment.** When the model gives a high rating to text reporting a fault, `backend/rating_policy.py` can cap the estimate at four stars for mixed praise and faults, or three stars for faults alone. It checks nearby negation and skips explicit five-star ratings. The dashboard shows the original prediction when an adjustment occurs. These rules are presentation choices, not measured improvements in model accuracy.

**Input validation is heuristic.** The app checks for recognizable review vocabulary and signs of an opinion, product observation, or customer experience. It can reject unusual valid feedback or accept unrelated text that resembles a review. Quoted complaints, resolved problems, and unfamiliar wording can also affect predictions.
