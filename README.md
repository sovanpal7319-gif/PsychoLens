# Review Psychology — Streamlit and FastAPI

Extract the ZIP, open the review-psychology folder, and open two terminals there.
Use the same Python 3.11 environment in both terminals.

Terminal 1
    python -m pip install -r requirements.txt
    python -m uvicorn backend.main:app --port 8010

Terminal 2
    python -m streamlit run frontend/app.py

Open http://localhost:8501. Select Rating 4 to check the demo. The final research
CSV should show 192 matching SDT_Competence reviews and 61.15% confidence.

## Sentence-level construct predictions

Install the review dependencies and English tokenizer before starting the two services:

    python -m pip install -r requirements-review.txt
    python -m nltk.downloader punkt_tab

Analyze review runs the rating predictor and the eight sentence-level classifiers. The dashboard shows supporting sentences separately from Apriori associations. The application uses models/review_classifier.json and the BAAI/bge-small-en-v1.5 encoder (downloaded on first use unless already cached).

The form and both prediction endpoints share the checks in `backend/review_validation.py`.
They reject common terminal commands and inputs with too few recognizable review words.
They also look for a brief opinion, a product observation, or a phrase describing a
customer experience. For example, “Your name” gets a prompt to describe the product,
while “Terrible” and “It stopped working” can be analyzed.

Keep `models/review_words.txt` with the app. It contains
the rating model's alphabetic ASCII words of at least three letters, exported from
the fitted word vectorizer. After excluding generic terms and short fragments,
at least one third of the remaining letters must belong to recognized words.
These rules can miss unusual feedback or accept unrelated text that resembles a review.
They do not change the trained models or their scores.

## Rating model evaluation

Run the comparison without replacing the deployed predictor.

    python models/train_total_rating.py Total_Dataset.xlsx --evaluate-only

The script splits reviews by rating using a stratified 80/20 split with seed 42.
It fits each model on the training split and writes precision, recall, F1 and
support to `results/rating_f1.csv` before any app rules. Macro F1 gives each
star rating equal weight. Weighted F1 weights ratings by their test counts.
Classes with no correct predictions receive zero F1.

## Star estimates for reviews that report faults

The rating model can give five stars to a complaint such as “The battery drains
quickly.” A rule in `backend/rating_policy.py` caps high estimates at four stars
when it detects both praise and a fault, or three when it detects only a fault.
It checks for nearby negation and skips explicit five-star ratings. The limits
are presentation choices, not learned thresholds or measured accuracy gains.
Unusual wording, quoted complaints and resolved problems can still be misread.

When the rule changes the estimate, the dashboard shows the original prediction
and the reason. The API returns the adjusted value in `predicted_rating` and adds
`model_rating` and `adjustment`. The association tables use the displayed estimate.
The sentence-level construct classifier runs independently.

To rebuild the classifier from the manually annotated Notebook 4 workbook:

    python models/train_constructs.py "path/to/Total_Dataset_with_manual_annotations.xlsx"

Training selects each threshold on validation data and prints held-out scores before exporting the model.
