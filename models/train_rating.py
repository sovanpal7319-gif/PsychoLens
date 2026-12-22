"""Train from Merged_Reviews.xlsx passed as the command-line argument."""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


def train(workbook):
    data = pd.read_excel(workbook, usecols=["Review Content", "Review Rating"]).dropna()
    text = data["Review Content"].astype(str).str.lower().str.split().str.join(" ")
    stars = data["Review Rating"].astype(str).str.extract(
        r"^\s*([1-5])(?:\.0+)?(?:\s*/\s*5|\s+out of 5 stars?)?\s*$", expand=False
    )
    rows = pd.DataFrame({"text": text, "stars": stars}).dropna()
    rows = rows[rows.text.ne("")].drop_duplicates()
    rows = rows[~rows.text.duplicated(keep=False)]
    X, y = rows.text, rows.stars.astype(int)
    if set(y) != set(range(1, 6)):
        raise ValueError("Expected examples of every rating.")
    train_x, test_x, train_y, test_y = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=50000,
                                          sublinear_tf=True),
                          LogisticRegression(max_iter=2000))
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    print(f"Reviews: {len(y)}, held out: {len(test_y)}, "
          f"accuracy: {accuracy_score(test_y, predictions):.3f}, "
          f"majority baseline: {test_y.value_counts(normalize=True).max():.3f}, "
          f"mean absolute star error: {mean_absolute_error(test_y, predictions):.3f}")
    model.fit(X, y)
    joblib.dump(model, Path(__file__).with_name("rating_predictor.joblib"), compress=3)


if __name__ == "__main__":
    train(sys.argv[1])
