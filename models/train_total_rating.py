"""Train and evaluate a review-level star predictor from Total_Dataset.xlsx."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC


def train(workbook, *, evaluate_only=False):
    cols = ["Review_Index", "Sentence_ID", "Sentence", "Rating_Numeric"]
    data = pd.read_excel(workbook, usecols=cols).dropna()
    data["order"] = pd.to_numeric(data.Sentence_ID.astype(str).str.split("_").str[-1])
    data = data.sort_values(["Review_Index", "order"])
    groups = data.groupby("Review_Index")
    rows = groups.agg(text=("Sentence", " ".join), stars=("Rating_Numeric", "first"))
    rows = rows.loc[groups.Rating_Numeric.nunique().eq(1)]
    rows.text = rows.text.str.lower().str.split().str.join(" ")
    rows = rows[rows.text.ne("") & rows.stars.isin(range(1, 6))].drop_duplicates()
    rows = rows[~rows.text.duplicated(keep=False)]
    x, y = rows.text, rows.stars.astype(int)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, stratify=y, random_state=42, test_size=0.2
    )
    def words():
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50000)

    baseline = make_pipeline(words(), LogisticRegression(max_iter=2000))
    features = FeatureUnion([("word", words()), ("character", TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=60000,
        sublinear_tf=True))])
    model = make_pipeline(features, LinearSVC(class_weight="balanced", random_state=42))
    print("Reviews", len(y), "held out", len(test_y),
          "test counts", test_y.value_counts().sort_index().tolist())
    results = []
    for name, candidate in [("Logistic Regression", baseline), ("Linear SVM", model)]:
        prediction = candidate.fit(train_x, train_y).predict(test_x)
        report = classification_report(
            test_y, prediction, labels=[1, 2, 3, 4, 5], output_dict=True, zero_division=0
        )
        print(f"{name}: macro F1 {report['macro avg']['f1-score']:.2%}, "
              f"weighted F1 {report['weighted avg']['f1-score']:.2%}, "
              f"MAE {mean_absolute_error(test_y, prediction):.3f} stars")
        for label in ("macro avg", "weighted avg", "1", "2", "3", "4", "5"):
            metrics = report[label]
            results.append({
                "model": name, "rating": label, "support": int(metrics["support"]),
                "precision": metrics["precision"], "recall": metrics["recall"],
                "f1": metrics["f1-score"],
            })
    output = Path(__file__).resolve().parents[1] / "results" / "rating_f1.csv"
    output.parent.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False, float_format="%.8f")
    if evaluate_only:
        return
    model.fit(x, y)
    target = Path(__file__).with_name("rating_predictor.joblib")
    temp = target.with_suffix(".tmp")
    joblib.dump(model, temp, compress=3)
    temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Write held-out scores without replacing the deployed model.")
    args = parser.parse_args()
    train(args.workbook, evaluate_only=args.evaluate_only)
