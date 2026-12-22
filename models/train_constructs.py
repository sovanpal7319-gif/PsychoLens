"""Rebuild the eight Notebook 4 heads from the manually annotated workbook."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["SDT_Competence", "SDT_Relatedness", "SET_Benefit", "SET_Cost",
          "SET_Value", "Expectation_Violation", "Satisfaction", "Frustration"]
ENCODER = "BAAI/bge-small-en-v1.5"


def train(workbook):
    rows = pd.read_excel(workbook).dropna(subset=["Sentence", "_match_key", *LABELS])
    if rows.groupby("_match_key")[LABELS].nunique().gt(1).any().any():
        raise ValueError("Conflicting manual labels for a normalized sentence.")
    rows = rows.drop_duplicates("_match_key")
    y = rows[LABELS].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Manual labels must be binary.")
    def split(labels, count):
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=count, random_state=42)
        return next(splitter.split(np.zeros(len(labels)), labels))
    tr, rest = split(y, 137)
    v, t = split(y[rest], 62)
    val, test = rest[v], rest[t]
    embeddings = SentenceTransformer(ENCODER).encode(rows.Sentence.tolist(),
        batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    heads, predictions = [], []
    for i, label in enumerate(LABELS):
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        clf.fit(embeddings[tr], y[tr, i])
        scores = clf.predict_proba(embeddings[val])[:, 1]
        threshold = max(np.arange(.10, .91, .05), key=lambda th:
            f1_score(y[val, i], scores >= th, zero_division=0))
        predictions.append(clf.predict_proba(embeddings[test])[:, 1] >= threshold)
        heads.append(dict(name=label, weights=clf.coef_[0].tolist(),
                          intercept=float(clf.intercept_[0]), threshold=float(threshold)))
    pred = np.array(predictions).T
    print("Split:", len(tr), len(val), len(test), "Macro/Micro F1 and exact match:",
          f1_score(y[test], pred, average="macro"), f1_score(y[test], pred, average="micro"),
          accuracy_score(y[test], pred))
    output = Path(__file__).with_name("review_classifier.json")
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(encoder=ENCODER, labels=heads)), encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    train(sys.argv[1])
