# Run in the fitted notebook 4 kernel with: %run -i export_from_notebook4.py
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

expected_labels = {
    "SDT_Competence",
    "SDT_Relatedness",
    "SET_Benefit",
    "SET_Cost",
    "SET_Value",
    "Expectation_Violation",
    "Satisfaction",
    "Frustration",
}

if len(label_columns) != 8 or len(best_thresholds) != 8:
    raise ValueError("Expected eight labels and eight validation-selected thresholds.")
if set(label_columns) != expected_labels:
    raise ValueError(f"Unexpected label set: {label_columns}")

heads = []
for name, threshold in zip(label_columns, best_thresholds):
    model = lr_models[name]
    assert list(model.classes_) == [0, 1], f"Unexpected classes for {name}: {model.classes_}"
    weights = model.coef_[0]
    bias = float(model.intercept_[0])
    if "X_val_embeddings" in globals():
        np.testing.assert_allclose(
            expit(X_val_embeddings @ weights + bias),
            model.predict_proba(X_val_embeddings)[:, 1],
        )
    heads.append(
        {
            "name": name,
            "weights": weights.tolist(),
            "intercept": bias,
            "threshold": float(threshold),
        }
    )

path = Path("review_classifier.json")
path.write_text(
    json.dumps({"encoder": "BAAI/bge-small-en-v1.5", "labels": heads}, indent=2),
    encoding="utf-8",
)
print(f"Exported {len(heads)} classifier heads to {path.resolve()}")
print("Place this file at: review-psychology/models/review_classifier.json")

try:
    from google.colab import files

    files.download(str(path))
except ImportError:
    pass
