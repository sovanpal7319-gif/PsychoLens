import importlib.util
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path as RatingPath
from pydantic import BaseModel, Field, field_validator
from scipy.special import expit

from .rating_policy import rating_with_feedback
from .review_validation import clean_review_text, review_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FULL_RULES_PATH = RESULTS_DIR / "Term_Project_Apriori_Association_Rules.csv"
DISPLAY_RULES_PATH = RESULTS_DIR / "rating_rules_display.csv"
MODEL_PATH = ROOT / "models" / "review_classifier.json"

EXPECTED_ENCODER = "BAAI/bge-small-en-v1.5"
EXPECTED_LABELS = {
    "SDT_Competence",
    "SDT_Relatedness",
    "SET_Benefit",
    "SET_Cost",
    "SET_Value",
    "Expectation_Violation",
    "Satisfaction",
    "Frustration",
}


def _load_rules() -> tuple[pd.DataFrame, str, bool]:
    """Load precomputed Apriori rules from the full-precision CSV or display snapshot."""
    if FULL_RULES_PATH.is_file():
        return pd.read_csv(FULL_RULES_PATH), FULL_RULES_PATH.name, False
    if DISPLAY_RULES_PATH.is_file():
        return pd.read_csv(DISPLAY_RULES_PATH), DISPLAY_RULES_PATH.name, True
    raise FileNotFoundError(
        f"Missing rules file: expected {FULL_RULES_PATH} or {DISPLAY_RULES_PATH}"
    )


rules, RULES_SOURCE, IS_DISPLAY_SNAPSHOT = _load_rules()
app = FastAPI(title="Review Psychology")


def _has_punkt_tokenizer() -> bool:
    """Return whether an NLTK sentence tokenizer resource is available locally."""
    try:
        import nltk

        for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
            try:
                nltk.data.find(resource)
                return True
            except LookupError:
                continue
        return False
    except ImportError:
        return False


def _review_status_payload() -> dict:
    """Inspect review inference readiness without triggering model downloads."""
    model_exists = MODEL_PATH.is_file()
    deps_installed = (
        importlib.util.find_spec("sentence_transformers") is not None
        and importlib.util.find_spec("nltk") is not None
    )
    tokenizer_ready = _has_punkt_tokenizer()

    if not model_exists:
        return {
            "model_ready": False,
            "model_exists": False,
            "model_path": "models/review_classifier.json",
            "tokenizer_ready": tokenizer_ready,
            "dependencies_installed": deps_installed,
            "rules_source": RULES_SOURCE,
            "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
            "message": "Add the notebook 4 export to models/review_classifier.json.",
        }

    try:
        bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        heads = bundle["labels"]
        names = [h["name"] for h in heads]
        if (
            len(names) != 8
            or set(names) != EXPECTED_LABELS
            or bundle.get("encoder") != EXPECTED_ENCODER
        ):
            raise ValueError("Unexpected model export schema.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "model_ready": False,
            "model_exists": True,
            "model_path": "models/review_classifier.json",
            "tokenizer_ready": tokenizer_ready,
            "dependencies_installed": deps_installed,
            "rules_source": RULES_SOURCE,
            "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
            "message": f"Invalid model export at models/review_classifier.json: {exc}",
        }

    if not deps_installed or not tokenizer_ready:
        return {
            "model_ready": False,
            "model_exists": True,
            "model_path": "models/review_classifier.json",
            "tokenizer_ready": tokenizer_ready,
            "dependencies_installed": deps_installed,
            "rules_source": RULES_SOURCE,
            "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
            "message": "Check the review dependencies (sentence-transformers, nltk) and punkt_tab tokenizer.",
        }

    return {
        "model_ready": True,
        "model_exists": True,
        "model_path": "models/review_classifier.json",
        "tokenizer_ready": True,
        "dependencies_installed": True,
        "rules_source": RULES_SOURCE,
        "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
        "message": "Review classifier is ready.",
    }


@app.get("/health")
def health():
    """Return service health, rules source, and review classifier readiness."""
    status = _review_status_payload()
    return {"status": "ok", **status}


@app.get("/reviews/status")
def review_status():
    """Return whether the fitted Notebook 4 classifier export and dependencies are ready."""
    return _review_status_payload()


@app.get("/ratings/{rating}")
def rating_results(rating: int = RatingPath(..., ge=1, le=5)):
    """Return precomputed Rating -> Psychological Constructs Apriori rules ranked by Lift."""
    group = rules.loc[rules["Rating"].eq(rating)].sort_values(
        ["Lift", "Confidence"], ascending=[False, False]
    )
    mining_sample_size = (
        int(rules["Mining_sample_size"].iloc[0])
        if "Mining_sample_size" in rules.columns and not rules.empty
        else None
    )
    if group.empty:
        return {
            "rating": rating,
            "included": None,
            "total": None,
            "mining_sample_size": mining_sample_size,
            "source_file": RULES_SOURCE,
            "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
            "individual": [],
            "combinations": [],
        }
    fields = [
        "Constructs",
        "Support_count",
        "Support",
        "Confidence",
        "Lift",
        "P_value",
        "P_adjusted_BH",
        "Significant_BH",
        "Cramers_V",
        "Strength",
    ]
    return {
        "rating": rating,
        "included": int(group["Included_at_rating"].iloc[0]),
        "total": int(group["Reviews_at_rating"].iloc[0]),
        "mining_sample_size": mining_sample_size,
        "source_file": RULES_SOURCE,
        "is_display_snapshot": IS_DISPLAY_SNAPSHOT,
        "individual": group.loc[group["N_constructs"].eq(1), fields].to_dict("records"),
        "combinations": group.loc[group["N_constructs"].gt(1), fields].to_dict("records"),
    }


class Review(BaseModel):
    text: str = Field(..., max_length=20000)

    @field_validator("text")
    @classmethod
    def validate_review_text(cls, raw_text: str) -> str:
        error = review_error(raw_text)
        if error:
            raise ValueError(error)
        return raw_text


@lru_cache(maxsize=1)
def _load_review_model_cached(mtime_ns: int):
    """Load the exported logistic regression heads and BGE encoder for a given file mtime."""
    from sentence_transformers import SentenceTransformer

    bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    heads = bundle["labels"]
    names = [h["name"] for h in heads]
    if (
        len(names) != 8
        or set(names) != EXPECTED_LABELS
        or bundle.get("encoder") != EXPECTED_ENCODER
    ):
        raise ValueError("Unexpected model export")
    encoder = SentenceTransformer(bundle["encoder"])
    weights = np.array([h["weights"] for h in heads], dtype=float)
    bias = np.array([h["intercept"] for h in heads], dtype=float)
    thresholds = np.array([h["threshold"] for h in heads], dtype=float)
    if weights.shape != (8, encoder.get_sentence_embedding_dimension()):
        raise ValueError("Encoder dimension does not match classifier weights")
    return encoder, names, weights, bias, thresholds


def load_review_model():
    """Validate model export presence and return cached encoder and classifier parameters."""
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Add the notebook 4 export to models/review_classifier.json.")
    return _load_review_model_cached(MODEL_PATH.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _rating_model(mtime_ns: int):
    import joblib
    return joblib.load(ROOT / "models" / "rating_predictor.joblib")


@app.post("/predict-rating")
def predict_rating(review: Review):
    text = clean_review_text(review.text)
    if not text:
        raise HTTPException(422, "Enter a review containing text.")
    words = re.findall(r"[a-z]+", text.lower())
    path = ROOT / "models" / "rating_predictor.joblib"
    if not path.is_file():
        raise HTTPException(503, "Train the star rating model first.")
    model = _rating_model(path.stat().st_mtime_ns)
    # For a standalone opinion, rank only stars compatible with its polarity.
    opinion = re.fullmatch(
        r"(?:(?:(?:the|this|my) )?(?:product|item|device|phone|laptop|tablet|computer|it) "
        r"(?:(?:is|was) )?)?(?P<neg>not )?(?:(?:too|very|really|so|extremely) )?"
        r"(?P<adj>bad|terrible|awful|horrible|poor|good|great|excellent|amazing)",
        " ".join(words),
    )
    if opinion:
        negative = opinion["adj"] in {"bad", "terrible", "awful", "horrible", "poor"}
        low, high = (1, 2) if negative else (4, 5)
        if opinion["neg"]:
            low, high = (3, 5) if negative else (1, 3)
        scores = model.decision_function([text])[0]
        allowed = (model.classes_ >= low) & (model.classes_ <= high)
        rating = model.classes_[allowed][scores[allowed].argmax()]
    else:
        rating = model.predict([text])[0]
    return rating_with_feedback(review.text, int(rating))


@app.post("/reviews")
def review_results(review: Review):
    """Clean review text, split into sentences, embed with BGE, and apply fitted thresholds."""
    text = clean_review_text(review.text)
    if not text:
        raise HTTPException(422, "Enter a review containing text.")
    try:
        encoder, names, weights, bias, thresholds = load_review_model()
        from nltk.tokenize import sent_tokenize

        sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
    except HTTPException:
        raise
    except (ImportError, LookupError, OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            503, "Check the review dependencies, tokenizer and fitted model export."
        ) from exc
    if not sentences:
        raise HTTPException(422, "Enter a review containing text.")
    embeddings = np.asarray(
        encoder.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    )
    hits = expit(embeddings @ weights.T + bias) >= thresholds
    return {
        "sentence_count": len(sentences),
        "constructs": [
            {
                "name": name,
                "threshold": float(thresholds[i]),
                "sentences": [s for s, hit in zip(sentences, hits[:, i]) if hit],
            }
            for i, name in enumerate(names)
            if hits[:, i].any()
        ],
    }
