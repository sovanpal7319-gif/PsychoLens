"""Explainable limits on high star estimates for explicit product faults."""

import re

from .review_validation import clean_review_text


_CLAUSE = re.compile(r"[.!?,;:\n]+|\b(?:but|however|although|yet|whereas|and)\b")
_PRAISE = re.compile(
    r"\b(?:good|great|excellent|perfect|amazing|fantastic|awesome|happy|satisfied|"
    r"impressed|pleased|nice|beautiful|gorgeous|love[ds]?|like new|as described|"
    r"(?:works?|worked|runs?|performs?) (?:well|fine|smoothly|perfectly)|"
    r"(?:otherwise|everything) (?:was |is )?fine)\b"
)
_FAULT = re.compile(
    r"\b(?:"
    r"(?:drain(?:s|ed|ing)?|dies?|died|dying|runs? out|ran out) "
    r"(?:(?:too|so|really|very|quite|extremely|pretty) )*(?:fast|quickly|rapidly|soon)|"
    r"(?:stopped|quit) (?:working|charging|responding)|"
    r"(?:won't|can't|doesn't|didn't|will not|does not|did not|cannot) "
    r"(?:work|charge|turn on|power up|boot|connect|hold a charge)|"
    r"overheats|overheating|crashes|freezes|defective|faulty|unusable|"
    r"broken|cracked|damaged|scratched|dead on arrival|dead pixels?|"
    r"(?:battery(?: life)?|screen|display|camera|sound|performance|condition) "
    r"(?:is |was )?(?:very |really )?(?:terrible|awful|horrible|poor|bad|dead)|"
    r"(?:terrible|awful|horrible|poor|bad|dead) (?:battery|screen|display|camera|sound|performance|condition)"
    r")\b"
)
_NEGATED = re.compile(
    r"\b(?:no|not|never|nothing|without|isn't|wasn't|doesn't|don't|didn't|hasn't|haven't)"
    r"(?: [a-z']+){0,3} $"
)


def _asserted(pattern: re.Pattern, clause: str) -> bool:
    return any(
        not _NEGATED.search(clause[max(0, match.start() - 64):match.start()])
        for match in pattern.finditer(clause)
    )


def rating_with_feedback(text: str, rating: int) -> dict:
    """Keep the model estimate unless it exceeds the applicable upper limit."""
    result = {"predicted_rating": rating}
    if rating <= 3:
        return result

    text = clean_review_text(text).lower().replace("’", "'")
    if re.search(r"\b(?:five|5)\s*(?:out of 5|/\s*5|[- ]?stars?)\b", text):
        return result
    clauses = _CLAUSE.split(text)
    if not any(_asserted(_FAULT, clause) for clause in clauses):
        return result

    mixed = any(_asserted(_PRAISE, clause) for clause in clauses)
    limit = 4 if mixed else 3
    if rating <= limit:
        return result
    return {
        "predicted_rating": limit,
        "model_rating": rating,
        "adjustment": "mixed_feedback" if mixed else "product_fault",
    }
