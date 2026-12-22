"""Shared, model-free input checks for Streamlit and FastAPI."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def clean_review_text(raw_text: str) -> str:
    """Apply Notebook 1 text cleaning: strip HTML tags, URLs, and extra whitespace."""
    text = re.sub(r"<[^>]+>", " ", str(raw_text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Snapshot of the rating model's ASCII word features (3+ letters). Keeping it
# separate lets /reviews validate text without loading the star predictor.
REVIEW_WORDS = frozenset(
    (ROOT / "models" / "review_words.txt").read_text(encoding="ascii").split()
)
GENERIC_WORDS = {
    "the", "a", "an", "this", "my", "is", "was", "it", "product", "item", "device",
    "phone", "laptop", "tablet", "computer", "too", "very", "really", "so", "extremely",
    "quite", "rather", "not", "just", "seems", "feels", "looks", "much", "and", "for",
    "with", "but", "that", "are", "has", "have", "you", "hello", "hey", "world", "test",
}


def _has_review_words(tokens: list[str]) -> bool:
    """Require recognizable words beyond generic fillers and product names."""
    words = [
        word for word in tokens
        if word not in GENERIC_WORDS and (len(word) >= 3 or word == "ok")
    ]
    # Allow unfamiliar brands and typos, but avoid scoring mostly random letters.
    known = sum(len(word) for word in words if word in _KNOWN_WORDS)
    return known > 0 and 3 * known >= sum(map(len, words))


_OPINIONS = set("""
    good great excellent bad awful poor amazing awesome perfect horrible terrible ok okay
    fine nice decent fantastic disappointed disappointing satisfied happy unhappy impressed
    pleased best worst recommend recommended worth overpriced fair cheap expensive value
    superb beautiful reliable unreliable useful useless wonderful waste garbage trash junk
    fast slow quick easy hard clean dirty flawless functional cool average mediocre meh
    love loves loved loving liked hate hated dislike sucks scam fake genuine brilliant
    broken damaged scratched cracked faulty defective dead unusable missing late noisy
    smooth buggy laggy unresponsive durable solid frustrating pathetic dissatisfied
    exceptional incredible outstanding amaze atrocious abysmal horrendous unacceptable
    subpar underwhelming impeccable better worse favorite regretted
    affordable weak strong bright clear blurry loud quiet light heavy
    locked swollen scratches scratch dent dents marks issue issues problem
    problems wrong lag lagging delayed incompatible hot overheating heating
    responsive crisp sharp original dusty loose torn shattered wear super helpful
    unhelpful lightweight comfortable uncomfortable wastage wow
""".split())
_SUBJECTS = set("""
    product item device phone smartphone laptop tablet computer pc desktop monitor
    iphone ipad galaxy samsung macbook watch headphones earbuds speaker tv console
    printer ink cartridge cartridges drive storage memory ram mouse buttons keys
    touchscreen wifi bluetooth microphone package accessories power
    battery screen display keyboard camera sound audio charger port case box cable
    quality condition performance speed price cost purchase order experience delivery
    shipping packaging service support seller warranty replacement refund return
    refurbished renewed money deal budget setup hardware software features
    remote sim stick volume connectivity charge size shape capacity
    buy brand model dell hp lenovo pixel ps xbox gift
""".split())
_OBSERVATIONS = set("""
    works worked working runs running performs performing lasts lasted drains drained
    dies died overheats overheated freezes froze crashes crashed broke failed stopped
    shuts restarted disconnected charging charges holds installed included
    arrived delivered received returned refunded ordered purchased bought expected
    advertised replaced paid came sent got using used tested repaired
    connects recognized printing
""".split())
_KNOWN_WORDS = REVIEW_WORDS | _OPINIONS | _OBSERVATIONS | _SUBJECTS
_REVIEW_PHRASE = re.compile(
    r"\b(?:as (?:advertised|described|expected|promised)|like new|brand new|"
    r"no (?:issues|problems|complaints|scratches|charger|cable|sound|power|signal|response)|"
    r"(?:buy|order|purchase) (?:it |this |these )?again|quality product|"
    r"(?:don t|do not|never) (?:buy|purchase|recommend)|(?:met|exceeded) (?:all |my )?(?:needs|expectations)|"
    r"(?:easy|hard|difficult) to (?:use|install|set up)|what i (?:expected|wanted|was looking for)|"
    r"worth (?:it|every penny)|waste of money|(?:highly |would |i )recommend|"
    r"(?:lasts|lasted) (?:all|only|a|one|two|three|hours|days|months)|"
    r"(?:stopped|quit) (?:charging|working|responding)|"
    r"(?:not|won t|doesn t|didn t|can t|never) (?:charge|work|working|start|turn on|boot|connect|last)|"
    r"(?:works?|worked|runs?|performs?|looks?|feels?|charges) (?:well|fine|great|good|perfectly|smoothly|slowly|quickly)|"
    r"(?:love|like|hate|loved|liked|returned|bought) (?:it|this one)|"
    r"(?:it|everything) (?:works|worked|broke|died|failed|overheats|freezes|crashes))\b"
)
_MODIFIERS = set("""
    very so not too really extremely quite absolutely highly pretty and but just
    far all at totally overall much definitely the is was it its s i am m im this
    everything looks feels seems runs works worked working still perfectly well
    with thanks for now
""".split())


def _has_review_evidence(text: str, words: list[str]) -> bool:
    """Look for an experience, a contextual opinion, or a brief standalone verdict."""
    normalized = " ".join(words)
    if text.endswith("?") and not re.search(r"[.!?]\s", text):
        return False
    if _REVIEW_PHRASE.search(normalized):
        return True
    tokens = set(words)
    has_subject = any(word in _SUBJECTS or word.removesuffix("s") in _SUBJECTS for word in tokens)
    # Two independent signals allow statements such as "the screen cracked"
    # and "arrived broken", even when the writer omits the product name.
    has_opinion = not tokens.isdisjoint(_OPINIONS)
    has_observation = not tokens.isdisjoint(_OBSERVATIONS)
    if sum((has_subject, has_opinion, has_observation)) >= 2:
        return True
    if has_subject and re.search(r"\d+\s*(?:%|hours?\b|minutes?\b|mah\b)", text, re.I):
        return True
    if normalized in {"works", "overheats", "freezes", "crashes", "died", "broke", "failed"}:
        return True
    # Keep short opinions such as "Not very good" without accepting arbitrary
    # sentences simply because they contain an adjective ("Good morning").
    for clause in re.split(r"[.!;,]+", text.lower()):
        terms = set(re.findall(r"[a-z]+", clause))
        if terms & _OPINIONS and terms.difference(_OPINIONS).issubset(_MODIFIERS):
            return True
    return False


def review_error(raw_text: str) -> str | None:
    """Return a user-facing reason to decline a prediction, if any."""
    text = clean_review_text(raw_text)
    if not re.search(r"[a-zA-Z]", text):
        return "Please describe the product in words so we can analyze your review."
    # Recognize command syntax at the start, not technical words inside a review.
    candidate = re.sub(r"^```(?:\w+)?\s*", "", text).lstrip("` ")
    command = re.compile(
        r"^(?:\$\s+|>\s+)?(?:sudo\s+)?(?:"
        r"(?:python(?:\d+(?:\.\d+)?)?|py)(?:\.exe)?\s+-(?:m|c)\s+|"
        r"pip(?:3)?\s+(?:install|uninstall|download|freeze|list|show)\b|"
        r"(?:uv\s+pip|conda|npm|yarn)\s+(?:install|uninstall|add|remove)\b|"
        r"(?:git\s+(?:clone|status|pull|push)|streamlit\s+run)\b"
        r")", re.IGNORECASE,
    )
    if command.match(candidate):
        return "This looks like a terminal command. Please enter a product review."
    words = re.findall(r"[a-z]+", text.lower())
    if not _has_review_words(words) or not _has_review_evidence(text, words):
        return (
            "Please describe what you liked or disliked about the product. "
            "For example, “The battery lasts all day.”"
        )
    return None
