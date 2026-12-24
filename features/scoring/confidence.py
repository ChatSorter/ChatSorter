"""Algorithmic confidence scoring for extracted facts.
Replaces model-assigned confidence with deterministic linguistic signals.

Why: the model assigns confidence as part of extraction, but a model that
hallucinates a fact also confidently assigns it high confidence. Separating
scoring from extraction means we can apply consistent rules without relying
on the model to self-assess accuracy.

Score range: 0.0 - 1.0
Facts below 0.6 are dropped before storage (matches existing retrieval gate).
"""

import re


# Hedging language lowers confidence: it signals uncertainty, approximation or hypothetical framing.
HEDGE_PATTERNS = [
    (r"\bi think\b",                          0.15),
    (r"\bi guess\b",                          0.15),
    (r"\bmaybe\b",                            0.12),
    (r"\bprobably\b",                         0.12),
    (r"\bperhaps\b",                          0.12),
    (r"\bsort of\b",                          0.10),
    (r"\bkind of\b",                          0.10),
    (r"\bsomething like\b",                   0.10),
    (r"\baround\b",                           0.08),
    (r"\babout\b",                            0.06),
    (r"\bi might\b",                          0.12),
    (r"\bi could be\b",                       0.12),
    (r"\bi'm not sure\b",                     0.20),
    (r"\bnot sure\b",                         0.15),
    (r"\bi don't know\b",                     0.20),
    (r"\bif i remember\b",                    0.15),
    (r"\bif i recall\b",                      0.15),
    (r"\blets say\b",                         0.25),
    (r"\blet's say\b",                        0.25),
    (r"\bimagine\b",                          0.25),
    (r"\bsuppose\b",                          0.20),
    (r"\bwhat if\b",                          0.25),
    (r"\bif i were\b",                        0.25),
    (r"\bif i was\b",                         0.25),
    (r"\bas if\b",                            0.20),
    (r"\bsay i\b",                            0.20),
    (r"\btheoretically\b",                    0.20),
    (r"\bhypothetically\b",                   0.25),
]


# Certainty signals raise confidence: direct declarative statements.
CERTAINTY_PATTERNS = [
    (r"\bmy name is\b",                       0.10),
    (r"\bi am\b",                             0.05),
    (r"\bi'm\b",                              0.05),
    (r"\bi work as\b",                        0.08),
    (r"\bi work at\b",                        0.08),
    (r"\bi live in\b",                        0.08),
    (r"\bi have\b",                           0.04),
    (r"\bi own\b",                            0.06),
    (r"\bi always\b",                         0.06),
    (r"\bi never\b",                          0.06),
    (r"\bmy favorite\b",                      0.06),
    (r"\bi was born\b",                       0.10),
    (r"\bi graduated\b",                      0.08),
    (r"\bi got promoted\b",                   0.08),
    (r"\bi just got\b",                       0.06),
    (r"\bi recently\b",                       0.05),
    (r"\bactually\b",                         0.04),
    (r"\bdefintely\b",                        0.06),
    (r"\bdefinitely\b",                       0.06),
    (r"\bfor sure\b",                         0.06),
    (r"\babsolutely\b",                       0.06),
]


# Base confidence by fact type: a stated name is almost always right, a stated goal is softer.
FACT_TYPE_BASE = {
    "name":             0.95,
    "age":              0.90,
    "location":         0.88,
    "job":              0.88,
    "relationship":     0.85,
    "pet":              0.85,
    "car":              0.82,
    "diet":             0.82,
    "language":         0.88,
    "religion":         0.80,
    "seniority":        0.85,
    "allergy":          0.90,  # safety-critical — start high
    "profile_fact":     0.82,
    "event_date":       0.85,  # has an explicit date — more verifiable
    "favorite_movie":   0.80,
    "favorite_music":   0.80,
    "favorite_food":    0.80,
    "favorite_book":    0.80,
    "preference":       0.78,
    "hobby":            0.80,
    "learning":         0.78,
    "tool_usage":       0.80,
    "stocks_invested":  0.75,
    "reading":          0.78,
    # Status types — inherently more uncertain (temporary states)
    "health_condition": 0.75,
    "goal":             0.72,
    "constraint":       0.75,
    "status":           0.70,
    "current_project":  0.72,
    "current_lawsuit":  0.70,
    "current_event":    0.70,
}

DEFAULT_BASE = 0.78


def score_confidence(
    message: str,
    fact_type: str,
    fact_value: str,
) -> float:
    """Compute a confidence score for an extracted fact based on:
    1. Fact type base confidence
    2. Certainty signals in the source message (+)
    3. Hedging language in the source message (-)
    4. Value quality checks

    Returns a float in [0.0, 1.0].
    """
    msg_lower = message.lower()

    score = FACT_TYPE_BASE.get(fact_type, DEFAULT_BASE)

    for pattern, boost in CERTAINTY_PATTERNS:
        if re.search(pattern, msg_lower):
            score += boost
            break  # one certainty signal is enough — don't stack

    total_hedge = 0.0
    for pattern, penalty in HEDGE_PATTERNS:
        if re.search(pattern, msg_lower):
            total_hedge += penalty
    score -= min(total_hedge, 0.40)  # cap total hedge penalty at 0.40

    val = fact_value.strip().lower() if fact_value else ""

    if not val or val in {"yes", "no", "unknown", "null", "n/a", "none", "true", "false"}:
        return 0.0

    # Very short values are suspicious (likely extraction artifacts)
    if len(val.split()) == 1 and fact_type not in ("name", "age", "location", "diet", "language", "religion"):
        score -= 0.08

    # Allergy safety bump — never let allergy confidence drop below 0.70
    # A low-confidence allergy is still dangerous to ignore
    if fact_type == "allergy":
        score = max(score, 0.70)

    return round(min(max(score, 0.0), 1.0), 2)


def should_store(confidence: float, fact_type: str) -> bool:
    """Gate: should this fact be stored at all?
    Matches the existing 0.6 gate in extract_structured_facts.
    Allergies get a lower gate because false negatives are dangerous.
    """
    if fact_type == "allergy":
        return confidence >= 0.50
    return confidence >= 0.60


__all__ = ["score_confidence", "should_store", "FACT_TYPE_BASE"]
