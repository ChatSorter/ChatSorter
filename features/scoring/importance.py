# Importance score 1-10.
# Personal fact messages score >= 5.0.
# Filler/questions score <= 4.0.
import re
from typing import Dict, Optional, List

HIGH_IMPORTANCE_PATTERNS = [
    # Medical / safety
    (r'\ballerg(?:ic|y|ies)\b',                                    3.5),
    (r'\b(?:medication|medicine|prescription|dose)\b',             3.5),
    (r'\b(?:diabetes|epilepsy|asthma|cancer)\b',                   3.5),
    (r'\bdo not (?:give|eat|touch|use)\b',                         3.5),
    (r'\bcannot (?:eat|have|take|use)\b',                          3.5),
    (r'\b(?:peanut|shellfish|gluten|lactose|sesame|tree nut)\b',   3.0),

    # Identity
    (r'\bmy name is\b',                                            3.0),
    (r"\bi(?:'m| am|m) \d{1,3} years? old\b",                     3.0),
    (r'\bi live in\b',                                             2.5),
    (r'\bmy age is\b',                                             2.5),
    (r'\bi am \d{1,3}\b',                                          2.5),
    (r"\bi(?:'m| am) from\b",                                      2.0),
    (r'\bborn in\b',                                               2.0),

    # Job
    (r"\bi(?:'m| am) (?:a |an )?\w+ (?:engineer|doctor|teacher|developer|manager|nurse|lawyer|designer)\b", 2.5),
    (r'\bi work(?:ed)? (?:as|at)\b',                               2.0),
    (r'\bi work\b',                                                1.5),
    (r'\bi (?:just |recently )?accepted\b',                        2.5),
    (r'\ba job offer\b',                                           2.5),
    (r'\bpromoted to\b',                                           2.5),
    (r'\bi (?:just )?(?:got|started) a new job\b',                 2.5),

    # Location changes
    (r'\bi (?:just |recently )?moved to\b',                        2.5),
    (r'\bmoving to\b',                                             2.0),
    (r'\brelocating to\b',                                         2.0),

    # Ownership
    (r'\bi (?:just )?bought\b',                                    2.0),
    (r'\bi (?:just )?sold\b',                                      2.0),
    (r'\bi own\b',                                                 1.5),

    # Relationships & pets
    (r'\bmy (?:wife|husband|partner|girlfriend|boyfriend)\b',      2.5),
    (r'\bmy (?:son|daughter|child|children|kids?)\b',              2.5),
    (r'\bmy (?:dog|cat|pet)\b',                                    2.0),
    (r'\bi have a (?:dog|cat|golden|retriever|labrador|husky|poodle)\b', 2.0),
    (r'\bmy (?:mother|father|mom|dad|sister|brother)\b',           2.0),

    # Financial
    (r'\b(?:salary|income|wage|earn)\b',                           2.5),
    (r'\b(?:debt|loan|mortgage|rent)\b',                           2.5),
    (r'\b(?:budget|savings|invest)\b',                             2.0),

    # Diet / lifestyle
    (r"\bi(?:'m| am) (?:vegetarian|vegan|pescatarian)\b",          2.5),
    (r"\bi(?:'ve)? been (?:vegetarian|vegan|pescatarian)\b",       2.0),
    (r'\bi decided to (?:drop|stop|quit|start)\b',                 1.5),

    # Preferences
    (r'\bmy favorite (?:movie|film|show|book|song|food|color|colour)\b', 3.0),
    (r'\bfavorite\b',                                              2.0),
    (r'\bi prefer\b',                                              1.5),
    (r'\bi always\b',                                              1.5),
    (r'\bi never\b',                                               1.5),
    (r'\bi hate\b',                                                1.0),
    (r'\bi love\b',                                                1.0),

    # Activities
    (r'\bi picked up\b',                                           2.0),
    (r'\bi got (?:really )?into\b',                                1.5),
    (r"\bi'?m currently learning\b",                               2.0),
    (r"\bi(?:'ve)? been (?:running|training|competing|hiking|swimming)\b", 1.5),
    (r'\bi have started\b',                                        1.5),
    (r'\bstarted learning\b',                                      1.5),
    (r'\blearning (?:go|rust|python|java|swift|kotlin|typescript|javascript|sql|ruby|scala)\b', 1.5),

    # Specific signals
    (r'\b35mm\b',                                                  1.5),
    (r'\bfilm photography\b',                                      1.5),
    (r'\bagility (?:training|trial|competition)\b',                1.5),
    (r'\bpublic transit\b',                                        1.5),
]

MEDIUM_IMPORTANCE_PATTERNS = [
    (r'\bremember\b',                                              1.0),
    (r'\bimportant\b',                                             1.0),
    (r"\bdon't forget\b",                                          1.0),
    (r'\bplease note\b',                                           1.0),
    (r'\bmy (?:email|phone|address|number)\b',                     1.5),
]

QUESTION_STARTERS = {
    "what", "how", "do", "does", "did", "is", "are", "was", "were",
    "can", "could", "would", "should", "have", "has", "why", "when",
    "where", "which", "who", "will", "shall"
}


def calculate_importance_score(
    message: str,
    entities: List[Dict] = None,
    intent: Dict = None,
    decision: Optional[Dict] = None
) -> float:
    score     = 4.0
    msg_lower = message.lower().strip()

    # Question penalty
    first_word = msg_lower.split()[0] if msg_lower.split() else ""
    if first_word in QUESTION_STARTERS:
        score -= 1.5

    for pattern, boost in HIGH_IMPORTANCE_PATTERNS:
        if re.search(pattern, msg_lower):
            score += boost
            if score >= 9.5:
                break

    for pattern, boost in MEDIUM_IMPORTANCE_PATTERNS:
        if re.search(pattern, msg_lower):
            score += boost

    if entities:
        score += min(len(entities) * 0.4, 1.5)

    if intent:
        score += {"preference": 1.5, "request": 1.0, "statement": 0.5, "question": 0.3}.get(
            intent.get("primary", ""), 0.0
        )

    if decision and decision.get("detected"):
        score += 2.0
        if decision.get("type") == "commitment":
            score += 0.5

    if len(message.split()) < 4 and score < 6.0:
        score -= 0.5

    return round(min(max(score, 1.0), 10.0), 2)


def apply_time_decay(score: float, age_days: float, half_life_days: float = 30) -> float:
    import math
    return round(score * math.exp(-0.693 * age_days / half_life_days), 2)


def get_age_days(timestamp_iso: str) -> float:
    from datetime import datetime, timezone
    try:
        ts  = datetime.fromisoformat(timestamp_iso)
        now = datetime.now(timezone.utc)
        return (now - ts).total_seconds() / 86400
    except Exception:
        return 0.0
