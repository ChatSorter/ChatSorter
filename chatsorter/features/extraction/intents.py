from typing import Dict, Any
from chatsorter.config import INTENT_KEYWORDS


def detect_intent(text: str) -> Dict[str, Any]:
    text_lower = text.lower()
    detected_intents = []
    intent_scores = {}

    for intent, keywords in INTENT_KEYWORDS.items():
        matches = sum(1 for keyword in keywords if keyword in text_lower)

        if matches > 0:
            confidence = min(0.95, 0.5 + (matches * 0.15))
            detected_intents.append(intent)
            intent_scores[intent] = {
                "confidence": confidence,
                "matches": matches,
            }

    if detected_intents:
        primary_intent = max(
            intent_scores.items(), key=lambda x: x[1]["confidence"]
        )
        return {
            "primary": primary_intent[0],
            "confidence": primary_intent[1]["confidence"],
            "all_detected": detected_intents,
            "scores": intent_scores,
        }
    else:
        return {
            "primary": "statement",
            "confidence": 0.5,
            "all_detected": [],
            "scores": {},
        }


def is_question(text: str) -> bool:
    intent = detect_intent(text)
    return intent["primary"] == "question"


def is_request(text: str) -> bool:
    intent = detect_intent(text)
    return intent["primary"] == "request"


def get_intent_confidence(text: str, intent_type: str) -> float:
    intent = detect_intent(text)
    return intent.get("scores", {}).get(intent_type, {}).get("confidence", 0.0)


def has_multiple_intents(text: str) -> bool:
    intent = detect_intent(text)
    return len(intent.get("all_detected", [])) > 1
