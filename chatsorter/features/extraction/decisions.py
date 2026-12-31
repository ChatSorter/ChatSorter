from typing import Optional, Dict, Any, List
from chatsorter.config import DECISION_MARKERS


def detect_decision(text: str) -> Optional[Dict[str, Any]]:
    text_lower = text.lower()

    for marker, decision_type in DECISION_MARKERS:
        if marker in text_lower:
            is_negative = decision_type == "negative"
            start_idx = text_lower.find(marker)
            start = max(0, start_idx - 50)
            end = min(len(text), start_idx + len(marker) + 100)
            context = text[start:end].strip()

            return {
                "detected": True,
                "type": decision_type,
                "confidence": 0.75,
                "phrase": marker,
                "context": context,
                "is_negative": is_negative,
                "position": start_idx,
            }

    return None


def has_decision(text: str) -> bool:
    return detect_decision(text) is not None


def is_positive_decision(text: str) -> bool:
    decision = detect_decision(text)
    if not decision:
        return False
    return not decision.get("is_negative", False)


def is_negative_decision(text: str) -> bool:
    decision = detect_decision(text)
    if not decision:
        return False
    return decision.get("is_negative", False)


def get_decision_context(text: str, max_length: int = 150) -> Optional[str]:
    decision = detect_decision(text)
    if not decision:
        return None
    context = decision.get("context", "")
    if len(context) > max_length:
        context = context[:max_length] + "..."
    return context


def extract_all_decisions(text: str) -> List[Dict[str, Any]]:
    text_lower = text.lower()
    decisions = []

    for marker, decision_type in DECISION_MARKERS:
        start = 0
        while True:
            idx = text_lower.find(marker, start)
            if idx == -1:
                break

            context_start = max(0, idx - 50)
            context_end = min(len(text), idx + len(marker) + 100)
            context = text[context_start:context_end].strip()
            is_negative = decision_type == "negative"

            decisions.append(
                {
                    "detected": True,
                    "type": decision_type,
                    "confidence": 0.75,
                    "phrase": marker,
                    "context": context,
                    "is_negative": is_negative,
                    "position": idx,
                }
            )

            start = idx + len(marker)

    decisions.sort(key=lambda x: x["position"])
    return decisions


def get_decision_type(text: str) -> Optional[str]:
    decision = detect_decision(text)
    if not decision:
        return None
    return decision.get("type")
