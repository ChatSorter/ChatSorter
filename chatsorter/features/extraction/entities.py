import re
from typing import List, Dict, Any
from chatsorter.config import ENTITY_PATTERNS


def extract_entities(text: str) -> List[Dict[str, Any]]:
    """Extract meaningful entities:
    - People (names)
    - Products (GTX 980, i7-4790k, iPhone)
    - Topics (PC building, travel, cooking)
    - Locations (actual places)
    - Dates/times
    - Contact info (email, phone)
    """
    entities = []
    text_lower = text.lower()

    pc_parts = {
        r"\b(gtx|rtx)\s*\d{3,4}\s*(ti|super)?\b": "gpu",
        r"\b(rx)\s*\d{3,4}\s*(xt)?\b": "gpu",
        r"\bi[3579]-\d{4,5}[a-z]?\b": "cpu",
        r"\bryzen\s*[3579]\s*\d{3,4}[a-z]?\b": "cpu",
        r"\bddr[34]\b": "ram",
        r"\b\d+gb\s*(ram|ddr[34])?\b": "ram",
        r"\b(ssd|nvme|hdd)\b": "storage",
    }

    for pattern, product_type in pc_parts.items():
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            entities.append(
                {
                    "type": "product",
                    "subtype": product_type,
                    "value": match.group(0).upper(),
                    "confidence": 0.95,
                }
            )

    product_keywords = (
        r"\b(iphone|ipad|macbook|tesla|model\s[3sxy]|airpods|galaxy)\b"
    )
    matches = re.finditer(product_keywords, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {
                "type": "product",
                "subtype": "consumer_tech",
                "value": match.group(0).title(),
                "confidence": 0.9,
            }
        )

    topic_patterns = {
        "pc_building": r"\b(build|gaming\s*pc|computer|motherboard|case)\b",
        "travel": r"\b(trip|vacation|visit|travel|flight|hotel)\b",
        "cooking": r"\b(recipe|cook|bake|kitchen|ingredients)\b",
        "fitness": r"\b(workout|gym|exercise|running|lifting)\b",
        "gaming": r"\b(game|gaming|play|gamer|fps|rpg)\b",
        "programming": r"\b(code|coding|programming|python|javascript)\b",
        "music": r"\b(song|music|band|album|concert|guitar|piano)\b",
    }

    for topic, pattern in topic_patterns.items():
        if re.search(pattern, text_lower):
            entities.append(
                {
                    "type": "topic",
                    "value": topic.replace("_", " ").title(),
                    "confidence": 0.85,
                }
            )

    for pattern in ENTITY_PATTERNS["person"]:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            name = match.group(1)
            if name and len(name) > 1:
                if name.lower() not in [
                    "the",
                    "a",
                    "an",
                    "and",
                    "or",
                    "but",
                    "my",
                    "your",
                    "make",
                    "have",
                    "going",
                    "want",
                    "need",
                ]:
                    entities.append(
                        {
                            "type": "person",
                            "value": name.capitalize(),
                            "confidence": 0.9,
                        }
                    )

    location_pattern = (
        r"\b(?:in|to|from|at|visit)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
    )
    matches = re.finditer(location_pattern, text)
    for match in matches:
        location = match.group(1)
        if location.lower() not in [
            "make",
            "going",
            "june",
            "monday",
            "tuesday",
        ]:
            if len(location) > 2:
                entities.append(
                    {"type": "location", "value": location, "confidence": 0.8}
                )

    time_pattern = ENTITY_PATTERNS["time"]
    matches = re.finditer(time_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {"type": "time", "value": match.group(0), "confidence": 0.8}
        )

    date_pattern = ENTITY_PATTERNS["date"]
    matches = re.finditer(date_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {"type": "date", "value": match.group(0), "confidence": 0.9}
        )

    month_pattern = (
        r"\b(january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\b"
    )
    matches = re.finditer(month_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {
                "type": "date",
                "subtype": "month",
                "value": match.group(0).capitalize(),
                "confidence": 0.85,
            }
        )

    email_pattern = ENTITY_PATTERNS["email"]
    matches = re.finditer(email_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {"type": "email", "value": match.group(0), "confidence": 0.95}
        )

    phone_pattern = ENTITY_PATTERNS["phone"]
    matches = re.finditer(phone_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {"type": "phone", "value": match.group(0), "confidence": 0.85}
        )

    url_pattern = ENTITY_PATTERNS["url"]
    matches = re.finditer(url_pattern, text, re.IGNORECASE)
    for match in matches:
        entities.append(
            {"type": "url", "value": match.group(0), "confidence": 0.95}
        )

    seen = set()
    unique_entities = []
    for entity in entities:
        key = (entity["type"], entity["value"].lower())
        if key not in seen:
            seen.add(key)
            unique_entities.append(entity)

    return unique_entities


def extract_entities_by_type(text: str, entity_type: str) -> List[str]:
    """Get entities of specific type"""
    all_entities = extract_entities(text)
    return [e["value"] for e in all_entities if e["type"] == entity_type]


def has_entity_type(text: str, entity_type: str) -> bool:
    """Check if text contains entity type"""
    entities = extract_entities_by_type(text, entity_type)
    return len(entities) > 0


def count_entities(text: str) -> Dict[str, int]:
    """Count entities by type"""
    entities = extract_entities(text)
    counts = {}
    for entity in entities:
        entity_type = entity["type"]
        counts[entity_type] = counts.get(entity_type, 0) + 1
    return counts


__all__ = [
    "extract_entities",
    "extract_entities_by_type",
    "has_entity_type",
    "count_entities",
]
