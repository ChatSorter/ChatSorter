from datetime import datetime, timezone
from typing import Optional


def apply_time_decay(
    importance: float,
    timestamp: str,
    custom_decay_rate: Optional[float] = None
) -> float:
    try:
        age_days = get_age_days(timestamp)
        decay_rate = custom_decay_rate if custom_decay_rate else 0.90
        decayed = importance * (decay_rate ** age_days)
        return max(0.0, decayed)
    except Exception:
        return importance


def get_age_days(timestamp: str) -> float:
    try:
        ts = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        now = datetime.now(timezone.utc)
        delta = now - ts
        return delta.total_seconds() / 86400
    except Exception:
        return 0.0
