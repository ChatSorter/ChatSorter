from datetime import datetime, timezone, timedelta
from typing import Optional


def format_timestamp(
    dt: Optional[datetime] = None, include_tz: bool = True
) -> str:
    """Format datetime as ISO 8601 string"""
    if dt is None:
        dt = datetime.now(timezone.utc)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    if include_tz:
        return dt.isoformat()
    else:
        return dt.replace(tzinfo=None).isoformat()


def parse_timestamp(timestamp: str) -> Optional[datetime]:
    """Parse ISO format timestamp string"""
    try:
        if timestamp.endswith("Z"):
            timestamp = timestamp.replace("Z", "+00:00")

        dt = datetime.fromisoformat(timestamp)

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt

    except (ValueError, AttributeError):
        return None


def get_age_days(timestamp: str) -> float:
    """Calculate age in days from timestamp"""
    dt = parse_timestamp(timestamp)
    if not dt:
        return 0.0

    age = (datetime.now(timezone.utc) - dt).total_seconds() / 86400
    return max(0.0, age)


def get_age_hours(timestamp: str) -> float:
    """Calculate age in hours from timestamp"""
    return get_age_days(timestamp) * 24


def is_recent(timestamp: str, hours: float = 24) -> bool:
    """Check if timestamp is within recent time window"""
    age_hours = get_age_hours(timestamp)
    return age_hours < hours


def time_ago_string(timestamp: str) -> str:
    """Convert timestamp to human-readable "time ago" string"""
    dt = parse_timestamp(timestamp)
    if not dt:
        return "unknown"

    now = datetime.now(timezone.utc)
    delta = now - dt
    seconds = delta.total_seconds()

    if seconds < 60:
        return "just now"
    elif seconds < 3600:
        minutes = int(seconds / 60)
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    elif seconds < 86400:
        hours = int(seconds / 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    elif seconds < 604800:
        days = int(seconds / 86400)
        return f"{days} day{'s' if days != 1 else ''} ago"
    elif seconds < 2592000:
        weeks = int(seconds / 604800)
        return f"{weeks} week{'s' if weeks != 1 else ''} ago"
    elif seconds < 31536000:
        months = int(seconds / 2592000)
        return f"{months} month{'s' if months != 1 else ''} ago"
    else:
        years = int(seconds / 31536000)
        return f"{years} year{'s' if years != 1 else ''} ago"


def add_days(timestamp: str, days: int) -> str:
    """Add days to a timestamp"""
    dt = parse_timestamp(timestamp)
    if not dt:
        return timestamp

    new_dt = dt + timedelta(days=days)
    return format_timestamp(new_dt)


def get_date_range(start: str, end: str) -> int:
    """Calculate number of days between two timestamps"""
    start_dt = parse_timestamp(start)
    end_dt = parse_timestamp(end)

    if not start_dt or not end_dt:
        return 0

    delta = end_dt - start_dt
    return int(delta.total_seconds() / 86400)
