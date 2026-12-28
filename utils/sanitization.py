import hashlib
import re
from typing import Any, Dict


def sanitize_text(
    text: str, max_length: int = None, allow_newlines: bool = True
) -> str:
    """Sanitize user input text for LLM processing and storage."""
    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", "")

    if allow_newlines:
        allowed_chars = ["\n", "\r", "\t"]
    else:
        allowed_chars = ["\t"]

    text = "".join(
        char for char in text if ord(char) >= 32 or char in allowed_chars
    )

    if max_length and len(text) > max_length:
        text = text[:max_length]

    return text.strip()


def sanitize_for_html_output(text: str) -> str:
    """Escape text for safe embedding in raw HTML output. Call this ONLY at
    HTML output boundaries, not before passing to LLMs or jsonify.
    """
    if not isinstance(text, str):
        return ""
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    text = text.replace('"', "&quot;")
    text = text.replace("'", "&#x27;")
    return text


def sanitize_dict(
    d: Dict[str, Any], max_depth: int = 3, max_string_length: int = 500
) -> Dict[str, Any]:
    """Recursively sanitize dictionary values"""
    if max_depth == 0:
        return {}

    if not isinstance(d, dict):
        return {}

    result = {}

    for key, value in d.items():
        if not isinstance(key, str):
            key = str(key)
        sanitized_key = sanitize_text(key, max_length=100)

        if isinstance(value, str):
            result[sanitized_key] = sanitize_text(
                value, max_length=max_string_length
            )
        elif isinstance(value, dict):
            result[sanitized_key] = sanitize_dict(
                value, max_depth - 1, max_string_length
            )
        elif isinstance(value, list):
            result[sanitized_key] = [
                (
                    sanitize_text(item, max_length=max_string_length)
                    if isinstance(item, str)
                    else item
                )
                for item in value[:100]
            ]
        elif isinstance(value, (int, float, bool)) or value is None:
            result[sanitized_key] = value
        else:
            result[sanitized_key] = sanitize_text(str(value), max_length=100)

    return result


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe filesystem usage"""
    if not isinstance(filename, str):
        return "unnamed"

    filename = filename.replace("/", "")
    filename = filename.replace("\\", "")
    filename = filename.replace("..", "")
    filename = filename.replace("\x00", "")

    dangerous_chars = ["<", ">", ":", '"', "|", "?", "*"]
    for char in dangerous_chars:
        filename = filename.replace(char, "")

    filename = "".join(char for char in filename if ord(char) >= 32)

    if len(filename) > 255:
        name, ext = (
            filename.rsplit(".", 1) if "." in filename else (filename, "")
        )
        max_name_length = 255 - len(ext) - 1
        filename = name[:max_name_length] + ("." + ext if ext else "")

    if not filename:
        filename = "unnamed"

    return filename.strip()


def sanitize_email(email: str) -> str:
    """Sanitize and validate email address"""
    if not isinstance(email, str):
        return ""

    email = email.strip().lower()
    email_pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"

    if re.match(email_pattern, email):
        return email
    else:
        return ""


def sanitize_url(url: str) -> str:
    """Sanitize URL to prevent injection attacks"""
    if not isinstance(url, str):
        return ""

    url = url.strip()

    if not url.startswith(("http://", "https://")):
        return ""

    url = url.replace("<", "")
    url = url.replace(">", "")
    url = url.replace('"', "")
    url = url.replace("'", "")

    return url


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()
