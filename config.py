import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_ENV_VAR = os.getenv("ENVIRONMENT", "").lower().strip()

if _ENV_VAR in ("production", "staging"):
    IS_LOCAL = False
else:
    IS_LOCAL = True

if IS_LOCAL:
    DEBUG       = True
    PORT        = int(os.getenv("PORT", 5001))
    ENVIRONMENT = "development"
else:
    DEBUG       = os.getenv("DEBUG", "false").lower() == "true"
    PORT        = int(os.getenv("PORT", 5000))
    ENVIRONMENT = _ENV_VAR

PROJECT_ROOT = Path(__file__).resolve().parent

BASE_DIR = Path(os.getenv("BASE_DIR", PROJECT_ROOT / "data"))

CHATS_DIR   = str(BASE_DIR / "chats")
VECTORS_DIR = str(BASE_DIR / "vectors")

Path(CHATS_DIR).mkdir(parents=True, exist_ok=True)
Path(VECTORS_DIR).mkdir(parents=True, exist_ok=True)

if IS_LOCAL:
    Path("logs").mkdir(exist_ok=True)

JSON_DIR        = CHATS_DIR
MASTER_JSON_DIR = os.path.join(CHATS_DIR, "default", "master")
Path(MASTER_JSON_DIR).mkdir(parents=True, exist_ok=True)

VECTOR_DB_ENABLED = True
VECTOR_DB_TYPE    = "faiss"

CACHE_MAX_SIZE = 50000 if IS_LOCAL else 10000

DEFAULT_MAX_MEMORIES = 10

EMBEDDING_DIMENSION     = 128
EMBEDDING_CACHE_ENABLED = True

ENTITY_PATTERNS = {
    "person":   [
        r'\b(?:my name is|i\'m|i am|call me|this is|name\'?s?) (\w+)\b',
        r'\b(?:i\'m called|they call me) (\w+)\b',
    ],
    "location": r'\b(?:in|at|from|to|live in|work at|based in) ([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\b',
    "time":     r'\b(?:today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}:\d{2})\b',
    "date":     r'\b(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b',
    "email":    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    "phone":    r'\b(?:\+?1[-.]?)?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4}\b',
    "url":      r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)'
}

INTENT_KEYWORDS = {
    "question":        ["what", "when", "where", "why", "how", "who", "?"],
    "statement":       ["i am", "i'm", "my", "i have", "i like", "i love"],
    "request":         ["can you", "could you", "please", "help me", "i need"],
    "preference":      ["favorite", "prefer", "like better", "love", "hate"],
    "goal":            ["want to", "plan to", "hope to", "goal", "trying to"],
    "memory":          ["remember", "don't forget", "keep in mind", "important"],
    "decision":        ["decided", "will", "going to", "choose", "picked"],
    "bug_report":      ["error", "bug", "crash", "issue", "broken", "fail"],
    "feature_request": ["add", "improve", "feature", "option", "could you"]
}

DECISION_MARKERS = [
    ("decided",        "decision"),
    ("will",           "commitment"),
    ("going to",       "intention"),
    ("plan to",        "plan"),
    ("choose",         "choice"),
    ("picked",         "selection"),
    ("selected",       "selection"),
    ("won't",          "negative"),
    ("not going to",   "negative")
]

LOG_LEVEL       = "DEBUG" if IS_LOCAL else os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT      = '%(asctime)s [%(levelname)s] %(name)s: %(message)s' if IS_LOCAL else '%(asctime)s [%(levelname)s] %(message)s'
ACCESS_LOG_FILE = 'logs/access.log' if IS_LOCAL else 'access.log'
ERROR_LOG_FILE  = 'logs/error.log'  if IS_LOCAL else 'error.log'
