import logging
import os
import requests
import threading
import time
import json
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"
OLLAMA_URL = f"{OLLAMA_BASE}/api/generate"

# Hardcoded. Replace with os.environ.get() to read it from the environment.
OLLAMA_MODEL = "hf.co/unsloth/gemma-3-12b-it-GGUF:UD-Q3_K_XL"

# "seed" makes the sampled output repeatable for the same prompt (temperature
# is 0.1-0.2, so without a seed two runs over the same conversation can
# differ). It reduces run-to-run variation; it cannot remove GPU floating-point
# noise.
OLLAMA_SEED = int(os.environ.get("CS_SEED", "42"))
OLLAMA_GPU_OPTIONS = {"num_ctx": 4096, "num_gpu": 99, "seed": OLLAMA_SEED}

OLLAMA_KEEP_ALIVE = 300

_ready = False
_ready_lock = threading.Lock()


STATIC_FACT_TYPES = {
    "name",
    "age",
    "location",
    "job",
    "car",
    "seniority",
    "diet",
    "relationship",
    "language",
    "religion",
}

STATUS_TYPES = {
    "health_condition",
    "goal",
    "constraint",
    "status",
    "current_project",
    "current_lawsuit",
    "current_event",
}

LIST_TYPES = {
    "allergy",
    "stocks_invested",
    "pet",
    "hobby",
    "tool_usage",
    "learning",
    "event_date",
    "profile_fact",
}

STALE_DAYS = 60

FACT_TYPES = list(STATIC_FACT_TYPES | STATUS_TYPES | LIST_TYPES) + [
    "favorite_movie",
    "favorite_music",
    "favorite_food",
    "favorite_book",
    "preference",
    "reading",
]

OVERRIDE_TYPES = STATIC_FACT_TYPES

# List-style facts that a NEWER statement can replace ("likes JavaScript" ->
# "hates JavaScript"). Dated events are history, not state, so they are never
# superseded.
SUPERSEDABLE_TYPES = {
    "profile_fact",
    "hobby",
    "pet",
    "allergy",
    "tool_usage",
    "learning",
}

# Turn the "does the new fact replace an old one?" check off with
# CS_SUPERSESSION=0
SUPERSESSION_ENABLED = os.environ.get(
    "CS_SUPERSESSION", "1"
).strip().lower() not in ("0", "false", "no", "off")

# 'failed' counts judge calls that could not answer and fell back to keeping
# everything.
SUPERSESSION_STATS = {"judged": 0, "failed": 0}


def should_extract(message: str) -> bool:
    """Gate before the LLM extraction call. Returns True for any message under
    2000 chars. The LLM prompt itself determines whether extractable facts
    exist.
    """
    return len(message) <= 2000


def preload_model():
    global _ready
    for attempt in range(5):
        try:
            if requests.get(OLLAMA_BASE, timeout=1).status_code == 200:
                logger.info(f"[MODEL] Warmup attempt {attempt+1}")
                requests.post(
                    OLLAMA_URL,
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": "Hello",
                        "stream": False,
                        "keep_alive": OLLAMA_KEEP_ALIVE,
                        "options": {**OLLAMA_GPU_OPTIONS, "num_predict": 5},
                    },
                    timeout=120,
                )
                with _ready_lock:
                    _ready = True
                logger.info("[MODEL] Ready")
                return True
        except Exception as e:
            logger.warning(f"[MODEL] Warmup failed (attempt {attempt+1}): {e}")
        time.sleep(1)
    logger.error(
        "[MODEL] Ollama unreachable after 5 attempts — model is not ready"
    )
    return False


def is_ready() -> bool:
    global _ready
    with _ready_lock:
        if _ready:
            return True
    try:
        if requests.get(OLLAMA_BASE, timeout=2).status_code == 200:
            with _ready_lock:
                _ready = True
            return True
    except Exception:
        pass
    return False


def generate_summary(messages_text: str, session_date: str = None) -> str:
    if not is_ready():
        raise RuntimeError(
            "[SUMMARY] Ollama is not ready — cannot generate summary"
        )

    lines = [ln.strip() for ln in messages_text.splitlines() if ln.strip()]
    numbered = "\n".join(f"{i+1}. {ln}" for i, ln in enumerate(lines))

    has_date_headers = "[DATE:" in messages_text

    if has_date_headers:
        date_instruction = (
            "\nEach message is prefixed with [DATE: YYYY-MM-DD | SPEAKER: "
            "Name]. "
            "USE THESE DATES DIRECTLY — do not invent or infer dates. "
            "If a message says '[DATE: 2023-05-08]' and mentions an event, "
            "that event happened on 8 May 2023. Copy the date exactly.\n"
        )
    elif session_date:
        date_instruction = (
            f"\nSESSION DATE: {session_date}. "
            "Relative references (yesterday, last week, last Saturday) are "
            "already "
            "resolved inline in parentheses — use those resolved dates, not "
            "the "
            "relative words. Example: 'last Saturday (6 May 2023)' → write '6 "
            "May 2023'.\n"
        )
    else:
        date_instruction = ""

    prompt = (
        "You are writing a memory summary for an AI assistant.\n\n"
        "TASK: Write ONE paragraph of 2-4 sentences that consolidates ALL "
        "durable "
        "facts from this conversation. Group all facts about the same person "
        "into "
        "one sentence. Do NOT write one sentence per fact — combine them.\n\n"
        f"{date_instruction}"
        "RULES:\n"
        "- ALWAYS use the person's real name — never 'the user' or 'they'.\n"
        "- This is a TWO-PERSON conversation. Capture facts about BOTH people "
        "equally.\n"
        "- Combine ALL facts about the same person into one sentence using "
        "commas and 'and'.\n"
        "- For events: include the exact resolved date, never relative words "
        "like 'tomorrow'.\n"
        "- NEVER write 'last week', 'recently', 'yesterday', 'tomorrow' — "
        "resolve to actual date.\n"
        "- NEVER write 'SESSION DATE' — system artifact, ignore it entirely.\n"
        "- Skip pure questions, filler ('ok', 'sure', 'sounds good'), and "
        "emotional reactions.\n"
        "- Write ONE flowing paragraph. No bullet points. No numbered lists.\n"
        "- If nothing factual was exchanged write exactly: No significant "
        "information exchanged.\n\n"
        "EXAMPLES:\n"
        "Messages about Sarah: [she's a cardiology nurse, has a dog named "
        "Buddy, allergic to penicillin]\n"
        "Good summary: 'Sarah is a cardiology nurse at General Hospital, owns "
        "a golden retriever "
        "named Buddy, and is allergic to penicillin and sulfa drugs.'\n\n"
        "Messages about Jacob: [history test tomorrow (session date "
        "2026-09-10), unit circle confusion, "
        "bell ringers annoying because called quizzes but given daily]\n"
        "Good summary: 'Jacob has a history test on 11 September 2026 and "
        "struggles to distinguish "
        "sqrt(3)/2 from 1/2 on the unit circle. He finds the daily math bell "
        "ringers frustrating "
        "because they are called quizzes despite occurring every class.'\n\n"
        "Bad: 'Jacob has a history test.' (date missing, other facts lost)\n"
        "Bad: 'The user mentioned a test tomorrow.' (name lost, date "
        "unresolved)\n"
        "Bad: 'Jacob has a test. Jacob struggles with the unit circle. Jacob "
        "dislikes bell ringers.' "
        "(three separate sentences instead of combining)\n\n"
        f"Messages:\n{numbered}\n\n"
        "Summary paragraph (ONE paragraph, ALL facts combined, real names, "
        "resolved dates):"
    )

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    **OLLAMA_GPU_OPTIONS,
                    "temperature": 0.2,
                    "num_predict": 360,
                },
            },
            timeout=120,
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"[SUMMARY] Ollama returned {resp.status_code}: {resp.text}"
            )

        summary = resp.json().get("response", "").strip()

        if not summary or len(summary) < 10:
            raise RuntimeError(
                "[SUMMARY] Model returned empty or too-short summary"
            )

        summary = re.sub(r"\bSESSION DATE\b[\s:]*[\w\-/]*", "", summary)
        summary = re.sub(r"\s{2,}", " ", summary).strip()

        return summary

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"[SUMMARY] Unexpected error: {e}") from e


def _repair_truncated_json(raw: str) -> dict:
    """Recover a valid JSON object from a string that was cut off
    mid-generation.

    Tries a direct parse first, then cuts back to the last complete fact object
    and closes the JSON there. Falls back to {"reasoning": "", "facts": []}.
    """
    # Repair truncated JSON: try a direct parse, then cut back to the last
    # complete fact object and close the list.
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    try:
        facts_start = raw.find('"facts"')
        if facts_start == -1:
            return {"reasoning": "", "facts": []}

        bracket_start = raw.find("[", facts_start)
        if bracket_start == -1:
            return {"reasoning": "", "facts": []}

        last_close = raw.rfind("}")
        if last_close == -1 or last_close <= bracket_start:
            return {"reasoning": "", "facts": []}

        candidate = raw[: last_close + 1] + "]}"
        if '"reasoning"' not in candidate:
            facts_at = candidate.find('"facts"')
            candidate = '{"reasoning": "",' + candidate[facts_at:]

        return json.loads(candidate)
    except Exception:
        pass

    return {"reasoning": "", "facts": []}


_PRONOUN_SUBJECTS_FIRST = {
    "i",
    "me",
    "my",
    "myself",
    "we",
    "us",
    "our",
    "user",
    "the user",
    "speaker",
    "the speaker",
}
_PRONOUN_SUBJECTS_SECOND = {"you", "your", "yourself"}
_VERB_3RD = {
    "am": "is",
    "are": "is",
    "have": "has",
    "do": "does",
    "go": "goes",
    "work": "works",
    "own": "owns",
    "use": "uses",
    "study": "studies",
    "like": "likes",
    "love": "loves",
    "live": "lives",
    "drink": "drinks",
    "eat": "eats",
    "play": "plays",
    "enjoy": "enjoys",
    "want": "wants",
    "need": "needs",
    "prefer": "prefers",
    "take": "takes",
    "drive": "drives",
    "speak": "speaks",
    "run": "runs",
    "read": "reads",
    "write": "writes",
    "teach": "teaches",
    "hate": "hates",
    "avoid": "avoids",
    "plan": "plans",
    "try": "tries",
    "keep": "keeps",
    "hope": "hopes",
    "feel": "feels",
    "think": "thinks",
    "know": "knows",
    "get": "gets",
    "make": "makes",
    "cook": "cooks",
    "paint": "paints",
    "swim": "swims",
}
_ADVERBS = (
    r"(?:usually|always|often|also|just|really|never|sometimes|currently|"
    r"still|mostly|rarely)"
)


def _speaker_names(role: str):
    """(name for the person speaking, name for the person being spoken to)."""
    return (
        ("Assistant", "User") if role == "assistant" else ("User", "Assistant")
    )


def _normalize_pronoun_fact(subject: str, value: str, role: str):
    """Facts from an unnamed speaker come back as subject "I"/"You" and values
    such as "I is allergic to penicillin". Stored like that they are ambiguous
    (whose "I"?) and, injected into a chatbot prompt, read as the bot's own
    statements. Rewrite them into third person about "User" / "Assistant" so
    every stored fact names its owner. Returns (subject, value). Named subjects
    are returned unchanged.
    """
    me, other = _speaker_names(role)
    sl = subject.strip().lower()
    if sl in _PRONOUN_SUBJECTS_FIRST:
        name = me
    elif sl in _PRONOUN_SUBJECTS_SECOND:
        name = other
    else:
        return subject, value

    def conj(m):
        pron, adv, verb = m.group(1), m.group(2) or "", m.group(3)
        base = _VERB_3RD.get(verb.lower())
        if pron.lower() in ("i", "you") and base:
            return f"{name} {adv}{base}"
        return f"{name} {adv}{verb}"

    v = value.strip()
    contractions = [
        (r"^(?:I'm|I am)\b", f"{name} is"),
        (r"^(?:you're|you are)\b", f"{name} is"),
        (r"^(?:I've|I have)\b", f"{name} has"),
        (r"^(?:you've|you have)\b", f"{name} has"),
        (r"^(?:I'd)\b", f"{name} would"),
        (r"^(?:I'll)\b", f"{name} will"),
        (r"^(?:my|our)\b", f"{name}'s"),
        (r"^your\b", f"{name}'s"),
    ]
    for pat, rep in contractions:
        nv = re.sub(pat, rep, v, count=1, flags=re.IGNORECASE)
        if nv != v:
            v = nv
            break
    else:
        v = re.sub(
            rf"^(I|You)\s+({_ADVERBS}\s+)?([A-Za-z]+)",
            conj,
            v,
            count=1,
            flags=re.IGNORECASE,
        )
        v = re.sub(r"^(?:I|you|we)\b", name, v, count=1, flags=re.IGNORECASE)
    if not v.lower().startswith(name.lower()):
        v = f"{name} {v}"
    return name, v


_SPEAKER_PREFIX = re.compile(
    r"^\s*(?:\[DATE:[^\]]*\]\s*)?([A-Z][\w'\u2019\-]*(?:\s[A-Z][\w'\u2019\-]*)"
    r"?):\s"
)


def _message_speaker(message: str):
    """Name of the speaker when the message starts with 'Name: ', else None."""
    m = _SPEAKER_PREFIX.match(message or "")
    if not m:
        return None
    name = m.group(1)
    return (
        None
        if name.lower() in ("user", "assistant", "system", "date", "message")
        else name
    )


def _check_subject(subject: str, value: str, message: str):
    """Keep a model-chosen fact subject honest.

    Returns (subject, value, keep).
    """
    speaker = _message_speaker(message)
    low = subject.lower()
    if low in ("user", "assistant"):
        if speaker:
            value = re.sub(
                r"^(User|Assistant)\b", speaker, value.strip(), count=1
            )
            if not value.lower().startswith(speaker.lower()):
                value = f"{speaker} {value}"
            return speaker, value, True
        return subject, value, True
    text = (message or "").lower()
    words = [w for w in re.findall(r"[a-z0-9']+", low) if len(w) >= 2]
    # whole words only: a cut-off name such as "Ev" must not pass because
    # "Evan" contains it
    if words and not any(
        re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", text)
        for w in words
    ):
        return subject, value, False
    return subject, value, True


_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October"
    "|November|December"
)
_MONTH_NUM = {m: i + 1 for i, m in enumerate(_MONTHS.split("|"))}
_DATE_RES = [
    (
        re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
        lambda m: (int(m.group(1)), int(m.group(2)), int(m.group(3))),
    ),
    (
        re.compile(
            r"\b(\d{1,2})(?:st|nd|rd|th)?\s+("
            + _MONTHS
            + r")\s*,?\s+(\d{4})\b"
        ),
        lambda m: (int(m.group(3)), _MONTH_NUM[m.group(2)], int(m.group(1))),
    ),
    (
        re.compile(
            r"\b("
            + _MONTHS
            + r")\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s+(\d{4})\b"
        ),
        lambda m: (int(m.group(3)), _MONTH_NUM[m.group(1)], int(m.group(2))),
    ),
    (
        re.compile(r"\b(" + _MONTHS + r")\s+(\d{4})\b"),
        lambda m: (int(m.group(2)), _MONTH_NUM[m.group(1)], 15),
    ),
]


def _find_dates(text: str):
    """Every calendar date written in text, as datetime objects (a bare 'Month
    YYYY' counts as the 15th). Handles 2023-01-20, 20 January 2023, January 20,
    2023 and January 2023.
    """
    from datetime import datetime as _dt

    found, taken = [], []
    for rx, conv in _DATE_RES:
        for m in rx.finditer(text or ""):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue  # already read as a fuller date
            try:
                found.append(_dt(*conv(m)))
                taken.append((m.start(), m.end()))
            except (ValueError, KeyError):
                pass
    return found


def _normalize_dates(value: str) -> str:
    """One date format for every stored fact: 'D Month YYYY'. Also fixes the
    awkward 'on week of ...' and 'on May 2023' wordings the model sometimes
    produces.
    """

    def _iso(m):
        try:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            name = _MONTHS.split("|")[mo - 1]
            from datetime import datetime as _dt

            _dt(y, mo, d)
            return f"{d} {name} {y}"
        except (ValueError, IndexError):
            return m.group(0)

    value = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _iso, value)
    value = re.sub(
        r"\bon\s+(?:the\s+)?(week|weekend)\s+of\b",
        r"in the \1 of",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"\bon\s+((?:" + _MONTHS + r")\s+\d{4})\b", r"in \1", value)
    return value


def _date_is_implausible(value: str, message: str, reference: str) -> bool:
    """True when a fact's date is about a year or more from the message's own
    date and its year is not written anywhere in the message: the model made
    the year up.
    """
    ref_dates = _find_dates(reference or "")
    if not ref_dates:
        return False
    ref = ref_dates[0]
    for d in _find_dates(value):
        if abs((d - ref).days) > 300 and str(d.year) not in (message or ""):
            return True
    return False


def extract_structured_facts(
    message: str, session_date: str = None, role: str = "user"
) -> List[Dict[str, Any]]:
    if not should_extract(message):
        return []

    if not is_ready():
        raise RuntimeError(
            "[EXTRACT] Ollama is not ready — cannot extract facts"
        )

    header_date = None
    header_match = re.search(r"\[DATE:\s*(\d{4}-\d{2}-\d{2})", message)
    if header_match:
        raw_date = header_match.group(1)
        try:
            from datetime import datetime as _dt

            dt = _dt.strptime(raw_date, "%Y-%m-%d")
            header_date = (
                dt.strftime("%-d %B %Y")
                if not __import__("sys").platform.startswith("win")
                else dt.strftime("%d %B %Y").lstrip("0")
            )
        except Exception:
            header_date = raw_date

    if header_date:
        date_context = (
            f"\nMESSAGE DATE: {header_date}. "
            "When extracting event_date facts, use this exact date. "
            "Relative references in the message (yesterday, last Saturday, "
            "etc.) "
            "have already been resolved inline in parentheses — use those "
            "resolved dates.\n"
        )
    elif session_date:
        date_context = (
            f"\nSESSION DATE: {session_date}. "
            "Use this date to resolve any remaining relative time references "
            "when extracting event_date facts.\n"
        )
    else:
        date_context = ""

    prompt = (
        "You extract facts about named people from this message for a memory "
        "system.\n\n"
        "This is a TWO-PERSON conversation. BOTH speakers are primary "
        "subjects. "
        "Extract facts about BOTH people with equal priority. "
        "The second speaker's facts are just as important as the first "
        "speaker's.\n\n"
        f"{date_context}"
        "TWO EXTRACTION MODES:\n\n"
        "MODE 1 — profile_fact (use for MOST things)\n"
        "  Stable attributes: who someone is, what they do, what they own, "
        "what they believe.\n"
        "  value MUST start with the person's name: '[Name] [fact]'\n"
        "  Examples:\n"
        "    'Sarah is a cardiology nurse at General Hospital'\n"
        "    'Sarah owns a golden retriever named Buddy'\n"
        "    'Marcus plays the cello, bakes sourdough bread, and builds model "
        "robots'\n"
        '    "Marcus\'s daughters like astronomy and puzzles"\n'
        '    "Marcus has two daughters"\n'
        "    'Priya is originally from Kenya'\n"
        "  volatile: false for stable facts, true for temporary states\n\n"
        "MODE 2 — event_date (ONLY when you have BOTH an event AND a specific "
        "date)\n"
        "  value MUST start with the person's name: '[Name] [event] on "
        "[date]'\n"
        "  Use the MESSAGE DATE above as the date. Do NOT invent dates.\n"
        "  If no specific date is available: use profile_fact instead.\n"
        "  Examples:\n"
        "    'Priya attended a welding workshop on 7 September 2024'\n"
        "    'Marcus baked bread for a bake sale on 20 September 2024'\n"
        "    'Marcus signed up for a cello class on 3 October 2024'\n\n"
        "UNNAMED SPEAKERS:\n"
        "  If the speaker is not named in the message, the speaker is "
        f"'{_speaker_names(role)[0]}' "
        f"and the person being spoken to is '{_speaker_names(role)[1]}'.\n"
        "  Use that name as the subject and write the value in THIRD PERSON "
        "starting with it.\n"
        "  NEVER write I, me, my, you or your inside a value.\n"
        "    'I'm allergic to penicillin' -> subject "
        f"'{_speaker_names(role)[0]}', value "
        f"'{_speaker_names(role)[0]} is allergic to penicillin'\n"
        f"    'I usually drink green tea' -> value '{_speaker_names(role)[0]} "
        "usually drinks green tea'\n\n"
        "DO NOT EXTRACT:\n"
        "  - Observations about the conversation itself\n"
        "  - Emotional reactions ('Priya feels happy')\n"
        "  - Things said TO each other ('Priya thanked Marcus')\n"
        "  - Questions or hypotheticals\n"
        "  - What a shared photo or image shows ('Marcus is standing on a "
        "beach'): a picture description "
        "is not a fact about the person unless the message itself says so\n"
        "  - Vague slogans or general sentiments with no concrete detail "
        "('Marcus does what he loves', 'Priya's vision is coming "
        "together')\n\n"
        "WRITING RULES:\n"
        "  - Be specific: keep the names, places, numbers, items and "
        "activities the person actually mentioned.\n"
        "  - Record each event ONCE, with its date. Do not restate the same "
        "event as several facts.\n"
        "  - When a date appears in parentheses in the message, use it as "
        "written (D Month YYYY). "
        "Never write a year that is not in the message or the message "
        "date.\n\n"
        "OUTPUT: return ONLY valid JSON:\n"
        '{"reasoning": "brief: what durable facts exist here for EACH '
        'person", '
        '"facts": [{"type": "profile_fact", "subject": "Name", '
        '"value": "Name fact here", "volatile": false, "confidence": '
        "0.9}]}\n\n"
        "EXAMPLES:\n\n"
        "[DATE: 2024-09-08 | SPEAKER: Priya]\n"
        "Priya: I went to the welding workshop last Saturday (6 September "
        "2024). "
        "Marcus: Oh nice! I signed up for a cello class yesterday (7 "
        "September 2024).\n"
        '→ {"reasoning": "Priya has a dated event. Marcus has a dated '
        'event.", "facts": ['
        '{"type": "event_date", "subject": "Priya", "value": "Priya attended '
        'a welding workshop on 6 September 2024", "volatile": false, '
        '"confidence": 0.95},'
        '{"type": "event_date", "subject": "Marcus", "value": "Marcus signed '
        'up for a cello class on 7 September 2024", "volatile": false, '
        '"confidence": 0.95}]}\n\n'
        "[DATE: 2023-05-08 | SPEAKER: Sarah]\n"
        "Sarah: I'm a cardiology nurse, I've been doing it for 8 years. I "
        "have a golden retriever named Buddy.\n"
        '→ {"reasoning": "Sarah states job, tenure, and pet.", "facts": ['
        '{"type": "profile_fact", "subject": "Sarah", "value": "Sarah is a '
        'cardiology nurse with 8 years experience", "volatile": false, '
        '"confidence": 0.95},'
        '{"type": "profile_fact", "subject": "Sarah", "value": "Sarah owns a '
        'golden retriever named Buddy", "volatile": false, "confidence": '
        "0.95}]}\n\n"
        "[DATE: 2024-09-08 | SPEAKER: Priya]\n"
        "Priya: That sounds amazing! You are so brave.\n"
        '→ {"reasoning": "Conversational reaction — no durable facts.", '
        '"facts": []}\n\n'
        f"MESSAGE: {message}\n\n"
        "Return ONLY the JSON object:"
    )

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": OLLAMA_KEEP_ALIVE,
                # num_predict is 1024 so longer messages (up to about 8 facts)
                # are not cut off mid-JSON.
                "options": {
                    **OLLAMA_GPU_OPTIONS,
                    "temperature": 0.1,
                    "num_predict": 1024,
                },
            },
            timeout=120,
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"[EXTRACT] Ollama returned {resp.status_code}: {resp.text}"
            )

        raw_response = resp.json().get("response", "{}")
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as json_err:
            # Model truncated the JSON (num_predict hit mid-object). Attempt
            # repair before giving up: a partial fact list is better than none.
            logger.warning(
                f"[EXTRACT] JSON truncated by model (char {json_err.pos}), "
                "attempting repair. "
                f"Raw tail: {raw_response[-80:]!r}"
            )
            parsed = _repair_truncated_json(raw_response)
            if not parsed.get("facts"):
                logger.warning(
                    "[EXTRACT] JSON repair yielded no facts — turn will be "
                    "skipped"
                )

        if not isinstance(parsed, dict):
            logger.warning(
                "[EXTRACT] Model returned JSON that is not an object — "
                "treating as no facts"
            )
            parsed = {"reasoning": "", "facts": []}
        reasoning = parsed.get("reasoning", "")
        facts = parsed.get("facts", [])
        if not isinstance(facts, list):
            facts = []
        valid = []

        if reasoning:
            logger.debug(f"[EXTRACT] reasoning: {reasoning}")

        try:
            from chatsorter.features.scoring.confidence import (
                score_confidence,
                should_store,
            )

            _use_algo_confidence = True
        except ImportError:
            logger.warning(
                "[EXTRACT] confidence.py not found — using model confidence"
            )
            _use_algo_confidence = False

        for f in facts:
            if not isinstance(f, dict):
                continue
            t = f.get("type")
            v = f.get("value")
            if t not in set(FACT_TYPES) or not isinstance(v, str):
                continue
            v = v.strip()
            vl = v.lower()

            if vl in {"yes", "no", "unknown", "null", "n/a", "none"}:
                continue
            if t == "age" and (not v.isdigit() or not (13 <= int(v) <= 100)):
                continue
            if t == "location" and len(v.split()) > 5:
                continue
            if t == "job" and len(v.split()) > 6:
                continue

            if _use_algo_confidence:
                conf = score_confidence(message, t, v)
                if not should_store(conf, t):
                    logger.debug(
                        f"[EXTRACT] Dropped low-confidence fact ({conf:.2f}): "
                        f"{t}={v[:40]}"
                    )
                    continue
            else:
                conf = float(f.get("confidence", 0.9))
                if conf < 0.6:
                    continue

            # subject can come back as null/number from the model. It becomes
            # part of the storage key ("<subject>_<type>"), so keep it short
            # and free of "__".
            subject = str(f.get("subject") or "").strip()
            subject = re.sub(
                r"_{2,}", "_", re.sub(r"[\x00-\x1f/\\:]", "", subject)
            )[:60]
            if t in ("profile_fact", "event_date") and (
                subject.lower()
                in _PRONOUN_SUBJECTS_FIRST | _PRONOUN_SUBJECTS_SECOND
                or not subject
            ):
                subject, v = _normalize_pronoun_fact(subject or "I", v, role)
            elif subject and t in ("profile_fact", "event_date"):
                first_person_rewrites = [
                    (r"^I am\b", f"{subject} is"),
                    (r"^I'm\b", f"{subject} is"),
                    (r"^I was\b", f"{subject} was"),
                    (r"^I have\b", f"{subject} has"),
                    (r"^I own\b", f"{subject} owns"),
                    (r"^I work\b", f"{subject} works"),
                    (r"^I use\b", f"{subject} uses"),
                    (r"^I go\b", f"{subject} goes"),
                    (r"^I study\b", f"{subject} studies"),
                    (r"^My\b", f"{subject}'s"),
                    (r"^I\b", subject),
                ]
                for pattern, replacement in first_person_rewrites:
                    rewritten = re.sub(
                        pattern, replacement, v, flags=re.IGNORECASE
                    )
                    if rewritten != v:
                        v = rewritten
                        break
                if not v.lower().startswith(subject.lower()):
                    v = f"{subject} {v}"

            if t in ("profile_fact", "event_date") and subject:
                subject, v, keep = _check_subject(subject, v, message)
                if not keep:
                    logger.warning(
                        f"[EXTRACT] Dropped fact about '{subject}': name does "
                        "not appear in the message"
                    )
                    continue

            v = _normalize_dates(v)
            if t == "event_date" and _date_is_implausible(
                v, message, header_date or session_date or ""
            ):
                logger.warning(
                    "[EXTRACT] Dropped event with an unsupported date: "
                    f"{v[:80]}"
                )
                continue

            volatile = f.get("volatile", t in STATUS_TYPES)
            if t in STATIC_FACT_TYPES:
                volatile = False
            elif t in STATUS_TYPES:
                volatile = True
            elif t in LIST_TYPES:
                # A list fact is stored as one more item with its own date.
                # Marking it temporary would send it to the one-slot status
                # store, where each new fact overwrites the last.
                volatile = False

            valid.append(
                {
                    "type": t,
                    "subject": subject,
                    "value": v,
                    "confidence": round(conf, 2),
                    "volatile": volatile,
                }
            )

        if not valid:
            logger.info(
                "[EXTRACT] Model found no extractable facts in this message"
            )

        logger.info(
            f"[EXTRACT] {len(valid)} facts "
            f"({sum(1 for f in valid if f.get('volatile'))} volatile)"
        )
        return valid

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"[EXTRACT] Unexpected error: {e}") from e


def judge_supersession(new_fact: str, old_facts: List[str]) -> List[str]:
    """Ask the local model which OLD facts the NEW fact replaces (the person
    changed their mind, moved, switched, corrected themselves). Returns the
    subset of old_facts that are replaced. Returns [] on ANY problem, which
    means "keep everything".
    """
    if not old_facts:
        return []
    numbered = "\n".join(f"{i}: {t}" for i, t in enumerate(old_facts))
    prompt = (
        "You maintain a memory of facts about people. A NEW fact was just "
        "stated. "
        "For each OLD fact, decide whether the NEW fact REPLACES it.\n\n"
        "REPLACES means: after the new fact, the old fact is no longer true "
        "because the "
        "person changed their mind, moved, switched, corrected themselves or "
        "stopped.\n"
        "KEEP means both can be true at the same time: a different attribute, "
        "an additional "
        "item, more or less detail about the same thing, or the same thing "
        "said again. "
        "If you are not sure, answer KEEP.\n\n"
        "Examples:\n"
        "  OLD 'Sam likes JavaScript'  NEW 'Sam hates JavaScript'            "
        "-> REPLACES\n"
        "  OLD 'Sam lives in Denver'   NEW 'Sam moved to Austin'             "
        "-> REPLACES\n"
        "  OLD 'Sam's favourite colour is blue'  NEW 'Sam's favourite colour "
        "is black' -> REPLACES\n"
        "  OLD 'Sam has a dog named Biscuit'  NEW 'Sam has a cat named Milo' "
        "-> KEEP\n"
        "  OLD 'Sam likes Python'  NEW 'Sam likes JavaScript'                "
        "-> KEEP\n"
        "  OLD 'Sam is a nurse'  NEW 'Sam studies for an exam'               "
        "-> KEEP\n"
        "  OLD 'Sam owns a clothing store'  NEW 'Sam owns a business'         "
        "-> KEEP (less detail)\n"
        "  OLD 'Sam wants to open a studio'  NEW 'Sam is looking for a studio "
        "space' -> KEEP (same plan, more detail)\n"
        "  OLD 'Sam works hard'  NEW 'Sam works hard on his business'        "
        "-> KEEP (more detail)\n\n"
        f"NEW: {new_fact}\n\nOLD facts:\n{numbered}\n\n"
        'Return ONLY JSON: {"replaced": [numbers of the OLD facts that are '
        "REPLACED]}. "
        'Use {"replaced": []} if none.'
    )
    SUPERSESSION_STATS["judged"] += 1
    last_problem = ""
    for attempt in (1, 2):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {
                        **OLLAMA_GPU_OPTIONS,
                        "temperature": 0.0,
                        "num_predict": 120,
                    },
                },
                timeout=45,
            )
            if resp.status_code != 200:
                last_problem = f"HTTP {resp.status_code}"
                continue
            parsed = json.loads(resp.json().get("response", "{}"))
            idxs = (
                parsed.get("replaced", [])
                if isinstance(parsed, dict)
                else None
            )
            if not isinstance(idxs, list):
                last_problem = "answer was not a list"
                continue
            out = []
            for i in idxs:
                if (
                    isinstance(i, int)
                    and 0 <= i < len(old_facts)
                    and old_facts[i] not in out
                ):
                    out.append(old_facts[i])
            return out
        except Exception as e:
            last_problem = str(e)
    # Both attempts failed: keep everything (safe default) but make it visible.
    SUPERSESSION_STATS["failed"] += 1
    logger.warning(
        f"[SUPERSEDE] judge FAILED ({last_problem}); keeping all facts for "
        f"{new_fact!r}. Failures so far: {SUPERSESSION_STATS['failed']}"
        f"/{SUPERSESSION_STATS['judged']}"
    )
    return []


def generate_topics(summary_text: str, max_topics: int = 5) -> List[str]:
    if not summary_text or not summary_text.strip():
        return []

    if not is_ready():
        raise RuntimeError(
            "[TOPICS] Ollama is not ready — cannot generate topics"
        )

    prompt = (
        f"Give up to {max_topics} short topic tags for this summary — "
        "concrete nouns or short noun phrases (1-2 words each) that describe "
        "what it's actually about. No filler words, pronouns, or generic "
        "verbs.\n\n"
        'Return ONLY valid JSON: {"topics": ["...", "..."]}\n\n'
        f"Summary: {summary_text}\n\n"
        "JSON:"
    )

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    **OLLAMA_GPU_OPTIONS,
                    "temperature": 0.1,
                    "num_predict": 80,
                },
            },
            timeout=120,
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"[TOPICS] Ollama returned {resp.status_code}: {resp.text}"
            )

        parsed = json.loads(resp.json().get("response", "{}"))
        topics = parsed.get("topics", [])
        topics = [
            t.strip() for t in topics if isinstance(t, str) and t.strip()
        ]

        if not topics:
            raise RuntimeError("[TOPICS] Model returned empty topic list")

        return topics[:max_topics]

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"[TOPICS] Unexpected error: {e}") from e


def merge_facts(state: Dict[str, Any], new_facts: List[Dict[str, Any]]):
    if state is None:
        state = {}
    for f in new_facts:
        t, v = f["type"], f["value"]
        if t in STATIC_FACT_TYPES:
            state[t] = v
        else:
            state.setdefault(t, [])
            if v not in state[t]:
                state[t].append(v)
    return state


def calculate_summary_delta(old: str, new: str) -> Dict[str, Any]:
    o, n = set(old.split()), set(new.split())
    return {
        "added_words": list(n - o),
        "removed_words": list(o - n),
        "similarity": len(o & n) / max(len(o | n), 1),
    }


__all__ = [
    "generate_summary",
    "extract_structured_facts",
    "merge_facts",
    "should_extract",
    "generate_topics",
    "calculate_summary_delta",
    "preload_model",
    "is_ready",
    "FACT_TYPES",
    "LIST_TYPES",
    "STATIC_FACT_TYPES",
    "STATUS_TYPES",
    "STALE_DAYS",
    "OVERRIDE_TYPES",
]
