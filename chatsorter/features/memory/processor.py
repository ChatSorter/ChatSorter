import uuid
import re
import sys
import time
import calendar
import logging
import threading
from collections import defaultdict
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone, timedelta

from chatsorter.features.extraction import extract_entities
from chatsorter.utils.sanitization import hash_api_key
from chatsorter.features.scoring import calculate_importance_score
from chatsorter.features.summarization import generate_summary, generate_topics
from chatsorter.features.summarization.generator import (
    extract_structured_facts,
    should_extract,
    judge_supersession,
    SUPERSEDABLE_TYPES,
    SUPERSESSION_ENABLED,
)
from chatsorter.features.embeddings import (
    get_embedding_cached,
    cosine_similarity,
)

logger = logging.getLogger(__name__)


_WEEKDAY_INDEX = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def _fmt_date(dt: datetime) -> str:
    """Format datetime as '6 May 2023' — no leading zero on the day.

    %-d is Linux-only. On Windows, use %d and strip the leading zero.
    """
    if sys.platform.startswith("win"):
        return dt.strftime("%d %B %Y").lstrip("0") or dt.strftime("%d %B %Y")
    return dt.strftime("%-d %B %Y")


def _safe_replace(
    dt: datetime, year: Optional[int] = None, month: Optional[int] = None
) -> datetime:
    """dt.replace(year=..., month=...) that clamps the day instead of raising.
    The plain version raises ValueError for 29 Feb + "last year", or for
    "2 months ago" counted from the 30th/31st, and that error used to make the
    whole message fail to store.
    """
    y = year if year is not None else dt.year
    m = month if month is not None else dt.month
    day = min(dt.day, calendar.monthrange(y, m)[1])
    return dt.replace(year=y, month=m, day=day)


def _prev_weekday(base: datetime, weekday: int) -> datetime:
    days_back = (base.weekday() - weekday) % 7 or 7
    return base - timedelta(days=days_back)


def _next_weekday(base: datetime, weekday: int) -> datetime:
    days_fwd = (weekday - base.weekday()) % 7 or 7
    return base + timedelta(days=days_fwd)


def resolve_relative_dates(text: str, session_date_str: str) -> str:
    """Scan *text* for relative date expressions and append the resolved date
    in parentheses.  E.g. "last Saturday" -> "last Saturday (6 May 2023)".
    """
    try:
        return _resolve_relative_dates(text, session_date_str)
    except Exception as e:
        # Never let a date edge case (e.g. "99999999 days ago") drop a message.
        logger.warning(
            "[DATES] could not resolve relative dates, storing text "
            f"unchanged: {e}"
        )
        return text


def _resolve_relative_dates(text: str, session_date_str: str) -> str:
    if not session_date_str:
        return text

    try:
        base = datetime.strptime(session_date_str[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return text

    resolved = text

    anchors = {
        r"\byesterday\b": base - timedelta(days=1),
        r"\btomorrow\b": base + timedelta(days=1),
        r"\btoday\b": base,
        r"\blast\s+year\b": _safe_replace(base, year=base.year - 1),
        r"\bnext\s+year\b": _safe_replace(base, year=base.year + 1),
    }
    for pattern, target in anchors.items():
        resolved = re.sub(
            pattern,
            lambda m, t=target: f"{m.group(0)} ({_fmt_date(t)})",
            resolved,
            flags=re.IGNORECASE,
        )

    weekday_pat = re.compile(
        r"\b(last|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|"
        r"sunday)\b",
        re.IGNORECASE,
    )

    def _replace_weekday(m):
        direction, day_name = m.group(1).lower(), m.group(2).lower()
        idx = _WEEKDAY_INDEX[day_name]
        target = (
            _prev_weekday(base, idx)
            if direction == "last"
            else _next_weekday(base, idx)
        )
        return f"{m.group(0)} ({_fmt_date(target)})"

    resolved = weekday_pat.sub(_replace_weekday, resolved)

    _NUM_WORDS = {
        "a": 1,
        "an": 1,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
    }
    ago_pat = re.compile(
        r"\b(\d+|a|an|one|two|three|four|five)\s+(day|week|month|year)"
        r"s?\s+ago\b",
        re.IGNORECASE,
    )

    def _replace_ago(m):
        raw, unit = m.group(1).lower(), m.group(2).lower()
        n = int(raw) if raw.isdigit() else _NUM_WORDS[raw]
        if unit == "day":
            target = base - timedelta(days=n)
        elif unit == "week":
            target = base - timedelta(weeks=n)
        elif unit == "year":
            target = _safe_replace(base, year=base.year - n)
        else:
            month = base.month - n
            year = base.year + (month - 1) // 12
            month = ((month - 1) % 12) + 1
            target = _safe_replace(base, year=year, month=month)
        return f"{m.group(0)} ({_fmt_date(target)})"

    resolved = ago_pat.sub(_replace_ago, resolved)

    in_pat = re.compile(r"\bin\s+(\d+)\s+(day|week|month)s?\b", re.IGNORECASE)

    def _replace_in(m):
        n, unit = int(m.group(1)), m.group(2).lower()
        if unit == "day":
            target = base + timedelta(days=n)
        elif unit == "week":
            target = base + timedelta(weeks=n)
        else:
            month = base.month + n
            year = base.year + (month - 1) // 12
            month = ((month - 1) % 12) + 1
            target = _safe_replace(base, year=year, month=month)
        return f"{m.group(0)} ({_fmt_date(target)})"

    resolved = in_pat.sub(_replace_in, resolved)

    resolved = re.sub(
        r"\blast\s+week\b",
        lambda m: (
            f"{m.group(0)} " f"(week of {_fmt_date(base - timedelta(days=7))})"
        ),
        resolved,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(
        r"\bnext\s+week\b",
        lambda m: (
            f"{m.group(0)} " f"(week of {_fmt_date(base + timedelta(days=7))})"
        ),
        resolved,
        flags=re.IGNORECASE,
    )

    # Parts of today, and the night before.
    resolved = re.sub(
        r"\b(this\s+(?:morning|afternoon|evening)|tonight)\b",
        lambda m: f"{m.group(0)} ({_fmt_date(base)})",
        resolved,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(
        r"\blast\s+night\b",
        lambda m: f"{m.group(0)} ({_fmt_date(base - timedelta(days=1))})",
        resolved,
        flags=re.IGNORECASE,
    )
    # Weekends and "this week". The weekend is named by its Saturday. "next
    # weekend" is left alone on purpose: said on a Wednesday it can mean either
    # of two weekends.
    saturday = (
        base - timedelta(days=1)
        if base.weekday() == 6
        else base + timedelta(days=(5 - base.weekday()) % 7)
    )
    resolved = re.sub(
        r"\bthis\s+weekend\b",
        lambda m: f"{m.group(0)} (weekend of {_fmt_date(saturday)})",
        resolved,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(
        r"\blast\s+weekend\b",
        lambda m: (
            f"{m.group(0)} (weekend of "
            f"{_fmt_date(saturday - timedelta(days=7))})"
        ),
        resolved,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(
        r"\bthis\s+week\b",
        lambda m: (
            f"{m.group(0)} (week of "
            f"{_fmt_date(base - timedelta(days=base.weekday()))})"
        ),
        resolved,
        flags=re.IGNORECASE,
    )

    def _shift_month(dt: datetime, delta: int) -> datetime:
        month = dt.month + delta
        year = dt.year + (month - 1) // 12
        month = ((month - 1) % 12) + 1
        return dt.replace(year=year, month=month, day=1)

    resolved = re.sub(
        r"\blast\s+month\b",
        lambda m: f"{m.group(0)} ({_shift_month(base, -1).strftime('%B %Y')})",
        resolved,
        flags=re.IGNORECASE,
    )
    resolved = re.sub(
        r"\bnext\s+month\b",
        lambda m: f"{m.group(0)} ({_shift_month(base, +1).strftime('%B %Y')})",
        resolved,
        flags=re.IGNORECASE,
    )

    return resolved


def _snapshot_range(snapshot: list, message_count: int) -> Dict[str, int]:
    """First and last message number covered by a snapshot. Uses the message
    numbers stored with each buffered message, so a window cut short at a
    session boundary (which ends one message before the current total) is still
    reported correctly.
    """
    seqs = [m["seq"] for m in snapshot if isinstance(m.get("seq"), int)]
    if len(seqs) == len(snapshot) and seqs:
        return {"start": min(seqs), "end": max(seqs)}
    return {
        "start": max(1, message_count - len(snapshot) + 1),
        "end": message_count,
    }


class MemoryProcessor:

    def __init__(self, json_manager, vector_db=None):
        self.json_manager = json_manager
        self.vector_db = vector_db

        # In-memory buffer: keyed by buffer_key (company:user:chat)
        self.message_buffer: Dict[str, List[Dict]] = {}

        # Per-key locks stop two concurrent requests from both flushing a
        # summary or racing on the counter.
        self._buffer_locks: Dict[str, threading.Lock] = defaultdict(
            threading.Lock
        )

        # total_messages is loaded from message_counts.json on first access and
        # saved after every increment, so a server restart doesn't reset it. A
        # local cache avoids reading the file on every message.
        self._total_messages_cache: Dict[str, int] = {}

    def _get_total_messages(self, buffer_key: str) -> int:
        """Return the durable message count for buffer_key, loading it from
        disk if needed."""
        if buffer_key in self._total_messages_cache:
            return self._total_messages_cache[buffer_key]
        try:
            count = self.json_manager.load_message_count(buffer_key)
            self._total_messages_cache[buffer_key] = count
            return count
        except Exception as e:
            logger.warning(
                f"[PROCESSOR] Could not load message count for {buffer_key}: "
                f"{e}"
            )
            self._total_messages_cache[buffer_key] = 0
            return 0

    def _increment_total_messages(self, buffer_key: str) -> int:
        """Increment and persist the message count. Returns the new total."""
        new_count = self._get_total_messages(buffer_key) + 1
        self._total_messages_cache[buffer_key] = new_count
        try:
            self.json_manager.save_message_count(buffer_key, new_count)
        except Exception as e:
            logger.warning(
                "[PROCESSOR] Could not persist message count for "
                f"{buffer_key}: {e}"
            )
        return new_count

    def process_message(
        self,
        chat_id: str,
        message: str,
        tool_result: Optional[Dict] = None,
        api_key: Optional[str] = None,
        company_id: Optional[str] = None,
        user_id: Optional[str] = None,
        settings: Optional[Dict] = None,
        role: str = "user",
        session_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            settings = settings or {}
            role = role if role in ("user", "assistant") else "user"

            if not company_id and api_key:
                try:
                    company_id = hash_api_key(api_key)[:16]
                except Exception as e:
                    logger.warning(
                        f"[PROCESSOR] Company id resolution failed: {e}"
                    )
                    company_id = "default"

            company_id = company_id or "default"
            user_id = user_id or "default_user"
            buffer_key = f"{company_id}:{user_id}:{chat_id}"

            # First message for this chat: create its buffer and metadata.
            with self._buffer_locks[buffer_key]:
                if buffer_key not in self.message_buffer:
                    self.message_buffer[buffer_key] = []
                    self.json_manager.create_chat_metadata(
                        chat_id, company_id, user_id
                    )

            messages_per_summary = int(settings.get("messages_per_summary", 5))

            if session_date:
                message = resolve_relative_dates(message, session_date)

            entities = extract_entities(message)
            importance = float(
                calculate_importance_score(message=message, entities=entities)
            )

            total_count = self._increment_total_messages(buffer_key)

            msg_obj = {
                "message": message,
                "role": role,
                "importance": importance,
                "entities": entities,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_date": session_date,
                "seq": total_count,
            }

            # Hold the lock for the entire check-and-clear sequence so that:
            # 1. Two concurrent requests cannot both see buffer_count >=
            # messages_per_summary and both trigger a summary flush.
            # 2. The buffer is cleared atomically with the snapshot so no
            # messages are lost between the two operations.
            with self._buffer_locks[buffer_key]:
                snapshot = []
                # A summary window must not mix two sessions: a window is
                # stamped with one session date, so a message that belongs to a
                # later session would be filed under an earlier date (e.g. said
                # on 29 Jan, stored as 20 Jan). When the session date changes,
                # the messages already waiting are summarized now as a shorter
                # window, and this message starts the next one.
                boundary = False
                waiting = self.message_buffer[buffer_key]
                if session_date and waiting:
                    prev_date = next(
                        (
                            m["session_date"]
                            for m in reversed(waiting)
                            if m.get("session_date")
                        ),
                        None,
                    )
                    if prev_date and prev_date != session_date:
                        snapshot = list(waiting)
                        self.message_buffer[buffer_key] = []
                        boundary = True

                self.message_buffer[buffer_key].append(msg_obj)
                buffer = self.message_buffer[buffer_key]
                buffer_count = len(buffer)
                max_importance = max(
                    (m["importance"] for m in buffer), default=0
                )
                should_summarize = (
                    boundary or buffer_count >= messages_per_summary
                )

                if should_summarize and not boundary:
                    snapshot = list(buffer)
                    self.message_buffer[buffer_key] = []
                if should_summarize:
                    logger.info(
                        f"[PROCESSOR] Snapshot {chat_id} | "
                        f"msgs={len(snapshot)} max_imp={max_importance:.2f}"
                        f"{' (session boundary)' if boundary else ''}"
                    )

            # Extract facts from both user and assistant roles.
            # In a two-person human conversation both speakers carry facts;
            # restricting to role="user" silently drops the second speaker.
            needs_extraction = should_extract(message)
            facts = []
            extraction_failed = False
            if needs_extraction:
                # A slow/overloaded Ollama (e.g. 120s read timeout) must not
                # throw away this message. By this point it is already in the
                # buffer and any summary snapshot has already been cut and the
                # buffer cleared, so letting the exception escape would lose
                # the whole snapshot. Try twice (a single timeout usually
                # clears), then keep the message and report the failure.
                extract_err = None
                for attempt in (1, 2):
                    try:
                        facts = extract_structured_facts(
                            message, session_date=session_date, role=role
                        )
                        extract_err = None
                        break
                    except Exception as e:
                        extract_err = e
                        logger.warning(
                            f"[PROCESSOR] Fact extraction attempt {attempt}/2 "
                            "failed "
                            f"in {chat_id}: {e}"
                        )
                if extract_err is not None:
                    extraction_failed = True
                    logger.error(
                        f"[EXTRACT-LOST] Facts for one message in {chat_id} "
                        "were NOT "
                        f"extracted (message kept): {extract_err}"
                    )
                    facts = []
                    needs_extraction = False

            return {
                "success": True,
                "message_count": total_count,
                "buffer_count": buffer_count,
                "should_summarize": should_summarize,
                "company_id": company_id,
                "user_id": user_id,
                "settings": settings,
                "importance_score": importance,
                "snapshot": snapshot,
                "needs_extraction": needs_extraction,
                "raw_message": message,
                "facts": facts,
                "extraction_failed": extraction_failed,
                "session_date": session_date,
            }

        except Exception as e:
            logger.error(
                f"[PROCESSOR] process_message error: {e}", exc_info=True
            )
            return {
                "success": False,
                "error": str(e),
                "should_summarize": False,
                "needs_extraction": False,
                "message_count": 0,
            }

    def create_background_summary(
        self,
        chat_id: str,
        message_count: int,
        company_id: str,
        settings: Dict,
        user_id: str = "default_user",
        snapshot: list = None,
        session_date: str = None,
    ):
        """Build and store one Layer-2 summary for a snapshot of messages."""
        try:
            if not snapshot:
                return True

            def _fmt_message(m):
                msg = m["message"]
                if msg.startswith("[DATE:"):
                    return msg
                role = m.get("role", "user").capitalize()
                return f"{role}: {msg}"

            all_text = "\n".join(_fmt_message(m) for m in snapshot)
            scores = [m.get("importance", 5.0) for m in snapshot]
            avg_importance = sum(scores) / len(scores)

            effective_date = session_date
            for m in snapshot:
                sd = m.get("session_date")
                if sd:
                    effective_date = sd
                    break

            # The model call can time out while Ollama is busy. Try three times
            # with a pause; the snapshot has already left the buffer, so giving
            # up on the first timeout would silently lose these messages from
            # Layer 2.
            summary_text = None
            last_err = None
            for attempt in (1, 2, 3):
                try:
                    summary_text = generate_summary(
                        messages_text=all_text,
                        session_date=effective_date,
                    )
                    last_err = None
                    break
                except Exception as gen_err:
                    last_err = gen_err
                    logger.warning(
                        f"[PROCESSOR] Summary attempt {attempt}/3 failed for "
                        f"{chat_id}: {gen_err}"
                    )
                    if attempt < 3:
                        time.sleep(2 * attempt)
            if last_err is not None:
                logger.error(
                    f"[SUMMARY-LOST] No Layer-2 summary for {len(snapshot)} "
                    "messages "
                    f"(chat {chat_id}, up to message {message_count}): "
                    f"{last_err}"
                )
                return False

            if not summary_text or len(summary_text.strip()) < 5:
                return True
            if (
                summary_text.strip().lower()
                == "no significant information exchanged."
            ):
                return True

            embedding = get_embedding_cached(summary_text)
            try:
                topics = generate_topics(summary_text)
            except Exception as topic_err:
                # Topic tags are optional. A failed tag call must not throw
                # away the summary that has already been written.
                logger.warning(
                    f"[PROCESSOR] Topic tags skipped for {chat_id}: "
                    f"{topic_err}"
                )
                topics = []

            summary_data = {
                "summary_id": str(uuid.uuid4()),
                "summary": summary_text,
                "importance_score": round(avg_importance, 2),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "topics": topics,
                "message_range": _snapshot_range(snapshot, message_count),
            }
            if effective_date:
                summary_data["session_date"] = effective_date

            success = self.json_manager.save_summary(
                chat_id=chat_id,
                summary_data=summary_data,
                company_id=company_id,
                user_id=user_id,
            )
            if not success:
                logger.error(
                    f"[SUMMARY-LOST] Summary for chat {chat_id} was generated "
                    "but "
                    f"could not be saved"
                )
                return False

            if self.vector_db:
                try:
                    self.vector_db.add_memory(
                        chat_id=chat_id,
                        content=summary_text,
                        embedding=embedding,
                        company_id=company_id,
                        metadata={
                            "topics": topics,
                            "importance": avg_importance,
                            "user_id": user_id,
                        },
                    )
                except Exception as ve:
                    logger.error(f"[PROCESSOR] Vector sync error: {ve}")
            return True

        except Exception as e:
            logger.error(
                f"[SUMMARY-LOST] Layer 2 error for chat {chat_id}: {e}",
                exc_info=True,
            )
            return False

    def flush_buffer(
        self,
        chat_id: str,
        company_id: str,
        user_id: str,
        settings: Optional[Dict] = None,
    ):
        """Summarize the messages still waiting in the buffer (fewer than
        messages_per_summary). Without this, the last few messages of a
        conversation never get a Layer-2 summary. Returns True/False like
        create_background_summary, or True when the buffer was empty.
        """
        buffer_key = f"{company_id}:{user_id}:{chat_id}"
        with self._buffer_locks[buffer_key]:
            snapshot = list(self.message_buffer.get(buffer_key, []))
            self.message_buffer[buffer_key] = []
        if not snapshot:
            return True
        return self.create_background_summary(
            chat_id,
            self._get_total_messages(buffer_key),
            company_id,
            settings or {},
            user_id,
            snapshot,
            None,
        )

    def forget_chat(self, company_id: str, user_id: str, chat_id: str):
        """Drop in-memory state for a chat after its stored data was purged."""
        buffer_key = f"{company_id}:{user_id}:{chat_id}"
        with self._buffer_locks[buffer_key]:
            self.message_buffer.pop(buffer_key, None)
        self._total_messages_cache.pop(buffer_key, None)
        try:
            self.json_manager.save_message_count(buffer_key, 0)
        except Exception as e:
            logger.warning(
                f"[PROCESSOR] Could not reset message count for {buffer_key}: "
                f"{e}"
            )

    _SUPERSEDE_MIN_SIMILARITY = (
        0.55  # cosine pre-filter before asking the judge
    )
    _SUPERSEDE_MAX_CANDIDATES = 4

    def _annotate_supersession(
        self,
        facts,
        company_id,
        user_id,
        chat_id,
        cross_chat=False,
        judge_fn=None,
        embed_fn=None,
        similarity_fn=None,
    ):
        """Adds fact["supersedes"] = [old sentences] to each new fact that
        replaces stored ones. The old facts are kept (history questions still
        need them); storage marks them superseded and retrieval ranks the
        current one first. Never raises; on any failure the facts come back
        untouched.
        """
        if not SUPERSESSION_ENABLED or not facts:
            return facts
        try:
            judge_fn = judge_fn or judge_supersession
            embed_fn = embed_fn or get_embedding_cached
            similarity_fn = similarity_fn or cosine_similarity

            stored = (
                self.json_manager.load_structured_facts(
                    company_id,
                    user_id,
                    chat_id=None if cross_chat else chat_id,
                    cross_chat=cross_chat,
                )
                or {}
            )

            # Active (not already superseded) list-type sentences currently
            # stored.
            existing = []
            for key, data in stored.items():
                base = key.split("__")[0]
                if not isinstance(data, dict) or data.get("superseded"):
                    continue
                if any(
                    base == t or base.endswith("_" + t)
                    for t in SUPERSEDABLE_TYPES
                ):
                    val = data.get("value")
                    if isinstance(val, str) and val.strip():
                        existing.append(val.strip())
            if not existing:
                return facts

            def first_word(s):
                m = re.match(r"\s*([A-Za-z][\w'\u2019-]*)", s or "")
                w = m.group(1).lower() if m else ""
                # "Sarah's friend ..." and "Sarah is ..." are the same person.
                return re.sub(r"['\u2019]s$", "", w)

            batch_new = [str(f.get("value", "")).strip() for f in facts]
            for fact in facts:
                if fact.get("type") not in SUPERSEDABLE_TYPES:
                    continue
                new_text = str(fact.get("value", "")).strip()
                if not new_text:
                    continue
                who, new_vec, scored = first_word(new_text), None, []
                for old in existing:
                    if old.lower() == new_text.lower() or old in batch_new:
                        continue
                    if who and first_word(old) != who:  # only the same person
                        continue
                    if new_vec is None:
                        new_vec = embed_fn(new_text)
                    sim = similarity_fn(new_vec, embed_fn(old))
                    if sim >= self._SUPERSEDE_MIN_SIMILARITY:
                        scored.append((sim, old))
                if not scored:
                    continue
                scored.sort(reverse=True)
                candidates = [
                    t for _, t in scored[: self._SUPERSEDE_MAX_CANDIDATES]
                ]
                replaced = judge_fn(new_text, candidates)
                if replaced:
                    fact["supersedes"] = replaced
                    logger.info(
                        f"[SUPERSEDE] {new_text!r} replaces {len(replaced)} "
                        "older fact(s)"
                    )
            return facts
        except Exception as e:
            logger.warning(f"[SUPERSEDE] skipped: {e}")
            return facts

    def extract_and_store_facts(
        self,
        message: str,
        company_id: str,
        user_id: str,
        chat_id: str,
        facts: List[Dict[str, Any]] = None,
        parent_context: str = "",
        session_date: str = None,
        cross_chat: bool = False,
        role: str = "user",
    ):
        """Store Layer-3 facts. Returns True when stored (or nothing to store)
        and False when facts were extracted but could NOT be saved
        ([FACTS-LOST]).
        """
        try:
            if facts is None:
                if not should_extract(message):
                    return True
                facts = extract_structured_facts(
                    message, session_date=session_date, role=role
                )

            if not facts:
                return True

            # Mark older facts that these new ones replace ("blue" -> "black
            # now"). Never raises; on any problem the facts are stored exactly
            # as before.
            facts = self._annotate_supersession(
                facts, company_id, user_id, chat_id, cross_chat
            )

            saved = self.json_manager.save_structured_facts(
                facts=facts,
                company_id=company_id,
                user_id=user_id,
                source_chat_id=chat_id,
                parent_context=parent_context,
                cross_chat=cross_chat,
                session_date=session_date,
            )
            if not saved:
                logger.error(
                    f"[FACTS-LOST] {len(facts)} extracted fact(s) for chat "
                    f"{chat_id} "
                    f"could not be saved"
                )
                return False

            logger.info(
                f"[PROCESSOR] Layer 3 extracted {len(facts)} facts "
                f"({'cross-chat' if cross_chat else f'scoped to {chat_id}'})"
            )
            return True

        except Exception as e:
            logger.error(
                f"[FACTS-LOST] Layer 3 error for chat {chat_id}: {e}",
                exc_info=True,
            )
            return False
