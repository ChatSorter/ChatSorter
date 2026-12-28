"""JSON storage for summaries and facts.

Every write takes a per-file lock and goes through an atomic write (write to
.tmp, then rename), so concurrent requests cannot overwrite each other's
updates.

With cross_chat=False (default) facts live in
chats/<company>/<user>/<chat_id>/facts.json. With cross_chat=True they go to
chats/<company>/<user>/master.json.
"""

import os
import re
import json
import time
import logging
import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Per-file locks, created on first use and keyed by absolute path, so different
# files never contend.
_file_locks: defaultdict = defaultdict(threading.Lock)


def _atomic_json_write(path: str, data: dict) -> None:
    """Write *data* as JSON to *path* atomically."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
    # On Windows os.replace() raises PermissionError when another thread is
    # reading the destination at that instant (search reads these files without
    # a lock). Retry briefly instead of losing the write.
    for attempt in range(8):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def _human_date(value) -> str:
    """'2023-03-12' (or a longer ISO timestamp) -> '12 March 2023'; anything
    else is returned as is."""
    try:
        from datetime import datetime as _dt

        d = _dt.strptime(str(value)[:10], "%Y-%m-%d")
        return f"{d.day} {d.strftime('%B %Y')}"
    except (ValueError, TypeError):
        return str(value or "")


_DEDUP_STOP = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "will",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "and",
    "with",
    "his",
    "her",
    "their",
    "he",
    "she",
    "they",
    "it",
    "has",
    "have",
    "had",
    "be",
    "been",
    "that",
    "this",
    "also",
    "very",
    "really",
}
_DEDUP_DATE = re.compile(
    r"\b\d{1,2}\s+[A-Z][a-z]+\s+\d{4}\b|\b[A-Z][a-z]+\s+\d{4}\b|"
    r"\b\d{4}-\d{2}-\d{2}\b"
)


def _near_duplicate(a: str, b: str) -> bool:
    """True when two fact sentences say the same thing in different words.
    Token overlap only (no model call). Two dated sentences are never
    duplicates unless their dates match.
    """
    da = set(_DEDUP_DATE.findall(a))
    db = set(_DEDUP_DATE.findall(b))
    if (da or db) and da != db:
        return False

    def toks(x):
        x = _DEDUP_DATE.sub(" ", x).lower()
        out = set()
        for w in re.findall(r"[a-z0-9']+", x):
            if w in _DEDUP_STOP:
                continue
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
        return out

    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    jac = inter / len(ta | tb)
    if da and jac >= 0.5:
        return True
    small = min(len(ta), len(tb))
    return jac >= 0.7 or (small >= 3 and inter / small >= 0.9)


class JSONManager:

    def __init__(self, storage_backend=None):
        self.storage = storage_backend
        self._custom_db = None

        try:
            from config import BASE_DIR

            self.base_dir = BASE_DIR
        except ImportError:
            try:
                from ...config import BASE_DIR

                self.base_dir = BASE_DIR
            except ImportError:
                self.base_dir = os.getcwd()
                logger.warning(
                    f"[JSON] BASE_DIR not found, using {self.base_dir}"
                )

    def set_custom_db(self, custom_db):
        # Optional hook: an object with add_vector(vector, metadata) gets a
        # copy of every stored summary and fact. Nothing in this repository
        # sets it.
        self._custom_db = custom_db

    def _user_dir(self, company_id: str, user_id: str) -> str:
        return os.path.join(self.base_dir, "chats", company_id, user_id)

    def _chat_dir(self, company_id: str, user_id: str, chat_id: str) -> str:
        return os.path.join(self._user_dir(company_id, user_id), chat_id)

    def _summary_path(
        self, company_id: str, user_id: str, chat_id: str
    ) -> str:
        return os.path.join(
            self._chat_dir(company_id, user_id, chat_id), "summary.json"
        )

    def _master_path(self, company_id: str, user_id: str) -> str:
        return os.path.join(self._user_dir(company_id, user_id), "master.json")

    def _facts_path(self, company_id: str, user_id: str, chat_id: str) -> str:
        """Per-chat facts file — used when cross_chat=False (default)."""
        return os.path.join(
            self._chat_dir(company_id, user_id, chat_id), "facts.json"
        )

    def _message_count_path(self, company_id: str, user_id: str) -> str:
        """Stores persisted total_messages counters, keyed by buffer_key."""
        return os.path.join(
            self._user_dir(company_id, user_id), "message_counts.json"
        )

    def create_chat_metadata(
        self, chat_id, company_id="default", user_id="default_user"
    ):
        try:
            Path(self._chat_dir(company_id, user_id, chat_id)).mkdir(
                parents=True, exist_ok=True
            )
            return True
        except Exception as e:
            logger.error(f"[JSON] Failed to create chat dir: {e}")
            return False

    def load_message_count(self, buffer_key: str) -> int:
        """Load the persisted total_messages counter for a buffer_key.
        buffer_key format: '<company_id>:<user_id>:<chat_id>'
        Returns 0 if not found.
        """
        try:
            parts = buffer_key.split(":", 2)
            if len(parts) < 2:
                return 0
            company_id, user_id = parts[0], parts[1]
            path = self._message_count_path(company_id, user_id)
            if not os.path.exists(path):
                return 0
            with open(path, "r", encoding="utf-8") as f:
                counts = json.load(f)
            return int(counts.get(buffer_key, 0))
        except Exception as e:
            logger.warning(f"[JSON] load_message_count({buffer_key}): {e}")
            return 0

    def save_message_count(self, buffer_key: str, count: int) -> bool:
        """Persist the total_messages counter for a buffer_key.
        Thread-safe via _file_locks.
        """
        try:
            parts = buffer_key.split(":", 2)
            if len(parts) < 2:
                return False
            company_id, user_id = parts[0], parts[1]
            Path(self._user_dir(company_id, user_id)).mkdir(
                parents=True, exist_ok=True
            )
            path = self._message_count_path(company_id, user_id)

            with _file_locks[path]:
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        counts = json.load(f)
                else:
                    counts = {}
                counts[buffer_key] = count
                _atomic_json_write(path, counts)
            return True
        except Exception as e:
            logger.warning(f"[JSON] save_message_count({buffer_key}): {e}")
            return False

    def save_summary(
        self,
        chat_id,
        summary_data,
        company_id="default",
        user_id="default_user",
    ):
        """Save summaries. The generator now produces multi-sentence blocks
        (1-4 sentences, one fact each). We split on sentence boundaries so
        each fact gets its own entry and its own embedding at retrieval time.
        """
        try:
            Path(self._chat_dir(company_id, user_id, chat_id)).mkdir(
                parents=True, exist_ok=True
            )
            path = self._summary_path(company_id, user_id, chat_id)

            raw_summary = summary_data.get("summary", "")

            # Split multi-sentence block into individual sentences. Split only
            # where whitespace follows the punctuation: the old pattern also
            # split inside "$2.5 million", "3.5 hours" and "U.S.".
            import re as _re
            import uuid as _uuid

            _SENTINEL = "no significant information exchanged."
            sentences = [
                s.strip()
                for s in _re.split(r"(?<=[.!?])\s+", raw_summary.strip())
                if s.strip()
                and s.strip().lower() != _SENTINEL
                and len(s.strip()) > 10
            ]
            if (
                not sentences
                and raw_summary.strip()
                and raw_summary.strip().lower() != _SENTINEL
            ):
                sentences = [raw_summary.strip()]
            if not sentences:
                # Nothing worth storing (the model said nothing durable was
                # exchanged).
                return True

            with _file_locks[path]:
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        store = json.load(f)
                else:
                    store = {
                        "chat_id": chat_id,
                        "company_id": company_id,
                        "user_id": user_id,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "total_summaries": 0,
                        "summaries": [],
                    }

                base_ts = summary_data.get(
                    "timestamp", datetime.now(timezone.utc).isoformat()
                )
                base_imp = summary_data.get("importance_score", 5.0)
                base_topics = summary_data.get("topics", [])
                base_range = summary_data.get("message_range", {})
                base_sdate = summary_data.get("session_date")

                for sentence in sentences:
                    entry = {
                        "summary_id": str(_uuid.uuid4()),
                        "summary": sentence,
                        "importance_score": base_imp,
                        "timestamp": base_ts,
                        "topics": base_topics,
                        "message_range": base_range,
                        "decayable": base_imp < 8.0,
                    }
                    if base_sdate:
                        entry["session_date"] = base_sdate
                    store["summaries"].append(entry)

                    if self._custom_db:
                        try:
                            from features.embeddings import simple_embedding

                            self._custom_db.add_vector(
                                simple_embedding(sentence),
                                {
                                    "id": entry["summary_id"],
                                    "summary": sentence,
                                    "importance": base_imp,
                                    "timestamp": base_ts,
                                    "company_id": company_id,
                                    "user_id": user_id,
                                    "chat_id": chat_id,
                                    "type": "summary",
                                },
                            )
                        except Exception as e:
                            logger.error(
                                f"[JSON] Custom DB summary write failed: {e}"
                            )

                store["total_summaries"] = len(store["summaries"])
                store["last_updated"] = datetime.now(timezone.utc).isoformat()

                _atomic_json_write(path, store)

            logger.info(
                f"[JSON] {len(sentences)} sentence(s) → {chat_id} "
                f"(total: {store['total_summaries']})"
            )
            return True

        except Exception as e:
            logger.error(f"[JSON] save_summary error: {e}", exc_info=True)
            return False

    def load_summaries(
        self, chat_id, company_id="default", user_id="default_user"
    ):
        try:
            path = self._summary_path(company_id, user_id, chat_id)
            if not os.path.exists(path):
                return []
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f).get("summaries", [])
        except Exception as e:
            logger.error(f"[JSON] load_summaries error: {e}")
            return []

    def load_master(self, company_id="default", user_id="default_user"):
        try:
            path = self._master_path(company_id, user_id)
            if not os.path.exists(path):
                return []
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "memories" in data:
                return data.get("memories", [])
            return []
        except Exception as e:
            logger.error(f"[JSON] load_master error: {e}")
            return []

    def save_structured_facts(
        self,
        facts,
        company_id="default",
        user_id="default_user",
        source_chat_id="",
        parent_context: str = "",
        cross_chat: bool = False,
        session_date: Optional[str] = None,
    ):
        """Write extracted facts.

        cross_chat=False (default): facts go to
        chats/<company>/<user>/<chat_id>/facts.json, so each chat has its own
        isolated fact store.

        cross_chat=True: facts go to chats/<company>/<user>/master.json, shared
        by all of that user's chats.

        Thread-safe: per-file lock plus atomic write.
        """
        if not facts:
            return True
        try:
            try:
                from features.summarization.generator import (
                    LIST_TYPES,
                    STATUS_TYPES,
                    STALE_DAYS,
                )
            except ImportError:
                LIST_TYPES = {
                    "allergy",
                    "hobby",
                    "preference",
                    "pet",
                    "tool_usage",
                    "event_date",
                    "profile_fact",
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
                STALE_DAYS = 60

            # With cross_chat on, facts go to master.json; otherwise to this
            # chat's own facts.json.
            if cross_chat:
                Path(self._user_dir(company_id, user_id)).mkdir(
                    parents=True, exist_ok=True
                )
                path = self._master_path(company_id, user_id)
            else:
                chat_id = source_chat_id or "default_chat"
                Path(self._chat_dir(company_id, user_id, chat_id)).mkdir(
                    parents=True, exist_ok=True
                )
                path = self._facts_path(company_id, user_id, chat_id)

            with _file_locks[path]:
                store = self._load_store(path, company_id, user_id)
                now = datetime.now(timezone.utc).isoformat()

                for fact in facts:
                    ftype = fact.get("type")
                    fvalue = fact.get("value")
                    subject = fact.get("subject", "").strip()
                    conf = float(fact.get("confidence", 0.9))
                    volatile = fact.get("volatile", ftype in STATUS_TYPES)

                    if not ftype or fvalue is None:
                        continue

                    # Subject-scoped key prevents Caroline's facts overwriting
                    # Melanie's.
                    storage_key = f"{subject}_{ftype}" if subject else ftype

                    if volatile or ftype in STATUS_TYPES:
                        self._upsert_status(
                            store,
                            storage_key,
                            str(fvalue),
                            conf,
                            now,
                            source_chat_id,
                            STALE_DAYS,
                            session_date,
                        )
                    elif ftype in LIST_TYPES:
                        self._upsert_list(
                            store["facts"],
                            storage_key,
                            fvalue,
                            conf,
                            now,
                            source_chat_id,
                            session_date,
                        )
                        replaced = fact.get("supersedes")
                        if replaced:
                            self._mark_superseded(
                                store["facts"],
                                replaced,
                                fvalue,
                                now,
                                session_date,
                            )
                    else:
                        # Static fact: overwrite
                        store["facts"][storage_key] = {
                            "value": str(fvalue),
                            "confidence": conf,
                            "set_at": now,
                            "source": source_chat_id,
                        }
                        if session_date:
                            store["facts"][storage_key][
                                "session_date"
                            ] = session_date

                store["last_updated"] = now
                _atomic_json_write(path, store)

            if self._custom_db:
                self._sync_to_custom_db(
                    facts, company_id, user_id, source_chat_id, now
                )

            return True
        except Exception as e:
            logger.error(
                f"[JSON] save_structured_facts error: {e}", exc_info=True
            )
            return False

    def load_structured_facts(
        self,
        company_id="default",
        user_id="default_user",
        chat_id: Optional[str] = None,
        cross_chat: bool = False,
        as_of: Optional[datetime] = None,
    ):
        """Return facts for retrieval.

        cross_chat=False (default): read this chat's facts.json only. Needs
        chat_id. If the chat has no facts.json, no facts are returned (set
        CS_LEGACY_MASTER_FALLBACK=1 to fall back to master.json).

        cross_chat=True: read master.json, which holds facts from all of the
        user's chats.
        """
        try:
            if not cross_chat and chat_id:
                chat_facts_path = self._facts_path(
                    company_id, user_id, chat_id
                )
                if os.path.exists(chat_facts_path):
                    path = chat_facts_path
                elif (
                    os.environ.get("CS_LEGACY_MASTER_FALLBACK", "0").strip()
                    == "1"
                ):
                    # Opt-in only. Reading the user's master.json for a chat
                    # with no facts yet would return facts from OTHER chats and
                    # break the per-chat isolation this function exists to
                    # provide.
                    path = self._master_path(company_id, user_id)
                    logger.info(
                        f"[JSON] No per-chat facts.json for chat {chat_id} "
                        f"({company_id}/{user_id}), falling back to "
                        "master.json "
                        f"(CS_LEGACY_MASTER_FALLBACK=1)"
                    )
                else:
                    return {}
            else:
                path = self._master_path(company_id, user_id)

            if not os.path.exists(path):
                return {}
            with open(path, "r", encoding="utf-8") as f:
                store = json.load(f)

            result = {}

            # Static facts and expanded list facts
            for k, v in store.get("facts", {}).items():
                if not isinstance(v, dict):
                    result[k] = {"value": v}
                    continue

                val = v.get("value")
                if isinstance(val, list):
                    list_meta = (
                        v.get("item_meta")
                        if isinstance(v.get("item_meta"), dict)
                        else {}
                    )
                    for i, item in enumerate(val):
                        item_str = str(item).strip()
                        if item_str:
                            im = list_meta.get(item_str.lower(), {})
                            entry = {
                                "value": item_str,
                                "confidence": v.get("confidence", 0.9),
                                "set_at": im.get("added_at")
                                or v.get("updated_at", v.get("set_at", "")),
                                "source": v.get("source", ""),
                            }
                            if im.get("session_date"):
                                entry["session_date"] = im["session_date"]
                                entry["valid_from"] = im["session_date"]
                            if im.get("superseded_at"):
                                entry["superseded"] = True
                                entry["superseded_at"] = im["superseded_at"]
                                if im.get("valid_until"):
                                    entry["valid_until"] = im["valid_until"]
                                    entry["note"] = (
                                        "replaced "
                                        f"{_human_date(im['valid_until'])}"
                                    )
                                else:
                                    entry["note"] = "later replaced"
                            result[f"{k}__{i}"] = entry
                else:
                    result[k] = v

            # Dynamic statuses
            now = as_of or datetime.now(timezone.utc)
            for k, s in store.get("statuses", {}).items():
                if not isinstance(s, dict):
                    continue
                if s.get("resolved"):
                    result[k] = {"value": s["value"], "note": "resolved"}
                    if s.get("session_date"):
                        result[k]["session_date"] = s["session_date"]
                    continue

                last_mentioned = s.get(
                    "last_mentioned_at", s.get("started_at", "")
                )
                stale = False
                if last_mentioned:
                    try:
                        lm = datetime.fromisoformat(
                            last_mentioned.replace("Z", "+00:00")
                        )
                        stale = (now - lm).days >= s.get(
                            "stale_after_days", 60
                        )
                    except Exception:
                        pass

                result[k] = {
                    "value": s["value"],
                    "note": (
                        "OUTCOME UNKNOWN — not mentioned recently"
                        if stale
                        else "active"
                    ),
                }
                if s.get("session_date"):
                    result[k]["session_date"] = s["session_date"]

            return result

        except Exception as e:
            logger.error(f"[JSON] load_structured_facts error: {e}")
            return {}

    def _load_store(self, path: str, company_id: str, user_id: str) -> Dict:
        """Load store from *path*. Caller must hold _file_locks[path]."""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                store = json.load(f)
            if "confirmed" in store and "facts" not in store:
                store = self._migrate_old_store(store, company_id, user_id)
            return store
        return self._init_store(company_id, user_id)

    def _init_store(self, company_id: str, user_id: str) -> Dict:
        return {
            "company_id": company_id,
            "user_id": user_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "facts": {},
            "statuses": {},
        }

    def _migrate_old_store(
        self, old: Dict, company_id: str, user_id: str
    ) -> Dict:
        try:
            from features.summarization.generator import STATUS_TYPES
        except ImportError:
            STATUS_TYPES = {
                "health_condition",
                "goal",
                "constraint",
                "status",
                "current_project",
                "current_lawsuit",
                "current_event",
            }

        new = self._init_store(company_id, user_id)
        new["created_at"] = old.get("created_at", new["created_at"])
        for k, v in {
            **old.get("tentative", {}),
            **old.get("confirmed", {}),
        }.items():
            entry = (
                v if isinstance(v, dict) else {"value": v, "confidence": 0.9}
            )
            if k in STATUS_TYPES:
                new["statuses"][k] = {
                    "value": entry.get("value", ""),
                    "confidence": entry.get("confidence", 0.9),
                    "started_at": entry.get("updated_at", new["created_at"]),
                    "last_mentioned_at": entry.get(
                        "updated_at", new["created_at"]
                    ),
                    "resolved": False,
                    "resolved_at": None,
                    "stale_after_days": 60,
                    "source": entry.get("source", ""),
                }
            else:
                new["facts"][k] = {
                    "value": entry.get("value", ""),
                    "confidence": entry.get("confidence", 0.9),
                    "set_at": entry.get("updated_at", new["created_at"]),
                    "source": entry.get("source", ""),
                }
        logger.info("[JSON] Migrated old store to facts/statuses format")
        return new

    def _upsert_status(
        self,
        store: Dict,
        key: str,
        value: str,
        confidence: float,
        now: str,
        source: str,
        stale_days: int,
        session_date: Optional[str] = None,
    ):
        statuses = store["statuses"]
        existing = statuses.get(key, {})
        if value.lower() in {
            "resolved",
            "settled",
            "dismissed",
            "closed",
            "won",
            "lost",
        }:
            if existing:
                existing.update(
                    {"resolved": True, "resolved_at": now, "value": value}
                )
                statuses[key] = existing
            return
        statuses[key] = {
            "value": value,
            "confidence": confidence,
            "started_at": existing.get("started_at", now),
            "last_mentioned_at": now,
            "resolved": False,
            "resolved_at": None,
            "stale_after_days": stale_days,
            "source": source,
        }
        if session_date:
            statuses[key]["session_date"] = session_date

    def _upsert_list(
        self,
        facts: Dict,
        ftype: str,
        fvalue,
        confidence: float,
        now: str,
        source: str,
        session_date: Optional[str] = None,
    ):
        incoming = fvalue if isinstance(fvalue, list) else [fvalue]
        existing = facts.get(ftype, {"value": [], "evidence_count": 0})
        vals = existing.get("value", [])
        if not isinstance(vals, list):
            vals = [vals]

        # item_meta: per-sentence timestamps and supersession status, keyed by
        # the lower-cased sentence. Older stores have none; readers fall back
        # to updated_at.
        meta = existing.get("item_meta")
        if not isinstance(meta, dict):
            meta = {}

        seen = {str(v).lower().strip() for v in vals}
        for item in incoming:
            if isinstance(item, str):
                norm = item.lower().strip()
                if not norm:
                    continue
                if norm not in seen and any(
                    _near_duplicate(item, v)
                    for v in vals
                    if not meta.get(str(v).lower().strip(), {}).get(
                        "superseded_at"
                    )
                ):
                    continue
                if norm not in seen:
                    vals.append(item)
                    seen.add(norm)
                    meta[norm] = {"added_at": now}
                    if session_date:
                        meta[norm]["session_date"] = session_date
                elif meta.get(norm, {}).get("superseded_at"):
                    # The person said it again after it was replaced: it is
                    # current again.
                    meta[norm] = {"added_at": now}
                    if session_date:
                        meta[norm]["session_date"] = session_date

        facts[ftype] = {
            "value": vals,
            "confidence": max(confidence, existing.get("confidence", 0)),
            "evidence_count": existing.get("evidence_count", 0) + 1,
            "updated_at": now,
            "source": source,
            "item_meta": meta,
        }

    def _mark_superseded(
        self,
        facts: Dict,
        replaced,
        new_value,
        now: str,
        session_date: Optional[str] = None,
    ):
        """Mark older sentences as replaced by new_value.

        Nothing is deleted.
        """
        targets = {
            str(r).lower().strip() for r in (replaced or []) if str(r).strip()
        }
        if isinstance(new_value, list):
            new_value = new_value[0] if new_value else ""
        new_norm = str(new_value).lower().strip()
        for entry in facts.values():
            if not isinstance(entry, dict) or not isinstance(
                entry.get("value"), list
            ):
                continue
            meta = entry.get("item_meta")
            if not isinstance(meta, dict):
                meta = entry["item_meta"] = {}
            for item in entry["value"]:
                norm = str(item).lower().strip()
                if norm in targets and norm != new_norm:
                    m = meta.setdefault(norm, {})
                    m["superseded_at"] = now
                    m["superseded_by"] = str(new_value)
                    if session_date:
                        # The day the replacing statement was made: the old
                        # fact was still true (as far as anyone knows) until
                        # about then.
                        m["valid_until"] = session_date

    def _sync_to_custom_db(
        self, facts, company_id, user_id, source_chat_id, now
    ):
        try:
            from features.embeddings import simple_embedding

            for fact in facts:
                ftype = fact.get("type", "")
                fval = fact.get("value", "")
                if not ftype or not fval:
                    continue
                self._custom_db.add_vector(
                    simple_embedding(f"{ftype}: {fval}"),
                    {
                        "id": f"{company_id}_{user_id}_{ftype}",
                        "type": ftype,
                        "value": str(fval),
                        "confidence": fact.get("confidence", 0.9),
                        "volatile": fact.get("volatile", False),
                        "company_id": company_id,
                        "user_id": user_id,
                        "chat_id": source_chat_id,
                        "timestamp": now,
                        "record_type": "fact",
                    },
                )
        except Exception as e:
            logger.error(f"[JSON] Custom DB fact write failed: {e}")

    def _files_dir(self, company_id: str, user_id: str) -> str:
        return os.path.join(self._user_dir(company_id, user_id), "files")

    def save_file(
        self,
        filename: str,
        data: bytes,
        company_id: str = "default",
        user_id: str = "default_user",
        chat_id: str = "",
    ) -> bool:
        try:
            files_dir = self._files_dir(company_id, user_id)
            Path(files_dir).mkdir(parents=True, exist_ok=True)

            safe_name = os.path.basename(filename).replace("..", "").strip()
            if not safe_name:
                return False

            file_path = os.path.join(files_dir, safe_name)
            with open(file_path, "wb") as f:
                f.write(data)

            index_path = os.path.join(files_dir, "index.json")
            with _file_locks[index_path]:
                if os.path.exists(index_path):
                    with open(index_path, "r", encoding="utf-8") as f:
                        index = json.load(f)
                else:
                    index = {"files": []}

                existing = {e["filename"] for e in index["files"]}
                if safe_name not in existing:
                    index["files"].append(
                        {
                            "filename": safe_name,
                            "size_bytes": len(data),
                            "chat_id": chat_id,
                            "stored_at": datetime.now(
                                timezone.utc
                            ).isoformat(),
                        }
                    )
                _atomic_json_write(index_path, index)

            logger.info(f"[JSON] File stored: {safe_name} ({len(data)} bytes)")
            return True
        except Exception as e:
            logger.error(f"[JSON] save_file error: {e}", exc_info=True)
            return False

    def load_file(
        self,
        filename: str,
        company_id: str = "default",
        user_id: str = "default_user",
    ) -> Optional[bytes]:
        try:
            safe_name = os.path.basename(filename).replace("..", "").strip()
            file_path = os.path.join(
                self._files_dir(company_id, user_id), safe_name
            )
            if not os.path.exists(file_path):
                return None
            with open(file_path, "rb") as f:
                return f.read()
        except Exception as e:
            logger.error(f"[JSON] load_file error: {e}")
            return None

    def list_files(
        self, company_id: str = "default", user_id: str = "default_user"
    ) -> list:
        try:
            index_path = os.path.join(
                self._files_dir(company_id, user_id), "index.json"
            )
            if not os.path.exists(index_path):
                return []
            with open(index_path, "r", encoding="utf-8") as f:
                return json.load(f).get("files", [])
        except Exception as e:
            logger.error(f"[JSON] list_files error: {e}")
            return []

    SHRED_IMPORTANCE_THRESHOLD = 8.0
    SHRED_CONFIDENCE_THRESHOLD = 0.8
    SHRED_AGE_DAYS = 365

    def shred_history(
        self, company_id: str = "default", user_id: str = "default_user"
    ) -> dict:
        """Delete low-importance memories older than 365 days.
        High-importance memories (>= 8.0) are never deleted regardless of age.

        Shreds summary.json entries in every chat dir, facts.json entries in
        every chat dir, and master.json facts and statuses.
        """
        deleted = {"summaries": 0, "facts": 0, "statuses": 0, "files": 0}
        now = datetime.now(timezone.utc)
        cutoff = self.SHRED_AGE_DAYS

        user_dir = self._user_dir(company_id, user_id)
        if not os.path.exists(user_dir):
            return deleted

        # Uploaded files are shredded with the same 365-day cutoff, using
        # stored_at in files/index.json.
        try:
            deleted["files"] += self._shred_files(
                company_id, user_id, now, cutoff
            )
        except Exception as e:
            logger.error(f"[SHRED] File shred error: {e}", exc_info=True)

        for entry in os.listdir(user_dir):
            chat_dir = os.path.join(user_dir, entry)
            if not os.path.isdir(chat_dir):
                continue

            summary_path = os.path.join(chat_dir, "summary.json")
            if os.path.exists(summary_path):
                try:
                    with _file_locks[summary_path]:
                        with open(summary_path, "r", encoding="utf-8") as f:
                            store = json.load(f)
                        original_count = len(store.get("summaries", []))
                        kept = []
                        for s in store.get("summaries", []):
                            imp = float(s.get("importance_score", 5.0))
                            if imp >= self.SHRED_IMPORTANCE_THRESHOLD:
                                kept.append(s)
                                continue
                            ts = s.get("timestamp", "")
                            if ts:
                                try:
                                    age = (
                                        now
                                        - datetime.fromisoformat(
                                            ts.replace("Z", "+00:00")
                                        )
                                    ).days
                                    if age < cutoff:
                                        kept.append(s)
                                        continue
                                except Exception:
                                    kept.append(s)
                                    continue
                        shredded = original_count - len(kept)
                        if shredded > 0:
                            store["summaries"] = kept
                            store["total_summaries"] = len(kept)
                            store["last_shredded"] = now.isoformat()
                            _atomic_json_write(summary_path, store)
                            deleted["summaries"] += shredded
                            logger.info(
                                f"[SHRED] {entry}: removed {shredded} "
                                "summaries"
                            )
                except Exception as e:
                    logger.error(f"[SHRED] Summary shred error ({entry}): {e}")

            facts_path = os.path.join(chat_dir, "facts.json")
            if os.path.exists(facts_path):
                try:
                    deleted_in_file = self._shred_facts_file(
                        facts_path, now, cutoff
                    )
                    deleted["facts"] += deleted_in_file["facts"]
                    deleted["statuses"] += deleted_in_file["statuses"]
                except Exception as e:
                    logger.error(
                        f"[SHRED] Per-chat facts shred error ({entry}): {e}"
                    )

        master_path = self._master_path(company_id, user_id)
        if os.path.exists(master_path):
            try:
                deleted_in_file = self._shred_facts_file(
                    master_path, now, cutoff
                )
                deleted["facts"] += deleted_in_file["facts"]
                deleted["statuses"] += deleted_in_file["statuses"]
            except Exception as e:
                logger.error(f"[SHRED] Master shred error: {e}", exc_info=True)

        logger.info(f"[SHRED] Complete for {company_id}/{user_id}: {deleted}")
        return deleted

    def _shred_files(
        self, company_id: str, user_id: str, now: datetime, cutoff_days: int
    ) -> int:
        """Delete uploaded files older than cutoff_days and prune
        files/index.json."""
        files_dir = self._files_dir(company_id, user_id)
        index_path = os.path.join(files_dir, "index.json")
        if not os.path.exists(index_path):
            return 0

        removed = 0
        with _file_locks[index_path]:
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)

            kept = []
            for entry in index.get("files", []):
                try:
                    stored = datetime.fromisoformat(
                        entry.get("stored_at", "").replace("Z", "+00:00")
                    )
                    too_old = (now - stored).days >= cutoff_days
                except Exception:
                    # Unparseable timestamp: keep, never guess-delete.
                    too_old = False
                if not too_old:
                    kept.append(entry)
                    continue
                safe_name = os.path.basename(entry.get("filename", ""))
                if safe_name:
                    try:
                        os.remove(os.path.join(files_dir, safe_name))
                    except FileNotFoundError:
                        pass
                    removed += 1

            if removed:
                index["files"] = kept
                _atomic_json_write(index_path, index)
                logger.info(
                    f"[SHRED] {company_id}/{user_id}: removed {removed} "
                    "uploaded file(s)"
                )
        return removed

    def delete_all_user_data(self, company_id: str, user_id: str) -> None:
        """Hard-delete everything stored for a user, including files/ (used by
        account deletion)."""
        import shutil

        shutil.rmtree(self._user_dir(company_id, user_id), ignore_errors=True)

    def _shred_facts_file(
        self, path: str, now: datetime, cutoff_days: int
    ) -> dict:
        """Shred one facts store file (master.json or per-chat facts.json)."""
        deleted = {"facts": 0, "statuses": 0}
        with _file_locks[path]:
            with open(path, "r", encoding="utf-8") as f:
                store = json.load(f)

            facts_in = store.get("facts", {})
            facts_out = {}
            for k, v in facts_in.items():
                if not isinstance(v, dict):
                    facts_out[k] = v
                    continue
                conf = float(v.get("confidence", 0.9))
                if conf >= self.SHRED_CONFIDENCE_THRESHOLD:
                    facts_out[k] = v
                    continue
                ts = v.get("updated_at") or v.get("set_at", "")
                if ts:
                    try:
                        age = (
                            now
                            - datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        ).days
                        if age < cutoff_days:
                            facts_out[k] = v
                            continue
                    except Exception:
                        facts_out[k] = v
                        continue
            deleted["facts"] += len(facts_in) - len(facts_out)

            statuses_in = store.get("statuses", {})
            statuses_out = {}
            for k, v in statuses_in.items():
                if not isinstance(v, dict):
                    statuses_out[k] = v
                    continue
                if v.get("resolved"):
                    resolved_at = v.get("resolved_at", "")
                    if resolved_at:
                        try:
                            age = (
                                now
                                - datetime.fromisoformat(
                                    resolved_at.replace("Z", "+00:00")
                                )
                            ).days
                            if age >= cutoff_days:
                                continue
                        except Exception:
                            pass
                    statuses_out[k] = v
                    continue
                ts = v.get("last_mentioned_at") or v.get("started_at", "")
                if ts:
                    try:
                        age = (
                            now
                            - datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        ).days
                        if age >= cutoff_days:
                            continue
                    except Exception:
                        pass
                statuses_out[k] = v
            deleted["statuses"] += len(statuses_in) - len(statuses_out)

            if deleted["facts"] > 0 or deleted["statuses"] > 0:
                store["facts"] = facts_out
                store["statuses"] = statuses_out
                store["last_shredded"] = now.isoformat()
                _atomic_json_write(path, store)
                logger.info(
                    f"[SHRED] {os.path.basename(path)}: "
                    f"{deleted['facts']} facts, {deleted['statuses']} "
                    "statuses removed"
                )

        return deleted

    _summary_file = _summary_path
    _master_file = _master_path
    get_summaries = load_summaries
    get_master_data = load_structured_facts


__all__ = ["JSONManager"]
