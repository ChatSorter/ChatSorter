"""Memory retrieval: embeds the query and ranks stored summaries and facts
together.

If the query cannot be embedded, search fails with error_code
"embedding_unavailable". If some memories cannot be embedded they are skipped
and the response carries degraded=true and embedding_failures=N.

Above CS_MAX_EMBED candidate memories (default 1500) a keyword pre-filter
narrows the pool and the response says so (prefiltered=true). Age and decay are
measured from the newest memory in the chat, using session_date when the caller
supplies one, so results do not depend on the wall clock.

search(cross_chat=False) reads facts from this chat only; cross_chat=True reads
the shared master.json profile.
"""

import os
import re
import logging
import threading
import concurrent.futures
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone

from chatsorter.features.embeddings import cosine_similarity
from chatsorter.features.embeddings.cache import get_embedding_checked
from chatsorter.utils.sanitization import hash_api_key
from chatsorter.config import DEFAULT_MAX_MEMORIES

logger = logging.getLogger(__name__)

MIN_SIMILARITY_THRESHOLD = 0.0

# Parallel gather timeout: if either index has not answered within this many
# seconds, return whatever finished.
PARALLEL_GATHER_TIMEOUT_S = 2.0

# Embedding budget per search. Above this many candidate memories the keyword
# pre-filter kicks in (and the response says so). Env-tunable for benchmarks.
MAX_EMBED = int(os.environ.get("CS_MAX_EMBED", "1500"))
# Parallel embedding calls to Ollama when many memories are not cached yet
# (the first search over a freshly ingested conversation).
EMBED_WORKERS = int(os.environ.get("CS_EMBED_WORKERS", "4"))
# Stop trying after this many failed memory embeddings in one search: Ollama is
# down or overloaded, and waiting out every remaining timeout helps nobody.
EMBED_FAIL_LIMIT = 3

# Per-day decay for memories flagged decayable (same rate as
# features/scoring/decay.py).
DECAY_RATE = 0.90

_STOP_WORDS = frozenset(
    "the and for are was were what when where which who whom whose why how "
    "did does "
    "has have had that this with from about into your you their they them his "
    "her "
    "she him its our out can could would should will not but all any "
    "some".split()
)


def _freshness_label(age_days: float) -> str:
    if age_days < 7:
        return "fresh"
    elif age_days < 30:
        return "aging"
    elif age_days < 90:
        return "stale"
    else:
        return "archived"


def _retrieval_note(
    original_score: float,
    decayed_score: float,
    age_days: float,
    decayable: bool,
) -> str:
    if not decayable:
        return "Confirmed fact — never decays, always prioritized"
    if age_days < 1:
        return "Very recent — full importance retained"
    dropped = round(original_score - decayed_score, 2)
    if dropped < 0.1:
        return (
            f"Score unchanged — {round(age_days)} days old but decay minimal"
        )
    return (
        f"Score reduced {original_score:.1f} → {decayed_score:.1f} "
        f"due to age ({round(age_days)} days)"
    )


def _parse_dt(value) -> Optional[datetime]:
    """ISO timestamp or YYYY-MM-DD → timezone-aware UTC datetime, else None."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip().replace("Z", "+00:00")
    for candidate in (text, text[:10]):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


_EVENT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+(\d{4})\b"
)
_MONTH_INDEX = {
    m: i + 1
    for i, m in enumerate(
        "January February March April May June July August September October "
        "November December".split()
    )
}


def _event_timing_note(text: str, session_date, as_of: datetime) -> str:
    """For an event the person mentioned BEFORE it happened: 'upcoming',
    'today' or 'date has passed', judged against as_of. Computed when the fact
    is read, so nothing stored goes stale. Events stated after they happened
    get no label. Whether the event really took place is not known, which is
    why the wording is 'date has passed' and not 'completed'.
    """
    said = _parse_dt(session_date)
    found = _EVENT_DATE_RE.findall(text or "")
    if not said or not found:
        return ""
    d, mon, y = found[-1]
    try:
        event = datetime(
            int(y), _MONTH_INDEX[mon], int(d), tzinfo=timezone.utc
        )
    except ValueError:
        return ""
    if event.date() <= said.date():
        return ""
    if event.date() > as_of.date():
        return "upcoming"
    if event.date() == as_of.date():
        return "today"
    return "date has passed"


def _fact_base_key(key: str) -> str:
    """'Melanie_profile_fact__3' → 'Melanie_profile_fact' (drop the internal
    list index)."""
    return key.split("__")[0]


def _fact_type_of(key: str) -> str:
    """'Melanie_profile_fact__3' -> 'profile_fact'; falls back to the base
    key."""
    base = _fact_base_key(key)
    try:
        from chatsorter.features.summarization.generator import FACT_TYPES

        for t in sorted(FACT_TYPES, key=len, reverse=True):
            if base == t or base.endswith("_" + t):
                return t
    except Exception:
        pass
    return base


def _fact_importance(ftype: str, fact_data: Dict) -> float:
    # A replaced fact keeps its normal importance: it was true when it was
    # said, and its "replaced <date>" note tells the reader the rest.
    note = fact_data.get("note", "")
    if note in ("resolved",):
        return 3.0
    if fact_data.get("stale"):
        return 4.0

    volatile_types = {
        "health_condition",
        "goal",
        "constraint",
        "status",
        "current_project",
        "current_lawsuit",
        "current_event",
    }
    list_types = {
        "allergy",
        "hobby",
        "pet",
        "preference",
        "tool_usage",
        "learning",
    }

    if ftype in volatile_types:
        base = 5.5
    elif ftype in list_types:
        base = 6.0
    else:
        base = 6.5

    confidence = float(fact_data.get("confidence", 0.9))
    return base * confidence


class MemoryRetriever:

    def __init__(self, json_manager, vector_db=None):
        self.json_manager = json_manager
        self.vector_db = vector_db

    def _load_summaries(
        self, chat_id: str, company_id: str, user_id: str
    ) -> List[Dict]:
        try:
            return self.json_manager.load_summaries(
                chat_id, company_id, user_id
            )
        except Exception as e:
            logger.error(f"[RETRIEVAL] Error loading summaries: {e}")
            return []

    def _load_master(self, company_id: str, user_id: str) -> List[Dict]:
        try:
            return self.json_manager.load_master(company_id, user_id)
        except Exception as e:
            logger.error(f"[RETRIEVAL] Error loading master: {e}")
            return []

    # Not called by search(): scoring embeds the stored text directly.
    # Kept for the optional FAISS path.
    def _parallel_vector_search(
        self,
        chat_id: str,
        query_embedding: List[float],
        k: int,
        company_id: str,
    ) -> Dict[str, List[Dict]]:
        results = {"summaries": [], "facts": []}

        if not self.vector_db:
            return results

        def _query_summaries():
            try:
                return self.vector_db.search(
                    chat_id=f"{chat_id}__summaries",
                    query_embedding=query_embedding,
                    k=k,
                    company_id=company_id,
                )
            except Exception as e:
                logger.debug(f"[RETRIEVAL] Summary vector query failed: {e}")
                return []

        def _query_facts():
            try:
                return self.vector_db.search(
                    chat_id=f"{chat_id}__facts",
                    query_embedding=query_embedding,
                    k=k,
                    company_id=company_id,
                )
            except Exception as e:
                logger.debug(f"[RETRIEVAL] Fact vector query failed: {e}")
                return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_s = pool.submit(_query_summaries)
            fut_f = pool.submit(_query_facts)
            done, _ = concurrent.futures.wait(
                [fut_s, fut_f], timeout=PARALLEL_GATHER_TIMEOUT_S
            )
            if fut_s in done:
                results["summaries"] = fut_s.result() or []
            if fut_f in done:
                results["facts"] = fut_f.result() or []

        return results

    @staticmethod
    def _embed_many(
        texts: List[str],
    ) -> Tuple[Dict[str, Optional[List[float]]], int]:
        """Embed every text (cache hits are free). Returns ({text: vector or
        None}, failures). A text that could not be embedded maps to None; after
        EMBED_FAIL_LIMIT failures the remaining uncached texts are not
        attempted (Ollama is down — don't wait out each timeout).
        """
        unique = list(dict.fromkeys(texts))
        state = {"fails": 0}
        lock = threading.Lock()

        def work(text: str):
            if state["fails"] >= EMBED_FAIL_LIMIT:
                return text, None
            vec, ok = get_embedding_checked(text)
            if not ok:
                with lock:
                    state["fails"] += 1
                return text, None
            return text, vec

        out: Dict[str, Optional[List[float]]] = {}
        if EMBED_WORKERS > 1 and len(unique) > 8:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=EMBED_WORKERS
            ) as pool:
                for text, vec in pool.map(work, unique):
                    out[text] = vec
        else:
            for text in unique:
                t, vec = work(text)
                out[t] = vec
        failures = sum(1 for v in out.values() if v is None)
        return out, failures

    def search(
        self,
        chat_id: str,
        query: str,
        max_results: int = None,
        importance_threshold: float = 3.0,
        api_key: Optional[str] = None,
        company_id: Optional[str] = None,
        user_id: Optional[str] = None,
        # cross_chat=False (default): facts come from this chat only.
        # cross_chat=True: facts come from master.json, the cross-chat profile.
        cross_chat: bool = False,
        # "Today" for date-based labels (an event whose date has passed, a
        # status not mentioned for 60 days). Defaults to the real date. A
        # replay of old conversations passes the date of the last message so
        # the labels make sense.
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            as_dt = _parse_dt(as_of) or datetime.now(timezone.utc)
            if not company_id and api_key:
                company_id = hash_api_key(api_key)[:16]
            company_id = company_id or "default"
            user_id = user_id or "default_user"

            if max_results is None:
                max_results = DEFAULT_MAX_MEMORIES

            memories = []

            # Layer 2: narrative summaries (always chat-scoped)
            summaries = self._load_summaries(chat_id, company_id, user_id)
            for s in summaries:
                text = s.get("summary") or s.get("content") or ""
                if text:
                    memories.append(
                        {
                            "id": s.get("summary_id", ""),
                            "text": text,
                            "padded_block": s.get("padded_block", ""),
                            "block_size": s.get("block_size", 1024),
                            "importance_score": s.get("importance_score", 5.0),
                            "timestamp": s.get(
                                "timestamp",
                                datetime.now(timezone.utc).isoformat(),
                            ),
                            "session_date": s.get("session_date"),
                            "message_range": s.get("message_range"),
                            "topics": s.get("topics"),
                            "source": "summary",
                            "decayable": s.get("decayable", True),
                            "lossless": s.get("lossless", {}),
                        }
                    )

            # Layer 3: structured facts
            if cross_chat:
                structured = self.json_manager.load_structured_facts(
                    company_id, user_id, as_of=as_dt
                )
            else:
                structured = self.json_manager.load_structured_facts(
                    company_id, user_id, chat_id=chat_id, as_of=as_dt
                )

            if structured:
                for fkey, fact_data in structured.items():
                    # fkey looks like "Melanie_profile_fact__3": the "__3" is
                    # only the position inside the stored list and must not
                    # leak into the text.
                    base_key = _fact_base_key(fkey)
                    fact_type = _fact_type_of(fkey)
                    val = fact_data.get("value", "")
                    label = base_key.replace("_", " ")
                    note = fact_data.get("note", "")
                    timestamp = fact_data.get(
                        "set_at",
                        fact_data.get(
                            "updated_at",
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                    base_importance = _fact_importance(fact_type, fact_data)
                    extra = {
                        "session_date": fact_data.get("session_date"),
                        "fact_type": fact_type,
                    }

                    if fact_type == "event_date" and isinstance(val, str):
                        timing = _event_timing_note(
                            val, fact_data.get("session_date"), as_dt
                        )
                        if timing:
                            note = f"{note}; {timing}" if note else timing

                    if isinstance(val, list):
                        for i, item in enumerate(val):
                            item_str = str(item).strip()
                            if not item_str:
                                continue
                            text = f"{label}: {item_str}"
                            if note:
                                text += f" ({note})"
                            memories.append(
                                {
                                    "id": f"fact_{fkey}__{i}",
                                    "text": text,
                                    "importance_score": base_importance,
                                    "timestamp": timestamp,
                                    "source": "structured",
                                    "decayable": False,
                                    "superseded": bool(
                                        fact_data.get("superseded")
                                    ),
                                    "lossless": fact_data.get("lossless", {}),
                                    **extra,
                                }
                            )
                    else:
                        val_str = str(val).strip()
                        if not val_str:
                            continue
                        text = f"{label}: {val_str}"
                        if note:
                            text += f" ({note})"
                        memories.append(
                            {
                                "id": f"fact_{fkey}",
                                "text": text,
                                "importance_score": base_importance,
                                "timestamp": timestamp,
                                "source": "structured",
                                "decayable": False,
                                "superseded": bool(
                                    fact_data.get("superseded")
                                ),
                                "lossless": fact_data.get("lossless", {}),
                                **extra,
                            }
                        )

            # Legacy master summaries (cross-chat only)
            # Only load legacy master summaries when cross_chat=True; otherwise
            # these would pull narrative data from unrelated chats.
            if cross_chat:
                existing_ids = {m["id"] for m in memories}
                existing_texts = {m["text"].lower()[:80] for m in memories}
                for m in self._load_master(company_id, user_id):
                    text = m.get("summary") or m.get("content") or ""
                    mem_id = m.get("memory_id", "")
                    if not text or mem_id in existing_ids:
                        continue
                    if text.lower()[:80] in existing_texts:
                        continue
                    memories.append(
                        {
                            "id": mem_id,
                            "text": text,
                            "importance_score": m.get("importance_score", 8.0),
                            "timestamp": m.get(
                                "timestamp",
                                datetime.now(timezone.utc).isoformat(),
                            ),
                            "source": "master",
                            "decayable": True,
                        }
                    )

            if not memories:
                return self._empty_result(query, company_id)

            pool_size = len(memories)
            logger.info(
                f"[RETRIEVAL] Pool: {pool_size} memories for "
                f"{company_id}/{user_id} "
                f"({'cross-chat' if cross_chat else f'scoped:{chat_id}'})"
            )

            memories = [
                m
                for m in memories
                if m["importance_score"] >= importance_threshold
            ]

            # Keyword pre-filter, only when the pool is too big to embed
            prefiltered = False
            q_tokens = {
                t
                for t in re.split(r"\W+", query.lower())
                if len(t) > 2 and t not in _STOP_WORDS
            }

            def _kw_score(m):
                tl = m["text"].lower()
                return sum(1 for t in q_tokens if t in tl)

            if len(memories) > MAX_EMBED:
                prefiltered = True
                facts_budget = int(MAX_EMBED * 0.6)
                summ_budget = MAX_EMBED - facts_budget
                facts_pool = sorted(
                    [m for m in memories if m.get("source") == "structured"],
                    key=_kw_score,
                    reverse=True,
                )
                summary_pool = sorted(
                    [m for m in memories if m.get("source") != "structured"],
                    key=_kw_score,
                    reverse=True,
                )
                memories = (
                    facts_pool[:facts_budget] + summary_pool[:summ_budget]
                )
                logger.warning(
                    f"[RETRIEVAL] Pool of {pool_size} exceeds "
                    f"CS_MAX_EMBED={MAX_EMBED}: keyword "
                    f"filter kept {len(memories)} (recall may be capped; "
                    "raise CS_MAX_EMBED)"
                )

            # Query embedding: must be real
            query_embedding, query_ok = get_embedding_checked(query)
            if not query_ok:
                logger.error(
                    "[RETRIEVAL] Query could not be embedded (Ollama "
                    "unavailable) — "
                    "failing the search instead of returning unranked memories"
                )
                return {
                    "success": False,
                    "error": "Embedding service unavailable — please retry",
                    "error_code": "embedding_unavailable",
                    "degraded": True,
                    "memories": [],
                    "total_found": 0,
                    "returned": 0,
                    "query": query,
                    "company_id": company_id,
                }

            # Embed every candidate (cached after the first search)
            vectors, embedding_failures = self._embed_many(
                [m["text"] for m in memories]
            )
            if embedding_failures:
                logger.error(
                    f"[RETRIEVAL] {embedding_failures} of {len(memories)} "
                    "memories could "
                    "not be embedded — they are skipped; response marked "
                    "degraded"
                )

            # Reference time for age/recency Measured from the NEWEST memory of
            # this chat, using the caller's session_date when there is one, so
            # results do not depend on when the question is asked (and old
            # conversation dates behave like new ones).
            for mem in memories:
                mem["_eff_dt"] = _parse_dt(
                    mem.get("session_date")
                ) or _parse_dt(mem.get("timestamp"))
            known = [m["_eff_dt"] for m in memories if m["_eff_dt"]]
            ref_now = max(known) if known else datetime.now(timezone.utc)

            scored = []
            for mem in memories:
                mem_embedding = vectors.get(mem["text"])
                if mem_embedding is None:
                    continue
                original_score = mem["importance_score"]
                similarity = cosine_similarity(query_embedding, mem_embedding)

                eff = mem["_eff_dt"]
                age_days = (
                    max(0.0, (ref_now - eff).total_seconds() / 86400.0)
                    if eff
                    else 0.0
                )
                decayable = mem.get("decayable", True)

                decayed_score = (
                    original_score
                    if not decayable
                    else original_score * (DECAY_RATE**age_days)
                )

                composite = (
                    similarity
                    + (
                        decayed_score / 100.0
                        if not decayable
                        else decayed_score / 500.0
                    )
                    + ((1.0 / (age_days + 1)) / 10000.0)
                )

                # A fact the person later replaced stays retrievable (for "what
                # did I like before?") but ranks below the current one.
                scored.append(
                    {
                        "memory": mem,
                        "score": composite,
                        "similarity": similarity,
                        "age_days": age_days,
                        "original_score": original_score,
                        "decayed_score": decayed_score,
                        "decayable": decayable,
                    }
                )

            # Highest score first; ties broken by id so two runs order
            # identically.
            scored.sort(
                key=lambda x: (-x["score"], str(x["memory"].get("id", "")))
            )

            results = []
            for item in scored[:max_results]:
                mem = item["memory"]
                age_days = item["age_days"]
                original = item["original_score"]
                decayed = item["decayed_score"]
                decayable = item["decayable"]

                text = mem["text"]

                entry = {
                    "id": mem["id"],
                    "summary": text,
                    "source": mem["source"],
                    "importance_score": round(original, 2),
                    "decayed_score": round(decayed, 2),
                    "composite_score": round(item["score"], 3),
                    "similarity": round(item["similarity"], 3),
                    "age_days": round(age_days, 1),
                    "freshness": _freshness_label(age_days),
                    "retrieval_note": _retrieval_note(
                        original, decayed, age_days, decayable
                    ),
                    "timestamp": mem["timestamp"],
                }

                if mem.get("session_date"):
                    entry["session_date"] = mem["session_date"]
                if mem.get("fact_type"):
                    entry["fact_type"] = mem["fact_type"]
                if mem.get("message_range"):
                    entry["message_range"] = mem["message_range"]
                if mem.get("topics"):
                    entry["topics"] = mem["topics"]

                if mem.get("superseded"):
                    entry["status"] = "superseded"
                    entry["retrieval_note"] = (
                        "True when said; the person later replaced it with a "
                        "newer statement"
                    )

                if mem.get("padded_block"):
                    entry["padded_block"] = mem["padded_block"]
                    entry["block_size"] = mem.get("block_size", 1024)

                if mem.get("lossless"):
                    entry["lossless"] = mem["lossless"]

                results.append(entry)

            logger.info(
                f"[RETRIEVAL] Returning {len(results)}/{len(scored)} "
                f"for {company_id}/{user_id}/{chat_id}"
            )

            return {
                "success": True,
                "memories": results,
                "total_found": len(scored),
                "returned": len(results),
                "pool_size": pool_size,
                "considered": len(memories),
                "prefiltered": prefiltered,
                "degraded": embedding_failures > 0,
                "embedding_failures": embedding_failures,
                "query": query,
                "company_id": company_id,
            }

        except Exception as e:
            logger.error(f"[RETRIEVAL] Search error: {e}", exc_info=True)
            return {
                "success": False,
                "error": "Search failed",
                "error_code": "search_failed",
                "memories": [],
                "total_found": 0,
                "returned": 0,
            }

    def add_memory_to_vector_db(
        self, chat_id, content, embedding, metadata, company_id="default"
    ):
        if self.vector_db:
            self.vector_db.add_memory(
                chat_id, content, embedding, metadata, company_id
            )

    def retrieve_context(
        self,
        chat_id,
        query,
        max_memories=None,
        importance_threshold=None,
        api_key=None,
        company_id=None,
        user_id=None,
        cross_chat=False,
    ) -> List[Dict]:
        return self.search(
            chat_id=chat_id,
            query=query,
            max_results=max_memories,
            importance_threshold=(
                importance_threshold
                if importance_threshold is not None
                else 3.0
            ),
            api_key=api_key,
            company_id=company_id,
            user_id=user_id,
            cross_chat=cross_chat,
        ).get("memories", [])

    def search_memories(
        self,
        query,
        chat_id,
        company_id,
        limit=5,
        user_id=None,
        cross_chat=False,
    ):
        return self.retrieve_context(
            chat_id=chat_id,
            query=query,
            max_memories=limit,
            company_id=company_id,
            user_id=user_id,
            cross_chat=cross_chat,
        )

    @staticmethod
    def _empty_result(query: str, company_id: str) -> Dict:
        return {
            "success": True,
            "memories": [],
            "total_found": 0,
            "returned": 0,
            "pool_size": 0,
            "considered": 0,
            "prefiltered": False,
            "degraded": False,
            "embedding_failures": 0,
            "query": query,
            "company_id": company_id,
        }


__all__ = ["MemoryRetriever"]
