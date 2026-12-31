from typing import Dict, Any, List, Optional
from chatsorter.features.embeddings import simple_embedding, cosine_similarity


def calculate_text_similarity(text1: str, text2: str) -> float:
    if not text1 or not text2:
        return 0.0

    emb1 = simple_embedding(text1)
    emb2 = simple_embedding(text2)

    return cosine_similarity(emb1, emb2)


def calculate_summary_delta(
    current_messages: List[Dict], previous_summary: Optional[str]
) -> Dict[str, Any]:
    current_text = " ".join([m.get("message", "") for m in current_messages])

    if not previous_summary:
        return {
            "is_delta": False,
            "changed_content": current_text,
            "similarity_to_previous": 0.0,
            "topic_shift": False,
        }

    similarity = calculate_text_similarity(current_text, previous_summary)
    is_continuation = similarity > 0.7
    topic_shift = similarity < 0.3

    return {
        "is_delta": is_continuation,
        "changed_content": (
            current_text
            if not is_continuation
            else f"[Continuation] {current_text}"
        ),
        "similarity_to_previous": round(similarity, 3),
        "topic_shift": topic_shift,
    }


def detect_topic_shift(
    current_text: str, previous_summary: Optional[str], threshold: float = 0.3
) -> bool:
    if not previous_summary:
        return False

    similarity = calculate_text_similarity(current_text, previous_summary)
    return similarity < threshold


def should_create_delta(
    similarity: float, delta_threshold: float = 0.6
) -> bool:
    return similarity >= delta_threshold


def merge_summaries(summaries: List[str], max_length: int = 200) -> str:
    if not summaries:
        return ""

    if len(summaries) == 1:
        return summaries[0]

    all_topics = set()
    all_entities = []

    for summary in summaries:
        if "discussed" in summary:
            after_discussed = (
                summary.split("discussed")[1].split(",")[0].strip()
            )
            all_topics.add(after_discussed)

        if "mentioned" in summary:
            after_mentioned = (
                summary.split("mentioned")[1].split(",")[0].strip()
            )
            all_entities.append(after_mentioned)

    parts = []

    if all_topics:
        topics_text = ", ".join(sorted(all_topics))
        parts.append(f"discussed {topics_text}")

    if all_entities:
        unique_entities = []
        seen = set()
        for e in all_entities:
            if e not in seen:
                seen.add(e)
                unique_entities.append(e)

        entities_text = ", ".join(unique_entities[:3])
        parts.append(f"mentioned {entities_text}")

    merged = "User " + ", ".join(parts) if parts else "User had conversation"

    if len(merged) > max_length:
        merged = merged[: max_length - 3] + "..."

    return merged


def get_summary_diff(old_summary: str, new_summary: str) -> Dict[str, Any]:
    similarity = calculate_text_similarity(old_summary, new_summary)

    old_parts = set(old_summary.split(", "))
    new_parts = set(new_summary.split(", "))

    added = new_parts - old_parts
    removed = old_parts - new_parts

    return {
        "similarity": round(similarity, 3),
        "is_similar": similarity > 0.6,
        "added_content": ", ".join(added) if added else None,
        "removed_content": ", ".join(removed) if removed else None,
        "has_changes": len(added) > 0 or len(removed) > 0,
    }


def compress_summaries(
    summaries: List[Dict[str, Any]], target_count: int = 5
) -> List[Dict[str, Any]]:
    if len(summaries) <= target_count:
        return summaries

    sorted_summaries = sorted(
        summaries, key=lambda x: x.get("importance_score", 0), reverse=True
    )

    return sorted_summaries[:target_count]
