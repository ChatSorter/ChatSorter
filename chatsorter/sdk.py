"""ChatSorter SDK: one interface for processing messages and searching memory.

Usage:
    from chatsorter import ChatSorter

    sorter = ChatSorter()
    result = sorter.process(
        "my name is john and i live in boston", chat_id="chat_123"
    )

    print(result["facts"])       # extracted facts
    print(result["importance"])  # importance score
    print(result["memories"])    # retrieved memories
"""

from typing import Dict, Any, Optional
import logging

from chatsorter.utils.sanitization import hash_api_key
from chatsorter.features.memory.processor import MemoryProcessor
from chatsorter.features.memory.retrieval import MemoryRetriever
from chatsorter.features.storage.json_manager import JSONManager
from chatsorter.features.storage.vector_db import VectorDB
from chatsorter.features.summarization.generator import (
    extract_structured_facts,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChatSorter:
    """Unified ChatSorter client - one interface for all memory operations."""

    def __init__(
        self,
        data_dir: str = "data",
        api_key: Optional[str] = None,
        company_id: Optional[str] = None,
        user_id: str = "default_user",
        settings: Optional[Dict[str, Any]] = None,
    ):
        """Create a client.

        Args:
            data_dir: Accepted but not used yet. Set the BASE_DIR
                environment variable to choose where chats and vectors are
                stored.
            api_key: Optional key used to derive a company id for
                multi-tenant setups.
            company_id: Optional company id (derived from api_key if not
                given).
            user_id: User id (default: "default_user").
            settings: Optional dict. messages_per_summary sets how many
                messages go into one summary (default: 5).
        """
        self.data_dir = data_dir
        self.api_key = api_key
        self.user_id = user_id
        self.settings = settings or {}

        if api_key and not company_id:
            try:
                company_id = hash_api_key(api_key)[:16]
            except Exception:
                company_id = "default"

        self.company_id = company_id or "default"

        self.json_manager = JSONManager()
        self.vector_db = VectorDB()

        self.processor = MemoryProcessor(self.json_manager, self.vector_db)
        self.retriever = MemoryRetriever(self.json_manager, self.vector_db)

    def process(
        self, message: str, chat_id: str, retrieve_memories: bool = True
    ) -> Dict[str, Any]:
        """Process a user message end-to-end.

        This handles:
        - Importance scoring
        - Fact extraction
        - Memory storage
        - Automatic summarization (every 5 messages)
        - Memory retrieval (optional)

        Args:
            message: User message to process
            chat_id: Unique conversation ID
            retrieve_memories: Whether to search and return relevant memories

        Returns:
            {
                "success": bool,
                "message_count": int,      # total messages so far
                "importance": float,       # 1-10 importance score
                "facts": [
                    {"type": "name", "value": "john", "confidence": 0.95},
                ],
                "memories": [
                    {"summary": "...", "topics": ["..."], "importance": 8.5},
                ],
                "should_summarize": bool,  # triggered a summary?
                "summary": str,            # if summarized
            }
        """
        try:
            processor_result = self.processor.process_message(
                chat_id=chat_id,
                message=message,
                api_key=self.api_key,
                company_id=self.company_id,
                user_id=self.user_id,
                settings=self.settings,
            )

            if not processor_result.get("success"):
                return {
                    "success": False,
                    "error": "Failed to process message",
                    "details": processor_result,
                }

            result = {
                "success": True,
                "message_count": processor_result.get("message_count", 0),
                "importance": processor_result.get("importance_score", 0),
                "should_summarize": processor_result.get(
                    "should_summarize", False
                ),
                "facts": processor_result.get("facts", []),
            }

            if processor_result.get("needs_extraction"):
                facts = processor_result.get("facts", [])
                if not facts:
                    facts = extract_structured_facts(message)
                if facts:
                    self.json_manager.save_structured_facts(
                        facts=facts,
                        company_id=self.company_id,
                        user_id=self.user_id,
                        source_chat_id=chat_id,
                    )
                result["facts"] = facts

            if retrieve_memories:
                memories = self.retriever.search(
                    chat_id=chat_id,
                    query=message,
                    max_results=3,
                    api_key=self.api_key,
                    company_id=self.company_id,
                    user_id=self.user_id,
                )
                result["memories"] = memories.get("memories", [])

            logger.info(
                f"[SDK] Processed: importance={result['importance']}, "
                f"facts={len(result['facts'])}, "
                f"memories={len(result.get('memories', []))}"
            )
            return result

        except Exception as e:
            logger.error(f"[SDK] Error: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    def search(
        self, query: str, chat_id: str, max_results: int = 5
    ) -> Dict[str, Any]:
        """Search chat memories."""
        try:
            return self.retriever.search(
                chat_id=chat_id,
                query=query,
                max_results=max_results,
                api_key=self.api_key,
                company_id=self.company_id,
                user_id=self.user_id,
            )
        except Exception as e:
            logger.error(f"[SDK] Search error: {e}")
            return {"success": False, "error": str(e), "memories": []}

    def get_facts(self, chat_id: str) -> Dict[str, Any]:
        """Get all extracted facts for a chat."""
        try:
            return self.json_manager.load_structured_facts(
                company_id=self.company_id,
                user_id=self.user_id,
                chat_id=chat_id,
            )
        except Exception as e:
            logger.error(f"[SDK] Get facts error: {e}")
            return {}

    def clear_chat(self, chat_id: str) -> Dict[str, Any]:
        """Not working yet: JSONManager has no delete_chat(), so this returns
        success=False."""
        try:
            self.json_manager.delete_chat(
                chat_id=chat_id,
                company_id=self.company_id,
                user_id=self.user_id,
            )
            return {"success": True}
        except Exception as e:
            logger.error(f"[SDK] Clear chat error: {e}")
            return {"success": False, "error": str(e)}
