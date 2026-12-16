"""Agent implementation for AstraRAG AI."""

import json
import logging
import re
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from rag import config
from rag.types import (
    AssistantMessage,
    Messages,
    OptionalChat,
    OptionalEmbed,
    OptionalSearch,
    SearchResult,
)

__all__ = ["Agent"]

logger = logging.getLogger(__name__)
MAX_TOOL_ROUNDS = 5

agent_dir = Path(__file__).parent
system_prompt_txt = agent_dir / "system_prompt.txt"
tools_json = agent_dir / "tools.json"



LIVE_OR_PRIVATE_QUERY_PATTERNS = (
    re.compile(
        r"\b(?:current|latest|live|today|right now)\b.{0,50}\b(?:weather|forecast|stock|share|market|price|exchange rate)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:weather|forecast|stock|share|market price|exchange rate)\b.{0,50}\b(?:current|latest|live|today|right now)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my|personal)\b.{0,50}\b(?:bank|account|credit card)\b.{0,50}\b(?:balance|transactions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bank|account|credit card)\b.{0,30}\b(?:balance|transactions?)\b",
        re.IGNORECASE,
    ),
)


def requires_live_or_private_data(query: str) -> bool:
    """Identify requests requiring live external services or private account access."""
    return any(pattern.search(query) for pattern in LIVE_OR_PRIVATE_QUERY_PATTERNS)


class Agent:
    """Agent coordinating chat completion, retrieval, and grounded answers."""

    system = (
        system_prompt_txt.read_text(encoding="utf-8")
        + """

SOURCE ATTRIBUTION RULES:

1. Answer document questions using retrieved document content.
2. Copy the relevant REFERENCE exactly, including brackets and punctuation.
3. When page metadata is available, cite using: [Source: filename, Page: page number, Chunk ID: id].
4. If page metadata is unavailable, cite using: [Source: filename, Chunk ID: id].
5. Never invent filenames, chunk IDs, page numbers, or quotations.
5. If retrieved content does not answer the question, say that the indexed
   documents do not contain sufficient information.
6. Distinguish document facts from interpretations.
7. Do not present external knowledge as document evidence.
"""
    )
    tools = json.loads(tools_json.read_text(encoding="utf-8"))

    def __init__(
        self,
        model: str,
        _chat: OptionalChat = None,
        _search: OptionalSearch = None,
        _embed: OptionalEmbed = None,
    ) -> None:
        self.model = model
        self.references: set[str] = set()
        self.chat = _chat or config.get_openai_chat()
        self.search = _search or config.get_qdrant()
        self.embed = _embed or config.get_openai_embed()
        self.tool_map = {
            "hybrid_search": self._hybrid_search_pipeline,
            "semantic_search": self._semantic_search_pipeline,
            "keyword_search": self._keyword_search_pipeline,
        }

    async def _hybrid_search_pipeline(
        self,
        query: str,
        keywords: list[str],
        limit: int = 5,
    ) -> str:
        """Perform dense and sparse hybrid retrieval."""
        query_embedding = await self.embed.generate_embedding(text=query)
        results = await self.search.hybrid_search(
            query=query_embedding,
            keywords=keywords,
            limit=limit,
        )
        return self._build_template(results)

    async def _semantic_search_pipeline(
        self,
        query: str,
        limit: int = 5,
    ) -> str:
        """Perform semantic retrieval."""
        query_embedding = await self.embed.generate_embedding(text=query)
        results = await self.search.semantic_search(
            query=query_embedding,
            limit=limit,
        )
        return self._build_template(results)

    async def _keyword_search_pipeline(
        self,
        keywords: list[str],
        limit: int = 5,
    ) -> str:
        """Perform keyword retrieval."""
        results = await self.search.keyword_search(
            keywords=keywords,
            limit=limit,
        )
        return self._build_template(results)

    def _build_template(self, results: list[SearchResult]) -> str:
        """Format retrieved chunks with source metadata."""
        if not results:
            return "NO_RELEVANT_DOCUMENT_CONTENT_FOUND"

        formatted_results = []
        for index, result in enumerate(results, start=1):
            data = result.get("data", {})
            content = data.get("content", "")
            if not content:
                continue

            source = data.get("source", "Unknown source")
            chunk_id = data.get("chunk_id", "Unknown chunk ID")
            score = result.get("score", "Unavailable")
            pages = ", ".join(map(str, data.get("pages", [])))
            suffix = f", Page: {pages}" if pages else ""
            reference = f"[Source: {source}{suffix}, Chunk ID: {chunk_id}]"
            if data.get("source") and data.get("chunk_id") and "]" not in str(source):
                self.references.add(reference)
            formatted_results.append(
                f"<DOCUMENT_CHUNK number='{index}'>\n"
                f"<REFERENCE>{reference}</REFERENCE>\n"
                f"<SOURCE>{source}</SOURCE>\n"
                f"<CHUNK_ID>{chunk_id}</CHUNK_ID>\n"
                f"<PAGES>{', '.join(str(page) for page in data.get('pages', [])) or 'Unavailable'}</PAGES>\n"
                f"<RETRIEVAL_SCORE>{score}</RETRIEVAL_SCORE>\n"
                f"<CONTENT>\n{content}\n</CONTENT>\n"
                f"</DOCUMENT_CHUNK>"
            )

        if not formatted_results:
            return "NO_RELEVANT_DOCUMENT_CONTENT_FOUND"
        return "\n\n".join(formatted_results)

    async def execute(
        self,
        tool_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        """Execute a registered retrieval tool."""
        if tool_name not in self.tool_map:
            raise ValueError(f"Unknown retrieval tool: {tool_name}")
        return await self.tool_map[tool_name](*args, **kwargs)

    async def generate(
        self,
        messages: Messages,
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        """Generate an answer, executing at most MAX_TOOL_ROUNDS tool cycles."""
        self.references.clear()
        latest_user_message = next(
            (message for message in reversed(messages) if message.get("role") == "user"),
            None,
        )
        user_query = str(latest_user_message.get("content", "")) if latest_user_message else ""
        if requires_live_or_private_data(user_query):
            yield (
                "I can't access live information or private account systems, and "
                "the indexed documents do not contain sufficient information "
                "to answer this request."
            )
            return

        for round_number in range(MAX_TOOL_ROUNDS):
            assistant_message: AssistantMessage = {
                "role": "assistant",
                "content": "",
            }
            tool_messages: list[dict[str, Any]] = []

            async for chunk in self.chat.generate_stream(
                messages,
                model=self.model,
                tools=self.tools,
                **kwargs,
            ):
                if content := chunk.get("content"):
                    assistant_message["content"] += content
                    yield content

                tool_calls = chunk.get("tools")
                if not tool_calls:
                    continue

                assistant_message["tool_calls"] = tool_calls
                for tool in tool_calls:
                    tool_id = tool.get("id")
                    function = tool.get("function") or {}
                    tool_name = function.get("name")
                    raw_arguments = function.get("arguments", "{}")

                    if not tool_id or not tool_name:
                        raise ValueError("The model returned an incomplete tool call.")

                    try:
                        arguments = (
                            json.loads(raw_arguments)
                            if isinstance(raw_arguments, str)
                            else raw_arguments
                        )
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"The model returned invalid JSON for tool {tool_name}."
                        ) from exc

                    if not isinstance(arguments, dict):
                        raise ValueError(
                            f"Arguments for tool {tool_name} must be a JSON object."
                        )

                    result = await self.execute(tool_name=tool_name, **arguments)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_id,
                            "content": result,
                        }
                    )

            if "tool_calls" not in assistant_message:
                return

            messages.append(assistant_message)
            messages.extend(tool_messages)
            logger.debug(
                "Completed retrieval tool cycle %s with %s tool result(s).",
                round_number + 1,
                len(tool_messages),
            )

        # Do not fail the HTTP/SSE response when a model keeps requesting
        # retrieval. Ask for one final answer with tools explicitly disabled,
        # using the evidence already collected in the conversation.
        logger.warning(
            "Reached the maximum of %s retrieval rounds; requesting a final "
            "grounded response without tools.",
            MAX_TOOL_ROUNDS,
        )
        messages.append(
            {
                "role": "system",
                "content": (
                    "Retrieval is complete. Do not request or call any more "
                    "tools. Answer the user's original question now using only "
                    "the retrieved document evidence in the conversation. "
                    "Cite the available source filenames and chunk IDs. If the "
                    "evidence is insufficient, say so clearly."
                ),
            }
        )

        final_content = False
        async for chunk in self.chat.generate_stream(
            messages,
            model=self.model,
            tools=[],
            tool_choice="none",
            **kwargs,
        ):
            if content := chunk.get("content"):
                final_content = True
                yield content

        if not final_content:
            logger.error("The model returned no final answer after retrieval.")
            yield (
                "I retrieved document passages, but couldn't produce a final "
                "answer. Please try a more focused question."
            )
