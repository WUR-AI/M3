"""Session entry conversion for the single-agent loop.

A session file is append-only JSONL. The first line is a header. Later lines
form one parent chain. Model context is rebuilt from ``message`` entries on
that chain.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

SESSION_VERSION = 1


def slugify(name: str) -> str:
    """Make a context name safe to use as a directory name."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return (slug or "context")[:80]


def message_text(content: Any) -> str:
    """Flatten model content blocks to the text stored in a session entry."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def json_ready(value: Any) -> Any:
    """Return a JSON-serializable copy, stringifying values JSON cannot encode."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def to_langchain_messages(entries: list[dict[str, Any]]) -> list[Any]:
    """Rebuild model messages from the active branch.

    Header and metadata entries stay in the file and are not sent again.
    The assistant message that contains the metadata JSON is a normal message.
    """
    messages: list[Any] = []
    for entry in entries:
        if entry.get("type") != "message":
            continue
        message = entry["message"]
        role = message["role"]
        content = message.get("content") or ""
        if role == "system":
            messages.append(SystemMessage(content=content))
        elif role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            tool_calls = [
                {
                    "name": call["name"],
                    "args": call.get("args") or {},
                    "id": call["id"],
                    "type": "tool_call",
                }
                for call in message.get("toolCalls") or []
            ]
            if tool_calls:
                messages.append(AIMessage(content=content, tool_calls=tool_calls))
            else:
                messages.append(AIMessage(content=content))
        elif role == "toolResult":
            messages.append(
                ToolMessage(content=content, tool_call_id=message["toolCallId"])
            )
        else:
            raise ValueError(f"Unknown session message role '{role}'")
    return messages
