"""One async tool loop over a session file.

Model calls use ``ainvoke``. Dataset tools stay synchronous; ``ainvoke`` on a
LangChain tool runs that body on a worker thread. Debate and topology are not
used here.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from src.config import (
    LLM_PROVIDER,
    PLAYER_MAX_TOOL_ITERATIONS,
    create_llm,
    get_model_name,
)
from src.context import create_context
from src.core.tool_trace import tool_result_is_error
from src.orchestrator.utils import apply_verified_coverage
from src.session.format import json_ready, message_text, to_langchain_messages
from src.session.manager import SessionManager
from src.standards import get_schema_for_standard, load_metadata_standard
from src.tools.context_tools import (
    get_tools_for_context_type,
    register_context,
    unregister_context,
)

MAX_TURNS = PLAYER_MAX_TOOL_ITERATIONS * 2

SYSTEM_PREAMBLE = (
    "Find all metadata defined by the metadata standard. "
    "Use the tools to inspect the registered dataset. "
    "The execution environment fills context_key when you omit it. "
    "Do not invent coordinates or dates from place names or sample values. "
    "When the tool results are enough, stop calling tools."
)

RETURN_METADATA = "Return the required metadata from the tool results."
STOP_CALLING_TOOLS = (
    "Stop calling tools. Return the required metadata from the tool results."
)


class SessionError(Exception):
    """The session loop stopped before it could write metadata."""

    def __init__(self, message: str, path: Path | None = None) -> None:
        super().__init__(message)
        self.path = path


@dataclass
class SessionResult:
    """Path of the session file and the latest validated metadata payload."""

    path: Path
    metadata: dict[str, Any]
    metadata_standard: str


def _llm_model_name(llm: Any, fallback: str) -> str:
    model = getattr(llm, "model_name", None) or getattr(llm, "model", None)
    return str(model or fallback)


def _system_prompt(
    standard_name: str,
    standard_text: str,
    context_key: str,
    context_type: str,
    resources: list[str],
) -> str:
    resource_list = ", ".join(resources) if resources else "(none)"
    return (
        f"{SYSTEM_PREAMBLE}\n\n"
        f"Metadata standard: {standard_name}\n"
        f"{standard_text}\n\n"
        f"context_key: {context_key}\n"
        f"Context type: {context_type}\n"
        f"Resources: {resource_list}"
    )


def _user_prompt(standard_name: str) -> str:
    return (
        f"Produce {standard_name} metadata for this dataset from the tool results."
    )


def _tool_call_parts(call: dict[str, Any], turn: int, index: int) -> tuple[str, dict, str]:
    name = call.get("name")
    if not name and isinstance(call.get("function"), dict):
        name = call["function"].get("name")
    raw = call.get("args")
    if raw is None and isinstance(call.get("function"), dict):
        raw = call["function"].get("arguments")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    args = dict(raw) if isinstance(raw, dict) else {}
    call_id = str(call.get("id") or f"turn{turn}_{index}")
    return str(name or ""), args, call_id


def _serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(json_ready(result), ensure_ascii=False)


def _observations(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if entry.get("type") != "message":
            continue
        message = entry["message"]
        if message.get("role") != "toolResult" or message.get("isError"):
            continue
        result = message.get("result")
        if result is None or tool_result_is_error(result):
            continue
        item = {
            "tool": message.get("toolName"),
            "args": message.get("args") or {},
            "result": result,
        }
        identity = json.dumps(item, sort_keys=True, default=str)
        if identity not in seen:
            seen.add(identity)
            observations.append(item)
    return observations


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Model response was not a JSON object")
    return payload


def _payload_dict(result: Any, schema: Any) -> dict[str, Any]:
    if hasattr(result, "model_dump"):
        raw = result.model_dump(mode="json")
    elif isinstance(result, dict):
        raw = result
    else:
        raise ValueError("Structured output was not an object")
    return schema.model_validate(raw).model_dump(mode="json")


async def _invoke_tool(tool: Any, payload: dict[str, Any]) -> Any:
    return await tool.ainvoke(payload)


async def _structured_metadata(llm: Any, schema: Any, messages: list[Any]) -> dict[str, Any]:
    errors: list[Exception] = []
    for method in (None, "function_calling"):
        try:
            kwargs = {} if method is None else {"method": method}
            structured = llm.with_structured_output(schema, **kwargs)
            result = await structured.ainvoke(messages)
            return _payload_dict(result, schema)
        except Exception as exc:
            errors.append(exc)
    try:
        response = await llm.ainvoke(
            messages + [HumanMessage(content="Return one JSON object and nothing else.")]
        )
        return _payload_dict(_parse_json_object(message_text(response.content)), schema)
    except Exception as exc:
        errors.append(exc)
        summary = "; ".join(f"{type(err).__name__}: {err}" for err in errors)
        raise RuntimeError(f"Structured metadata failed: {summary}") from exc


async def _run_loop(
    manager: SessionManager,
    llm: Any,
    tools: list[Any],
    schema: Any,
    standard_name: str,
    provider: str,
    model: str,
) -> dict[str, Any]:
    tools_by_name = {tool.name: tool for tool in tools}
    try:
        llm_with_tools = llm.bind_tools(tools)
    except Exception as exc:
        raise SessionError(
            f"Tool calling is unavailable: {exc}", manager.path
        ) from exc

    context_key = manager.header["contextKey"]
    stopped = False
    for turn in range(MAX_TURNS):
        messages = to_langchain_messages(manager.active_branch())
        ai_message = await llm_with_tools.ainvoke(messages)
        calls = list(getattr(ai_message, "tool_calls", None) or [])
        parsed_calls = [
            _tool_call_parts(call, turn, index) for index, call in enumerate(calls)
        ]
        manager.append_message(
            role="assistant",
            content=message_text(ai_message.content),
            toolCalls=[
                {"id": call_id, "name": name, "args": json_ready(args)}
                for name, args, call_id in parsed_calls
            ],
            provider=provider,
            model=model,
            stopReason="tool_calls" if parsed_calls else "stop",
        )
        if not parsed_calls:
            stopped = True
            break
        for name, args, call_id in parsed_calls:
            merged = dict(args)
            merged["context_key"] = context_key
            tool = tools_by_name.get(name)
            if tool is None:
                result: Any = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    if tool.args_schema is not None:
                        merged = tool.args_schema.model_validate(merged).model_dump()
                    result = await _invoke_tool(tool, merged)
                except Exception as exc:
                    result = {"error": str(exc)}
            failed = tool_result_is_error(result) or tool is None
            if failed:
                logging.info("Tool %s failed: %s", name, result)
            manager.append_message(
                role="toolResult",
                content=_serialize_tool_result(result),
                toolCallId=call_id,
                toolName=name,
                isError=failed,
                args=json_ready(merged),
                result=json_ready(result),
            )
    if not stopped:
        manager.append_message(role="user", content=STOP_CALLING_TOOLS)
    else:
        manager.append_message(role="user", content=RETURN_METADATA)

    messages = to_langchain_messages(manager.active_branch())
    try:
        payload = await _structured_metadata(llm, schema, messages)
    except Exception as exc:
        raise SessionError(str(exc), manager.path) from exc
    corrected, corrections = apply_verified_coverage(
        payload, _observations(manager.active_branch()), standard_name
    )
    manager.append_message(
        role="assistant",
        content=json.dumps(corrected, ensure_ascii=False, default=str),
        toolCalls=[],
        provider=provider,
        model=model,
        stopReason="stop",
    )
    manager.append_metadata(
        standard=standard_name, payload=corrected, corrections=corrections
    )
    return corrected


def _require_schema(metadata_standard: str) -> tuple[str, Any]:
    standard_text = load_metadata_standard(metadata_standard)
    schema = get_schema_for_standard(metadata_standard)
    if schema is None:
        raise SessionError(
            f"Metadata standard '{metadata_standard}' has no registered schema."
        )
    return standard_text, schema


async def run_session(
    source: str,
    metadata_standard: str,
    *,
    name: str = "dataset",
    sessions_root: Path | None = None,
) -> SessionResult:
    """Open a new session and run until validated metadata is appended."""
    standard_text, schema = _require_schema(metadata_standard)
    source_path = Path(source).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    context = create_context(str(source_path), name=name)
    provider = LLM_PROVIDER
    requested_model = get_model_name()
    llm = create_llm(model_name=requested_model, temperature=0, provider=provider)
    model = _llm_model_name(llm, requested_model)
    context_key = uuid.uuid4().hex
    register_context(context_key, context)
    try:
        manager = SessionManager.create(
            source=source_path,
            context_name=context.name,
            context_type=context.context_type.value,
            context_key=context_key,
            metadata_standard=metadata_standard,
            provider=provider,
            model=model,
            root=sessions_root,
        )
        logging.info("Session: %s", manager.path)
        manager.append_message(
            role="system",
            content=_system_prompt(
                metadata_standard,
                standard_text,
                context_key,
                context.context_type.value,
                list(context.resources),
            ),
        )
        manager.append_message(role="user", content=_user_prompt(metadata_standard))
        tools = get_tools_for_context_type(context.context_type)
        payload = await _run_loop(
            manager, llm, tools, schema, metadata_standard, provider, model
        )
        return SessionResult(manager.path, payload, metadata_standard)
    finally:
        unregister_context(context_key)


async def resume_session(
    path: str | Path,
    *,
    message: str | None = None,
) -> SessionResult:
    """Continue a session file.

    A finished session is returned as-is unless ``message`` appends a new user
    turn. An unfinished session continues the tool loop.
    """
    manager = SessionManager.load(path)
    header = manager.header
    standard_name = header["metadataStandard"]
    if message and message.strip():
        manager.append_message(role="user", content=message.strip())
    elif manager.leaf().get("type") == "metadata":
        return SessionResult(manager.path, manager.leaf()["payload"], standard_name)

    schema = get_schema_for_standard(standard_name)
    if schema is None:
        raise SessionError(
            f"Metadata standard '{standard_name}' has no registered schema.",
            manager.path,
        )
    source = Path(header["source"])
    if not source.exists():
        raise FileNotFoundError(source)
    context = create_context(str(source), name=header["contextName"])
    provider = header["provider"]
    model = header["model"]
    llm = create_llm(model_name=model, temperature=0, provider=provider)
    model = _llm_model_name(llm, model)
    context_key = header["contextKey"]
    register_context(context_key, context)
    try:
        tools = get_tools_for_context_type(context.context_type)
        payload = await _run_loop(
            manager, llm, tools, schema, standard_name, provider, model
        )
        return SessionResult(manager.path, payload, standard_name)
    finally:
        unregister_context(context_key)
