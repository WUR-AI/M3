"""Offline checks for the async session loop."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage

from src.session import SessionError, resume_session, run_session
from src.session.manager import SessionManager
from src.tools.context_tools import _context_registry, clear_registry


class _Structured:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    async def ainvoke(self, messages: list) -> dict:
        assert messages
        return self.payload


class _Scripted:
    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def bind_tools(self, tools: list):
        assert tools
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        self.calls += 1
        if not self.replies:
            raise AssertionError("scripted model has no replies left")
        return self.replies.pop(0)

    def with_structured_output(self, schema, **kwargs):
        return _Structured(
            {
                "title": "Dataset",
                "summary": None,
                "owner": None,
                "version": None,
            }
        )


def _roles(path: Path) -> list[str]:
    loaded = SessionManager.load(path)
    roles: list[str] = []
    for entry in loaded.entries:
        if entry["type"] == "message":
            roles.append(entry["message"]["role"])
        else:
            roles.append(entry["type"])
    return roles


def _tool_result(path: Path) -> dict:
    loaded = SessionManager.load(path)
    for entry in loaded.entries:
        message = entry.get("message") or {}
        if message.get("role") == "toolResult":
            return message
    raise AssertionError("session has no tool result")


class SessionLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_registry()

    def tearDown(self) -> None:
        clear_registry()

    def test_scripted_tool_then_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dataset.csv"
            source.write_text("value\n1\n", encoding="utf-8")
            scripted = _Scripted(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_field_names",
                                "args": {},
                                "id": "call-1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="The only column is value."),
                ]
            )
            with patch("src.session.loop.create_llm", return_value=scripted):
                result = asyncio.run(
                    run_session(
                        str(source),
                        "dummy_standard",
                        name="dataset",
                        sessions_root=root / "sessions",
                    )
                )

            self.assertEqual(result.metadata["title"], "Dataset")
            self.assertEqual(scripted.calls, 2)
            self.assertEqual(
                _roles(result.path),
                [
                    "session",
                    "system",
                    "user",
                    "assistant",
                    "toolResult",
                    "assistant",
                    "user",
                    "assistant",
                    "metadata",
                ],
            )
            tool_result = _tool_result(result.path)
            self.assertEqual(tool_result["toolName"], "get_field_names")
            self.assertFalse(tool_result["isError"])
            self.assertIn("value", tool_result["result"])
            self.assertEqual(_context_registry, {})

    def test_resume_appends_after_a_tool_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dataset.csv"
            source.write_text("value\n1\n", encoding="utf-8")
            manager = SessionManager.create(
                source=source.resolve(),
                context_name="dataset",
                context_type="single_csv",
                context_key="ctx-resume",
                metadata_standard="dummy_standard",
                provider="google",
                model="fake-model",
                root=root / "sessions",
            )
            manager.append_message(role="system", content="system")
            manager.append_message(role="user", content="produce metadata")
            manager.append_message(
                role="assistant",
                content="",
                toolCalls=[
                    {"id": "call-1", "name": "get_field_names", "args": {}}
                ],
                provider="google",
                model="fake-model",
                stopReason="tool_calls",
            )
            manager.append_message(
                role="toolResult",
                content='["value"]',
                toolCallId="call-1",
                toolName="get_field_names",
                isError=False,
                args={"context_key": "ctx-resume"},
                result=["value"],
            )
            before = manager.path.read_text(encoding="utf-8")
            scripted = _Scripted([AIMessage(content="Enough tool output.")])
            with patch("src.session.loop.create_llm", return_value=scripted):
                result = asyncio.run(resume_session(manager.path))

            after = manager.path.read_text(encoding="utf-8")
            self.assertTrue(after.startswith(before))
            self.assertEqual(scripted.calls, 1)
            self.assertEqual(result.metadata["title"], "Dataset")
            self.assertEqual(_context_registry, {})

    def test_resume_of_metadata_does_not_call_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = SessionManager.create(
                source=Path("/tmp/dataset.csv"),
                context_name="dataset",
                context_type="single_csv",
                context_key="ctx-done",
                metadata_standard="dummy_standard",
                provider="google",
                model="fake-model",
                root=root / "sessions",
            )
            manager.append_metadata(
                standard="dummy_standard",
                payload={"title": "Kept", "summary": None},
                corrections=[],
            )

            def fail_if_called(**kwargs):
                raise AssertionError(f"create_llm should not be called: {kwargs}")

            with patch("src.session.loop.create_llm", side_effect=fail_if_called):
                result = asyncio.run(resume_session(manager.path))

            self.assertEqual(result.metadata["title"], "Kept")
            self.assertEqual(result.path, manager.path)

    def test_unknown_tool_is_recorded_and_the_loop_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dataset.csv"
            source.write_text("value\n1\n", encoding="utf-8")
            scripted = _Scripted(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "not_a_tool",
                                "args": {},
                                "id": "call-x",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content="stopping"),
                ]
            )
            with patch("src.session.loop.create_llm", return_value=scripted):
                result = asyncio.run(
                    run_session(
                        str(source),
                        "dummy_standard",
                        sessions_root=root / "sessions",
                    )
                )

            tool_result = _tool_result(result.path)
            self.assertTrue(tool_result["isError"])
            self.assertEqual(tool_result["toolName"], "not_a_tool")
            self.assertEqual(scripted.calls, 2)
            self.assertEqual(result.metadata["title"], "Dataset")

    def test_standard_file_without_schema_creates_no_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "dataset.csv"
            source.write_text("value\n1\n", encoding="utf-8")
            standard = root / "custom.md"
            standard.write_text("title: a custom standard\n", encoding="utf-8")
            sessions = root / "sessions"

            with self.assertRaises(SessionError):
                asyncio.run(
                    run_session(
                        str(source),
                        str(standard),
                        sessions_root=sessions,
                    )
                )

            self.assertFalse(sessions.exists())


if __name__ == "__main__":
    unittest.main()
