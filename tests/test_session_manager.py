"""Session file chain, permissions, and context rebuild."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.session.format import to_langchain_messages
from src.session.manager import SessionManager


def _manager(root: Path) -> SessionManager:
    return SessionManager.create(
        source=Path("/tmp/dataset.csv"),
        context_name="dataset",
        context_type="single_csv",
        context_key="ctx",
        metadata_standard="dummy_standard",
        provider="google",
        model="fake-model",
        root=root,
    )


class SessionManagerTests(unittest.TestCase):
    def test_append_chain_reloads_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = _manager(Path(tmp))
            first = manager.append_message(role="user", content="one")
            second = manager.append_message(role="user", content="two")
            loaded = SessionManager.load(manager.path)

            self.assertEqual(first["parentId"], loaded.header["id"])
            self.assertEqual(second["parentId"], first["id"])
            self.assertEqual(
                [entry["id"] for entry in loaded.active_branch()],
                [loaded.header["id"], first["id"], second["id"]],
            )

    def test_missing_parent_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = _manager(Path(tmp))
            broken = {
                "type": "message",
                "id": "abcd1234",
                "parentId": "missing",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "message": {"role": "user", "content": "hello"},
            }
            with manager.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(broken) + "\n")

            with self.assertRaisesRegex(ValueError, "missing parent"):
                SessionManager.load(manager.path)

    def test_file_mode_is_owner_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = _manager(Path(tmp))
            mode = manager.path.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)

    def test_context_rebuild_skips_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = _manager(Path(tmp))
            manager.append_message(role="system", content="system")
            manager.append_message(role="user", content="look at the file")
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
                args={"context_key": "ctx"},
                result=["value"],
            )
            manager.append_metadata(
                standard="dummy_standard",
                payload={"title": "Dataset"},
                corrections=[],
            )

            messages = to_langchain_messages(manager.active_branch())

            self.assertEqual(len(messages), 4)
            self.assertIsInstance(messages[0], SystemMessage)
            self.assertIsInstance(messages[1], HumanMessage)
            self.assertIsInstance(messages[2], AIMessage)
            self.assertEqual(messages[2].tool_calls[0]["name"], "get_field_names")
            self.assertIsInstance(messages[3], ToolMessage)
            self.assertEqual(messages[3].tool_call_id, "call-1")


if __name__ == "__main__":
    unittest.main()
