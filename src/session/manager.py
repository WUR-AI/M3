"""Append-only JSONL session files.

Step 1 writes a single chain. Every entry still has ``id`` and ``parentId``
so a later branch can use the same file format.
"""

from __future__ import annotations

import json
import os
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.session.format import SESSION_VERSION, slugify


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_sessions_root() -> Path:
    return Path(__file__).resolve().parents[2] / "outputs" / "sessions"


class SessionManager:
    """Load and append one session file."""

    def __init__(self, path: Path, entries: list[dict[str, Any]]) -> None:
        self.path = path
        self.entries = entries

    @classmethod
    def create(
        cls,
        *,
        source: Path,
        context_name: str,
        context_type: str,
        context_key: str,
        metadata_standard: str,
        provider: str,
        model: str,
        root: Path | None = None,
    ) -> "SessionManager":
        """Create a new session file containing only its header."""
        session_root = root or default_sessions_root()
        session_id = uuid.uuid4().hex
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = session_root / slugify(context_name) / f"{stamp}_{session_id[:8]}.jsonl"
        manager = cls(path, [])
        manager._write_line(
            {
                "type": "session",
                "version": SESSION_VERSION,
                "id": session_id,
                "timestamp": _timestamp(),
                "source": str(source),
                "contextName": context_name,
                "contextType": context_type,
                "contextKey": context_key,
                "metadataStandard": metadata_standard,
                "provider": provider,
                "model": model,
            }
        )
        return manager

    @classmethod
    def load(cls, path: str | Path) -> "SessionManager":
        """Read a session file and reject a broken parent chain."""
        session_path = Path(path)
        entries: list[dict[str, Any]] = []
        text = session_path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            if not isinstance(entry, dict):
                raise ValueError(f"Line {line_number} is not an object")
            entries.append(entry)
        if not entries:
            raise ValueError("Session file is empty")
        _validate_entries(entries)
        return cls(session_path, entries)

    @property
    def header(self) -> dict[str, Any]:
        return self.entries[0]

    def append(self, entry_type: str, **fields: Any) -> dict[str, Any]:
        """Append an entry whose parent is the current end of the chain."""
        if not self.entries:
            raise RuntimeError("Session header is missing")
        entry = {
            "type": entry_type,
            "id": self._new_id(),
            "parentId": self.entries[-1]["id"],
            "timestamp": _timestamp(),
            **fields,
        }
        return self._write_line(entry)

    def append_message(self, **message: Any) -> dict[str, Any]:
        return self.append("message", message=message)

    def append_metadata(
        self,
        *,
        standard: str,
        payload: dict[str, Any],
        corrections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self.append(
            "metadata",
            standard=standard,
            payload=payload,
            corrections=corrections,
        )

    def active_branch(self) -> list[dict[str, Any]]:
        """Walk parent links from the last line back to the header."""
        by_id = {entry["id"]: entry for entry in self.entries}
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        node: dict[str, Any] | None = self.entries[-1]
        while node is not None:
            if node["id"] in seen:
                raise ValueError(f"Session entry {node['id']} is part of a cycle")
            seen.add(node["id"])
            chain.append(node)
            parent_id = node.get("parentId")
            if parent_id is None:
                break
            parent = by_id.get(parent_id)
            if parent is None:
                raise ValueError(
                    f"Session entry {node['id']} is missing parent {parent_id}"
                )
            node = parent
        chain.reverse()
        return chain

    def leaf(self) -> dict[str, Any]:
        return self.active_branch()[-1]

    def _new_id(self) -> str:
        existing = {entry["id"] for entry in self.entries}
        while True:
            candidate = secrets.token_hex(4)
            if candidate not in existing:
                return candidate

    def _write_line(self, entry: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(entry, ensure_ascii=False, default=str)
        stored = json.loads(encoded)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
        )
        try:
            os.write(descriptor, (encoded + "\n").encode("utf-8"))
        finally:
            os.close(descriptor)
        os.chmod(self.path, 0o600)
        self.entries.append(stored)
        return stored


def _validate_entries(entries: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id:
            raise ValueError(f"Session entry {index + 1} is missing an id")
        if entry_id in seen:
            raise ValueError(f"Duplicate session id {entry_id}")
        seen.add(entry_id)
        if index == 0:
            if entry.get("type") != "session" or entry.get("version") != SESSION_VERSION:
                raise ValueError("Session header is missing")
            if entry.get("parentId") is not None:
                raise ValueError("Session header cannot have a parent")
            continue
        parent_id = entry.get("parentId")
        if parent_id not in seen:
            raise ValueError(
                f"Session entry {entry_id} is missing parent {parent_id}"
            )
