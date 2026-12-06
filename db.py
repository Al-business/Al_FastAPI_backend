import json
import sqlite3
from typing import Any


class SessionStore:
    """Başlanğıc üçün SQLite saxlayıcı. Render-də daimi yaddaş üçün Postgres ilə əvəz et."""

    def __init__(self, db_path: str = "agent.db") -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS pending_approvals (
                    approval_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, payload) VALUES (?, ?)",
                (session_id, json.dumps(message, ensure_ascii=False)),
            )

    def get_messages(self, session_id: str, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload FROM (
                    SELECT id, payload FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) sub
                ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def save_pending_approval(
        self,
        approval_id: str,
        session_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_approvals
                    (approval_id, session_id, tool_call_id, tool_name, arguments)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    session_id,
                    tool_call_id,
                    tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                ),
            )

    def pop_pending_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM pending_approvals WHERE approval_id = ?",
                (approval_id,),
            )
        return {
            "approval_id": row["approval_id"],
            "session_id": row["session_id"],
            "tool_call_id": row["tool_call_id"],
            "tool_name": row["tool_name"],
            "arguments": json.loads(row["arguments"]),
        }
