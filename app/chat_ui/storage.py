from __future__ import annotations

import os
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from datetime import UTC

from app.chat_ui.models import ChatMessage, Conversation
from utils.logger import get_logger
from utils.sqlite_utils import DEFAULT_SQLITE_TIMEOUT_SECONDS, create_sqlite_connection

logger = get_logger(__name__)


class ChatDatabase:
    CONNECT_TIMEOUT_SECONDS = DEFAULT_SQLITE_TIMEOUT_SECONDS

    def __init__(self, db_path: str):
        self.db_path = db_path
        directory = os.path.dirname(self.db_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._init_db()

    def _create_connection(self) -> sqlite3.Connection:
        return create_sqlite_connection(
            self.db_path,
            timeout_seconds=self.CONNECT_TIMEOUT_SECONDS,
            enable_foreign_keys=True,
        )

    @contextmanager
    def _connect(self):
        conn = self._create_connection()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    subtitle TEXT,
                    owner TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # Backwards compatibility: add owner column if it doesn't exist
            self._ensure_column(conn, "conversations", "owner", "TEXT")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER,
                    sender TEXT,
                    text TEXT,
                    attachment_path TEXT,
                    attachment_kind TEXT,
                    metadata_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
                """
            )
            self._ensure_column(conn, "messages", "metadata_json", "TEXT")
            self._ensure_indexes(conn)
            self._ensure_web_tables(conn)

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise

    def _ensure_indexes(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_conversations_owner
            ON conversations (owner)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id
            ON messages (conversation_id, id)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_text
            ON messages (text)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_sender
            ON messages (sender)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_attachment_kind
            ON messages (attachment_kind)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_messages_created_at
            ON messages (created_at)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_conversations_created_at
            ON conversations (created_at)
            """
        )

    def _ensure_web_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS web_uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                stored_path TEXT,
                size_bytes INTEGER,
                mime_type TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_web_uploads_created_at
            ON web_uploads (created_at)
            """
        )

    def add_web_upload(self, *, filename: str, stored_path: str, size_bytes: int, mime_type: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO web_uploads (filename, stored_path, size_bytes, mime_type) VALUES (?, ?, ?, ?)",
                (filename, stored_path, size_bytes, mime_type),
            )
            return cursor.lastrowid

    def get_db_stats(self) -> dict:
        try:
            with self._connect() as conn:
                conversations = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
                messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
                uploads = conn.execute("SELECT COUNT(*) FROM web_uploads").fetchone()[0]
                settings = conn.execute("SELECT COUNT(*) FROM settings").fetchone()[0]
                first_msg = conn.execute("SELECT MIN(created_at) FROM messages").fetchone()[0]
                last_msg = conn.execute("SELECT MAX(created_at) FROM messages").fetchone()[0]
                return {
                    "conversations": conversations,
                    "messages": messages,
                    "uploads": uploads,
                    "settings": settings,
                    "first_message_at": first_msg,
                    "last_message_at": last_msg,
                }
        except sqlite3.Error:
            logger.exception("Failed to get DB stats")
            return {}

    def get_setting(self, key: str, default: str) -> str:
        try:
            with self._connect() as conn:
                cursor = conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
                row = cursor.fetchone()
                return row[0] if row else default
        except sqlite3.Error:
            logger.exception("Failed to read setting '%s' from chat history database", key)
            return default

    def set_setting(self, key: str, value: str):
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))

    def get_all_conversations(self, *, owner: str | None = None, limit: int = 50, offset: int = 0) -> list[Conversation]:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        try:
            with self._connect() as conn:
                if owner:
                    conversation_rows = conn.execute(
                        "SELECT id, title, subtitle FROM conversations WHERE owner = ? ORDER BY id DESC LIMIT ? OFFSET ?",
                        (owner, limit, offset),
                    ).fetchall()
                else:
                    conversation_rows = conn.execute(
                        "SELECT id, title, subtitle FROM conversations ORDER BY id DESC LIMIT ? OFFSET ?",
                        (limit, offset),
                    ).fetchall()
                conversation_ids = [row[0] for row in conversation_rows]
                if conversation_ids:
                    placeholders = ", ".join("?" for _ in conversation_ids)
                    message_rows = conn.execute(
                        "SELECT conversation_id, sender, text, attachment_path, attachment_kind, metadata_json, id "
                        f"FROM messages WHERE conversation_id IN ({placeholders}) "
                        "ORDER BY conversation_id ASC, id ASC",
                        conversation_ids,
                    ).fetchall()
                else:
                    message_rows = []
        except sqlite3.Error:
            logger.exception("Failed to load conversations from chat history database")
            return []

        messages_by_conversation: dict[int, list[ChatMessage]] = defaultdict(list)
        for conversation_id, sender, text, path, kind, metadata_json, message_id in message_rows:
            if sender == "assistant" and ("Cannot read" in text or "does not support image input" in text):
                continue
            messages_by_conversation[conversation_id].append(
                ChatMessage(
                    sender=sender,
                    text=text,
                    attachment_path=path,
                    attachment_kind=kind,
                    metadata_json=metadata_json,
                    id=message_id,
                )
            )

        return [
            Conversation(
                title=title,
                subtitle=subtitle,
                messages=messages_by_conversation.get(conversation_id, []),
                id=conversation_id,
            )
            for conversation_id, title, subtitle in conversation_rows
        ]

    def conversation_exists(self, conv_id: int) -> bool:
        try:
            with self._connect() as conn:
                return (
                    conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conv_id,)).fetchone()
                    is not None
                )
        except sqlite3.Error:
            logger.exception("Failed to check conversation %s in chat history database", conv_id)
            return False

    def get_conversation(self, conv_id: int) -> Conversation | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, title, subtitle FROM conversations WHERE id = ?", (conv_id,)
                ).fetchone()
                if row is None:
                    return None
                message_rows = conn.execute(
                    """
                    SELECT conversation_id, sender, text, attachment_path, attachment_kind, metadata_json, id
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id ASC
                    """,
                    (conv_id,),
                ).fetchall()
        except sqlite3.Error:
            logger.exception("Failed to load conversation %s from chat history database", conv_id)
            return None

        messages = [
            ChatMessage(
                sender=sender,
                text=text,
                attachment_path=path,
                attachment_kind=kind,
                metadata_json=metadata_json,
                id=message_id,
            )
            for _, sender, text, path, kind, metadata_json, message_id in message_rows
        ]
        return Conversation(title=row[1], subtitle=row[2], messages=messages, id=row[0])

    def create_conversation(self, title: str, subtitle: str, *, owner: str | None = None) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO conversations (title, subtitle, owner) VALUES (?, ?, ?)",
                (title, subtitle, owner),
            )
            return cursor.lastrowid

    def update_conversation_title(self, conv_id: int, title: str):
        with self._connect() as conn:
            conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))

    def add_message(self, conv_id: int, msg: ChatMessage) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (conversation_id, sender, text, attachment_path, attachment_kind, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                (conv_id, msg.sender, msg.text, msg.attachment_path, msg.attachment_kind, msg.metadata_json),
            )
            return cursor.lastrowid

    def delete_conversation(self, conv_id: int):
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))

    def clear_all_conversations(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations")

    def search_conversations_by_message(self, query: str, *, owner: str | None = None) -> list[int]:
        if not query:
            return []
        try:
            with self._connect() as conn:
                if owner:
                    cursor = conn.execute(
                        "SELECT DISTINCT c.id FROM conversations c "
                        "INNER JOIN messages m ON m.conversation_id = c.id "
                        "WHERE c.owner = ? AND m.text LIKE ?",
                        (owner, f"%{query}%"),
                    )
                else:
                    cursor = conn.execute("SELECT DISTINCT conversation_id FROM messages WHERE text LIKE ?", (f"%{query}%",))
                return [row[0] for row in cursor]
        except sqlite3.Error:
            logger.exception("Failed to search conversations for query '%s'", query)
            return []

    def export_conversation(self, conv_id: int) -> dict:
        """Export a single conversation as a dict (ready for JSON serialization).

        Returns:
            Dict with conversation metadata and messages list.
        """
        conv = self.get_conversation(conv_id)
        if conv is None:
            return {"error": f"Conversation {conv_id} not found"}

        return {
            "conversation_id": conv.id,
            "title": conv.title,
            "subtitle": conv.subtitle,
            "messages": [
                {
                    "id": msg.id,
                    "sender": msg.sender,
                    "text": msg.text,
                    "attachment_path": msg.attachment_path,
                    "attachment_kind": msg.attachment_kind,
                }
                for msg in conv.messages
            ],
        }

    def export_all_conversations(self) -> dict:
        """Export all conversations as a dict (ready for JSON serialization).

        Returns:
            Dict with export metadata and all conversations.
        """
        from datetime import datetime

        conversations = self.get_all_conversations(limit=200, offset=0)
        return {
            "exported_at": datetime.now(UTC).isoformat(),
            "total_conversations": len(conversations),
            "conversations": [
                {
                    "conversation_id": conv.id,
                    "title": conv.title,
                    "subtitle": conv.subtitle,
                    "message_count": len(conv.messages),
                    "messages": [
                        {
                            "id": msg.id,
                            "sender": msg.sender,
                            "text": msg.text,
                            "attachment_path": msg.attachment_path,
                            "attachment_kind": msg.attachment_kind,
                        }
                        for msg in conv.messages
                    ],
                }
                for conv in conversations
            ],
        }
