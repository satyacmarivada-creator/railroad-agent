"""Conversation history, short-term memory and long-term memory, stored in the same SQLite file as the rail data.

Short-term memory: each staff member's conversations, what the model saw (Strands session records) and what the
staff member saw (messages with traces), plus drafts waiting for confirmation. All of it survives a restart.
Long-term memory: a profile (name and email, used to sign customer notices) saved only with the staff member's
permission, and their usual customer, calculated in code from their own lookups. No language model writes memory.

These tables are not touched when the sample rail data is reloaded at startup.
On AWS, SQLiteSessionRepository would be replaced by AgentCore Memory's AgentCoreMemorySessionManager.
"""
import json
import os
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from strands.session.session_repository import SessionRepository
from strands.types.session import Session, SessionAgent, SessionMessage

import db

RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))  # conversations are deleted after this many idle days
DRAFT_MINUTES = int(os.getenv("DRAFT_MINUTES", "30"))    # unconfirmed notices and cases expire after this long
USUAL_AFTER = 2                                          # lookups of one customer before it counts as usual
TITLE_LENGTH = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT    PRIMARY KEY,
    staff_id    TEXT    NOT NULL,
    title       TEXT    NOT NULL DEFAULT '',
    turn        INTEGER NOT NULL DEFAULT 0,
    drafts      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_staff ON conversations(staff_id, updated_at);
CREATE TABLE IF NOT EXISTS chat_messages (
    conversation_id TEXT    NOT NULL,
    seq             INTEGER NOT NULL,
    role            TEXT    NOT NULL,   -- user, assistant
    text            TEXT    NOT NULL,
    trace           TEXT    NOT NULL DEFAULT '[]',
    created_at      TEXT    NOT NULL,
    PRIMARY KEY (conversation_id, seq)
);
CREATE TABLE IF NOT EXISTS agent_sessions (
    session_id TEXT PRIMARY KEY,
    data       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_states (
    session_id TEXT NOT NULL,
    agent_id   TEXT NOT NULL,
    data       TEXT NOT NULL,
    PRIMARY KEY (session_id, agent_id)
);
CREATE TABLE IF NOT EXISTS agent_messages (
    session_id TEXT    NOT NULL,
    agent_id   TEXT    NOT NULL,
    message_id INTEGER NOT NULL,
    data       TEXT    NOT NULL,
    PRIMARY KEY (session_id, agent_id, message_id)
);
CREATE TABLE IF NOT EXISTS pending_actions (
    conversation_id TEXT    NOT NULL,
    key             TEXT    NOT NULL,   -- N<n> (notice), C<n> (case), profile, forget
    turn            INTEGER NOT NULL,
    details         TEXT    NOT NULL,
    expires_at      TEXT    NOT NULL,
    PRIMARY KEY (conversation_id, key)
);
CREATE TABLE IF NOT EXISTS staff_profiles (
    staff_id TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    email    TEXT NOT NULL,
    saved_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staff_lookups (
    id       INTEGER PRIMARY KEY,
    staff_id TEXT NOT NULL,
    customer TEXT NOT NULL,
    at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lookups_staff ON staff_lookups(staff_id);
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def init_memory() -> None:
    with db.connect() as conn:
        conn.executescript(SCHEMA)
    purge_old()


# ---------- What the model sees: Strands session records ----------

class SQLiteSessionRepository(SessionRepository):
    """Stores Strands sessions, agent state and messages, so a conversation can be restored after a restart."""

    def create_session(self, session: Session, **kwargs: Any) -> Session:
        with db.connect() as conn:
            conn.execute("INSERT INTO agent_sessions VALUES (?, ?)", (session.session_id, json.dumps(session.to_dict())))
        return session

    def read_session(self, session_id: str, **kwargs: Any) -> Session | None:
        with db.connect() as conn:
            row = conn.execute("SELECT data FROM agent_sessions WHERE session_id = ?", (session_id,)).fetchone()
        return Session.from_dict(json.loads(row["data"])) if row else None

    def create_agent(self, session_id: str, session_agent: SessionAgent, **kwargs: Any) -> None:
        self.update_agent(session_id, session_agent)

    def read_agent(self, session_id: str, agent_id: str, **kwargs: Any) -> SessionAgent | None:
        with db.connect() as conn:
            row = conn.execute("SELECT data FROM agent_states WHERE session_id = ? AND agent_id = ?",
                               (session_id, agent_id)).fetchone()
        return SessionAgent.from_dict(json.loads(row["data"])) if row else None

    def update_agent(self, session_id: str, session_agent: SessionAgent, **kwargs: Any) -> None:
        with db.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO agent_states VALUES (?, ?, ?)",
                         (session_id, session_agent.agent_id, json.dumps(session_agent.to_dict())))

    def create_message(self, session_id: str, agent_id: str, session_message: SessionMessage, **kwargs: Any) -> None:
        self.update_message(session_id, agent_id, session_message)

    def read_message(self, session_id: str, agent_id: str, message_id: int, **kwargs: Any) -> SessionMessage | None:
        with db.connect() as conn:
            row = conn.execute("SELECT data FROM agent_messages WHERE session_id = ? AND agent_id = ? AND message_id = ?",
                               (session_id, agent_id, message_id)).fetchone()
        return SessionMessage.from_dict(json.loads(row["data"])) if row else None

    def update_message(self, session_id: str, agent_id: str, session_message: SessionMessage, **kwargs: Any) -> None:
        with db.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO agent_messages VALUES (?, ?, ?, ?)",
                         (session_id, agent_id, session_message.message_id, json.dumps(session_message.to_dict())))

    def list_messages(self, session_id: str, agent_id: str, limit: int | None = None, offset: int = 0,
                      **kwargs: Any) -> list[SessionMessage]:
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT data FROM agent_messages WHERE session_id = ? AND agent_id = ? ORDER BY message_id "
                "LIMIT ? OFFSET ?", (session_id, agent_id, -1 if limit is None else limit, offset)).fetchall()
        return [SessionMessage.from_dict(json.loads(r["data"])) for r in rows]


def replace_last_reply(session_id: str, agent_id: str, text: str) -> None:
    """Overwrite the latest stored assistant message with `text`. Used when the model answered with nothing:
    an empty answer left in the history makes small models keep answering with nothing."""
    with db.connect() as conn:
        row = conn.execute("SELECT message_id, data FROM agent_messages WHERE session_id = ? AND agent_id = ? "
                           "ORDER BY message_id DESC LIMIT 1", (session_id, agent_id)).fetchone()
        if not row:
            return
        data = json.loads(row["data"])
        if data["message"]["role"] != "assistant":
            return
        data["message"]["content"] = [{"text": text}]
        conn.execute("UPDATE agent_messages SET data = ? WHERE session_id = ? AND agent_id = ? AND message_id = ?",
                     (json.dumps(data), session_id, agent_id, row["message_id"]))


# ---------- Conversations and what the staff member sees ----------

def start_conversation(staff_id: str) -> str:
    cid = uuid.uuid4().hex
    now = _now().isoformat()
    with db.connect() as conn:
        conn.execute("INSERT INTO conversations (id, staff_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                     (cid, staff_id, now, now))
    return cid


def get_conversation(staff_id: str, conversation_id: str) -> dict | None:
    """The conversation, or None if it does not exist or belongs to someone else (the same answer for both)."""
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ? AND staff_id = ?",
                           (conversation_id, staff_id)).fetchone()
    return dict(row) if row else None


def next_turn(conversation_id: str) -> int:
    """Count a new staff message; the two-step rule compares these numbers."""
    with db.connect() as conn:
        conn.execute("UPDATE conversations SET turn = turn + 1, updated_at = ? WHERE id = ?",
                     (_now().isoformat(), conversation_id))
        return conn.execute("SELECT turn FROM conversations WHERE id = ?", (conversation_id,)).fetchone()["turn"]


def next_draft_number(conversation_id: str) -> int:
    with db.connect() as conn:
        conn.execute("UPDATE conversations SET drafts = drafts + 1 WHERE id = ?", (conversation_id,))
        return conn.execute("SELECT drafts FROM conversations WHERE id = ?", (conversation_id,)).fetchone()["drafts"]


def make_title(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= TITLE_LENGTH:
        return text
    cut = text[:TITLE_LENGTH].rsplit(" ", 1)[0]
    return cut + "..."


def add_message(conversation_id: str, role: str, text: str, trace: list | None = None) -> None:
    now = _now().isoformat()
    with db.connect() as conn:
        seq = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM chat_messages WHERE conversation_id = ?",
                           (conversation_id,)).fetchone()[0]
        conn.execute("INSERT INTO chat_messages VALUES (?, ?, ?, ?, ?, ?)",
                     (conversation_id, seq, role, text, json.dumps(trace or []), now))
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        if role == "user":
            conn.execute("UPDATE conversations SET title = ? WHERE id = ? AND title = ''",
                         (make_title(text), conversation_id))


def list_conversations(staff_id: str) -> list[dict]:
    """The staff member's conversations with at least one message, newest first."""
    purge_old()
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM conversations c WHERE staff_id = ? "
            "AND EXISTS (SELECT 1 FROM chat_messages m WHERE m.conversation_id = c.id) "
            "ORDER BY updated_at DESC", (staff_id,)).fetchall()
    return [dict(r) for r in rows]


def get_messages(conversation_id: str) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT role, text, trace FROM chat_messages WHERE conversation_id = ? ORDER BY seq",
                            (conversation_id,)).fetchall()
    return [{"role": r["role"], "text": r["text"], "trace": json.loads(r["trace"])} for r in rows]


def _delete(conn, conversation_ids: list[str]) -> None:
    for cid in conversation_ids:
        for table, column in [("chat_messages", "conversation_id"), ("pending_actions", "conversation_id"),
                              ("agent_messages", "session_id"), ("agent_states", "session_id"),
                              ("agent_sessions", "session_id"), ("conversations", "id")]:
            conn.execute(f"DELETE FROM {table} WHERE {column} = ?", (cid,))


def delete_conversation(staff_id: str, conversation_id: str) -> bool:
    """Delete a conversation and everything in it. Notices sent and cases opened in it are kept."""
    if not get_conversation(staff_id, conversation_id):
        return False
    with db.connect() as conn:
        _delete(conn, [conversation_id])
    return True


def purge_old(days: int | None = None) -> int:
    """Delete conversations idle for longer than the retention period. Returns how many were deleted."""
    cutoff = (_now() - timedelta(days=RETENTION_DAYS if days is None else days)).isoformat()
    with db.connect() as conn:
        old = [r["id"] for r in conn.execute("SELECT id FROM conversations WHERE updated_at < ?", (cutoff,))]
        _delete(conn, old)
    return len(old)


# ---------- Drafts waiting for confirmation ----------

def add_pending(conversation_id: str, key: str, turn: int, details: dict) -> None:
    expires = (_now() + timedelta(minutes=DRAFT_MINUTES)).isoformat()
    with db.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO pending_actions VALUES (?, ?, ?, ?, ?)",
                     (conversation_id, key, turn, json.dumps(details), expires))


def get_pending(conversation_id: str, key: str) -> dict | None:
    """{"turn", "details", "expired"} for a draft waiting in this conversation, or None."""
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM pending_actions WHERE conversation_id = ? AND key = ?",
                           (conversation_id, key)).fetchone()
    if not row:
        return None
    return {"turn": row["turn"], "details": json.loads(row["details"]),
            "expired": row["expires_at"] < _now().isoformat()}


def remove_pending(conversation_id: str, key: str) -> None:
    with db.connect() as conn:
        conn.execute("DELETE FROM pending_actions WHERE conversation_id = ? AND key = ?", (conversation_id, key))


# ---------- Long-term memory ----------

def get_profile(staff_id: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute("SELECT name, email, saved_at FROM staff_profiles WHERE staff_id = ?",
                           (staff_id,)).fetchone()
    return dict(row) if row else None


def save_profile(staff_id: str, name: str, email: str) -> dict:
    with db.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO staff_profiles VALUES (?, ?, ?, ?)",
                     (staff_id, name.strip(), email.strip().lower(), _now().isoformat()))
    return get_profile(staff_id)


def record_lookup(staff_id: str, customer: str) -> None:
    """Note that this staff member looked up one of a customer's cars. Habits are calculated from these."""
    with db.connect() as conn:
        conn.execute("INSERT INTO staff_lookups (staff_id, customer, at) VALUES (?, ?, ?)",
                     (staff_id, customer, _now().isoformat()))


def forget_staff(staff_id: str) -> None:
    """Erase the profile and the lookups the usual customer is calculated from. Notices and cases are kept."""
    with db.connect() as conn:
        conn.execute("DELETE FROM staff_profiles WHERE staff_id = ?", (staff_id,))
        conn.execute("DELETE FROM staff_lookups WHERE staff_id = ?", (staff_id,))
        conn.execute("DELETE FROM pending_actions WHERE key IN ('profile', 'forget') AND conversation_id IN "
                     "(SELECT id FROM conversations WHERE staff_id = ?)", (staff_id,))


def _most_common(values: list) -> Any:
    """Most frequent value; ties go to the most recent. `values` is ordered oldest first."""
    counts = Counter(values)
    best = max(counts.values())
    return next(v for v in reversed(values) if counts[v] == best)


def habits(staff_id: str) -> dict | None:
    """The customer this staff member looks up most, once one customer has at least USUAL_AFTER lookups."""
    with db.connect() as conn:
        rows = [r["customer"] for r in conn.execute(
            "SELECT customer FROM staff_lookups WHERE staff_id = ? ORDER BY id", (staff_id,))]
    if not rows or max(Counter(rows).values()) < USUAL_AFTER:
        return None
    usual = _most_common(rows)
    return {"usual_customer": usual, "lookups": rows.count(usual)}


def about_staff(staff_id: str) -> str:
    """The remembered facts, as plain text for the system prompt."""
    profile, usual = get_profile(staff_id), habits(staff_id)
    lines = []
    if profile:
        # The email is left out on purpose: a small model mistook it for a notice recipient. Notices are signed
        # in code (db.build_notice), so the model never needs it.
        lines.append(f"- Name: {profile['name']} (customer notices are signed with this name automatically)")
    if usual:
        lines.append(f"- Usual customer (from {usual['lookups']} lookups): {usual['usual_customer']}")
    return "\n".join(lines)
