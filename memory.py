"""
Marvin Memory — SQLite-backed conversation history + per-user politeness coefficient.
"""

import json
import sqlite3
import os

DB_PATH = "marvin_memory.db"

def get_db() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            phone       TEXT PRIMARY KEY,
            name        TEXT DEFAULT '',
            politeness  REAL DEFAULT 0.5,
            msg_count   INTEGER DEFAULT 0,
            blocked     INTEGER DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now')),
            updated_at  TEXT DEFAULT (datetime('now'))
        )
    """)
    # Backfill blocked column on existing DBs
    cols = [r["name"] for r in db.execute("PRAGMA table_info(users)").fetchall()]
    if "blocked" not in cols:
        db.execute("ALTER TABLE users ADD COLUMN blocked INTEGER DEFAULT 0")
    db.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            phone       TEXT NOT NULL,
            chat        TEXT NOT NULL,
            direction   TEXT NOT NULL,  -- 'in' or 'out'
            text        TEXT DEFAULT '',
            audio_path  TEXT DEFAULT '',
            timestamp   TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (phone) REFERENCES users(phone)
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat, timestamp)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_phone ON messages(phone, timestamp)")
    db.commit()
    return db


def ensure_user(db: sqlite3.Connection, phone: str, name: str = "") -> dict:
    row = db.execute("SELECT * FROM users WHERE phone = ?", (phone,)).fetchone()
    if row:
        if name and not row["name"]:
            db.execute("UPDATE users SET name = ? WHERE phone = ?", (name, phone))
            db.commit()
            return {**dict(row), "name": name}
        return dict(row)
    db.execute("INSERT INTO users (phone, name) VALUES (?, ?)", (phone, name or ""))
    db.commit()
    return {"phone": phone, "name": name or "", "politeness": 0.5, "msg_count": 0}


def store_message(db: sqlite3.Connection, phone: str, chat: str, direction: str,
                  text: str = "", audio_path: str = "", timestamp: str = ""):
    ensure_user(db, phone)
    db.execute(
        "INSERT INTO messages (phone, chat, direction, text, audio_path, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        (phone, chat, direction, text, audio_path, timestamp or ""),
    )
    db.execute(
        "UPDATE users SET msg_count = msg_count + 1, updated_at = datetime('now') WHERE phone = ?",
        (phone,),
    )
    db.commit()


def get_chat_history(db: sqlite3.Connection, chat: str, limit: int = 10) -> list[dict]:
    rows = db.execute(
        "SELECT phone, direction, text, timestamp FROM messages WHERE chat = ? AND text != '' ORDER BY id DESC LIMIT ?",
        (chat, limit),
    ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_chat_users(db: sqlite3.Connection, chat: str) -> list[dict]:
    """Get all users who have participated in a chat."""
    rows = db.execute(
        """SELECT u.phone, u.name, u.politeness, u.msg_count
           FROM users u
           WHERE u.phone != 'marvin'
             AND u.phone IN (SELECT DISTINCT phone FROM messages WHERE chat = ? AND direction = 'in')
           ORDER BY u.msg_count DESC""",
        (chat,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_user_politeness(db: sqlite3.Connection, phone: str) -> float:
    row = db.execute("SELECT politeness FROM users WHERE phone = ?", (phone,)).fetchone()
    return row["politeness"] if row else 0.5


def block_user(db: sqlite3.Connection, phone: str):
    db.execute("UPDATE users SET blocked = 1, updated_at = datetime('now') WHERE phone = ?", (phone,))
    db.commit()


def load_blocked_users(db: sqlite3.Connection) -> set[str]:
    rows = db.execute("SELECT phone FROM users WHERE blocked = 1").fetchall()
    return {r["phone"] for r in rows}


def update_politeness(db: sqlite3.Connection, phone: str, new_score: float, alpha: float = 0.3):
    """Exponential moving average: new = alpha * score + (1-alpha) * old."""
    current = get_user_politeness(db, phone)
    blended = alpha * new_score + (1 - alpha) * current
    blended = max(0.0, min(1.0, blended))
    db.execute(
        "UPDATE users SET politeness = ?, updated_at = datetime('now') WHERE phone = ?",
        (round(blended, 3), phone),
    )
    db.commit()
    return blended
