"""
database.py — Async SQLite audit trail and state tracking.
"""
import json
from datetime import datetime, UTC
from typing import Any

import aiosqlite

DB_PATH = "./helpdesk.db"

def _db_path() -> str:
    return DB_PATH

async def init_db(db_path: str | None = None) -> None:
    db_path = db_path or _db_path()
    async with aiosqlite.connect(db_path) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id   TEXT    NOT NULL,
                timestamp   TEXT    NOT NULL,
                node        TEXT,
                event_type  TEXT    NOT NULL,
                payload     TEXT,
                duration_ms INTEGER,
                success     INTEGER DEFAULT 1
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_ticket
            ON audit_log (ticket_id, timestamp)
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS ticket_state (
                ticket_id   TEXT PRIMARY KEY,
                status      TEXT NOT NULL,
                priority    TEXT,
                category    TEXT,
                created_at  TEXT,
                updated_at  TEXT
            )
        """)
        await db.commit()

async def log_event(
    ticket_id: str,
    event_type: str,
    payload: dict[str, Any],
    node: str | None = None,
    duration_ms: int = 0,
    success: bool = True,
    db_path: str | None = None,
) -> None:
    db_path = db_path or _db_path()
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT INTO audit_log (ticket_id, timestamp, node, event_type, payload, duration_ms, success)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                datetime.now(UTC).isoformat(),
                node,
                event_type,
                json.dumps(payload),
                duration_ms,
                int(success),
            ),
        )
        await db.commit()

async def get_audit_trail(ticket_id: str, db_path: str | None = None) -> list[dict[str, Any]]:
    db_path = db_path or _db_path()
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM audit_log WHERE ticket_id = ? ORDER BY timestamp ASC",
            (ticket_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

async def upsert_ticket_status(
    ticket_id: str,
    status: str,
    priority: str | None = None,
    category: str | None = None,
    created_at: str | None = None,
    db_path: str | None = None,
) -> None:
    db_path = db_path or _db_path()
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT INTO ticket_state (ticket_id, status, priority, category, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticket_id) DO UPDATE SET
                status     = excluded.status,
                priority   = COALESCE(excluded.priority, priority),
                category   = COALESCE(excluded.category, category),
                updated_at = excluded.updated_at
            """,
            (
                ticket_id,
                status,
                priority,
                category,
                created_at,
                datetime.now(UTC).isoformat(),
            ),
        )
        await db.commit()
