"""SQLite WAL connection manager and transaction helper."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator


class WalDatabase:
    """Thread-safe SQLite WAL store wrapper with explicit BEGIN IMMEDIATE transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection with WAL mode and busy timeout."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a serialized write transaction under BEGIN IMMEDIATE."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read_session(self) -> Iterator[sqlite3.Connection]:
        """Execute read-only queries against a consistent snapshot."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create policy vault and ranking journal tables if missing."""
        conn = self.connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_editions (
                    version INTEGER PRIMARY KEY,
                    policy_name TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    author TEXT NOT NULL,
                    note TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    rollback_from_version INTEGER
                );

                CREATE TABLE IF NOT EXISTS policy_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    old_hash TEXT NOT NULL,
                    new_hash TEXT NOT NULL,
                    invalidated_modules_json TEXT NOT NULL,
                    evicted_counts_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rank_journal_entries (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL UNIQUE,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    prev_entry_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lane_butt_balances (
                    lane_id TEXT PRIMARY KEY,
                    distance_m INTEGER NOT NULL,
                    initial_capacity INTEGER NOT NULL,
                    remaining_cores INTEGER NOT NULL,
                    reserved_cores INTEGER NOT NULL DEFAULT 0,
                    updated_at_utc TEXT NOT NULL,
                    CHECK (remaining_cores >= 0),
                    CHECK (reserved_cores >= 0),
                    CHECK (reserved_cores <= initial_capacity)
                );

                CREATE TABLE IF NOT EXISTS lane_booking_orders (
                    order_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    archer_id TEXT NOT NULL,
                    lane_id TEXT NOT NULL,
                    bow_type TEXT NOT NULL,
                    draw_weight_lbs REAL NOT NULL,
                    distance_m INTEGER NOT NULL,
                    slot_start_utc TEXT NOT NULL,
                    slot_end_utc TEXT NOT NULL,
                    is_peak_slot INTEGER NOT NULL,
                    spans_peak INTEGER NOT NULL,
                    is_high_draw INTEGER NOT NULL DEFAULT 0,
                    cores_deducted INTEGER NOT NULL,
                    remaining_after INTEGER NOT NULL,
                    reserved_after INTEGER NOT NULL DEFAULT 0,
                    available_after INTEGER NOT NULL DEFAULT 0,
                    config_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    diagnostics_json TEXT NOT NULL,
                    candidates_json TEXT NOT NULL DEFAULT '[]',
                    created_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_lane_booking_lane_slot
                    ON lane_booking_orders (lane_id, slot_start_utc, slot_end_utc);
                """
            )
        finally:
            conn.close()

    def journal_mode(self) -> str:
        """Inspect active SQLite journal_mode pragma."""
        with self.read_session() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else ""
