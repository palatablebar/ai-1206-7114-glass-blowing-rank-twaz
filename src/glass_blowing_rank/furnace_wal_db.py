"""SQLite WAL persistence engine for policy versioning and hash-chained journals."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def canonical_json(payload: Any) -> str:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_config_hash(policy_payload: dict[str, Any]) -> str:
    """Compute a stable SHA-256 hex digest for a policy configuration dictionary."""
    return hashlib.sha256(canonical_json(policy_payload).encode("utf-8")).hexdigest()


class StaleVersionConflictError(RuntimeError):
    """Raised when an optimistic-locking write targets an outdated policy version."""

    def __init__(self, expected_version: int, actual_version: int, message: str | None = None) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        detail = (
            message
            or f"Stale policy version: expected v{expected_version}, active is v{actual_version}"
        )
        super().__init__(detail)


class FurnaceWalDb:
    """Thread-safe SQLite WAL storage backing policy snapshots and journal chains."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._is_memory = str(self.db_path) == ":memory:"
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._memory_conn = self._open_raw_connection()
        self._init_schema()

    def _open_raw_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _connect(self) -> sqlite3.Connection:
        if self._is_memory:
            assert self._memory_conn is not None
            return self._memory_conn
        return self._open_raw_connection()

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire a serialized BEGIN IMMEDIATE transaction with automatic commit/rollback."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                if not self._is_memory:
                    conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only style connection under lock for consistent snapshot queries."""
        with self._lock:
            conn = self._connect()
            try:
                yield conn
            finally:
                if not self._is_memory:
                    conn.close()

    def _init_schema(self) -> None:
        with self.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    version INTEGER PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    author TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_active (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (active_version) REFERENCES policy_versions(version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schedule_journal (
                    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL UNIQUE,
                    request_id TEXT NOT NULL,
                    gaffer_name TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    selected_json TEXT NOT NULL,
                    quotas_json TEXT NOT NULL,
                    blocked_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )

    def fetch_active_policy_row(self) -> dict[str, Any] | None:
        """Return the currently active policy metadata and payload, or None if uninitialized."""
        with self.read_conn() as conn:
            row = conn.execute(
                """
                SELECT a.active_version, a.config_hash, a.updated_at,
                       v.policy_json, v.author, v.reason, v.created_at
                FROM policy_active a
                JOIN policy_versions v ON v.version = a.active_version
                WHERE a.singleton_id = 1
                """
            ).fetchone()
            if row is None:
                return None
            return {
                "version": int(row["active_version"]),
                "config_hash": str(row["config_hash"]),
                "updated_at": str(row["updated_at"]),
                "created_at": str(row["created_at"]),
                "author": str(row["author"]),
                "reason": str(row["reason"]),
                "policy": json.loads(row["policy_json"]),
            }

    def fetch_policy_history(self) -> list[dict[str, Any]]:
        """List all persisted policy versions in ascending order."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT version, config_hash, policy_json, author, reason, created_at
                FROM policy_versions
                ORDER BY version ASC
                """
            ).fetchall()
            return [
                {
                    "version": int(r["version"]),
                    "config_hash": str(r["config_hash"]),
                    "policy": json.loads(r["policy_json"]),
                    "author": str(r["author"]),
                    "reason": str(r["reason"]),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]

    def seed_initial_policy(
        self,
        policy_payload: dict[str, Any],
        author: str,
        reason: str,
        timestamp: str,
    ) -> dict[str, Any]:
        """Seed version 1 only when the vault has no active policy yet."""
        with self.immediate_tx() as conn:
            existing = conn.execute(
                "SELECT active_version, config_hash FROM policy_active WHERE singleton_id = 1"
            ).fetchone()
            if existing is not None:
                row = conn.execute(
                    "SELECT policy_json, author, reason, created_at FROM policy_versions WHERE version = ?",
                    (int(existing["active_version"]),),
                ).fetchone()
                return {
                    "version": int(existing["active_version"]),
                    "config_hash": str(existing["config_hash"]),
                    "policy": json.loads(row["policy_json"]),
                    "author": str(row["author"]),
                    "reason": str(row["reason"]),
                    "created_at": str(row["created_at"]),
                    "seeded": False,
                }
            cfg_hash = compute_config_hash(policy_payload)
            payload_str = canonical_json(policy_payload)
            conn.execute(
                """
                INSERT INTO policy_versions (version, config_hash, policy_json, author, reason, created_at)
                VALUES (1, ?, ?, ?, ?, ?)
                """,
                (cfg_hash, payload_str, author, reason, timestamp),
            )
            conn.execute(
                """
                INSERT INTO policy_active (singleton_id, active_version, config_hash, updated_at)
                VALUES (1, 1, ?, ?)
                """,
                (cfg_hash, timestamp),
            )
            return {
                "version": 1,
                "config_hash": cfg_hash,
                "policy": json.loads(payload_str),
                "author": author,
                "reason": reason,
                "created_at": timestamp,
                "seeded": True,
            }

    def commit_policy_with_optimistic_lock(
        self,
        policy_payload: dict[str, Any],
        expected_version: int,
        author: str,
        reason: str,
        timestamp: str,
    ) -> dict[str, Any]:
        """Insert a new policy version only if active_version == expected_version."""
        cfg_hash = compute_config_hash(policy_payload)
        payload_str = canonical_json(policy_payload)
        with self.immediate_tx() as conn:
            active = conn.execute(
                "SELECT active_version, config_hash FROM policy_active WHERE singleton_id = 1"
            ).fetchone()
            if active is None:
                raise StaleVersionConflictError(expected_version, 0, "Policy vault has not been seeded")
            current_ver = int(active["active_version"])
            old_hash = str(active["config_hash"])
            if current_ver != expected_version:
                raise StaleVersionConflictError(expected_version, current_ver)
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_versions").fetchone()
            next_ver = max(current_ver, int(max_row["max_v"])) + 1
            conn.execute(
                """
                INSERT INTO policy_versions (version, config_hash, policy_json, author, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (next_ver, cfg_hash, payload_str, author, reason, timestamp),
            )
            conn.execute(
                """
                UPDATE policy_active
                SET active_version = ?, config_hash = ?, updated_at = ?
                WHERE singleton_id = 1
                """,
                (next_ver, cfg_hash, timestamp),
            )
            return {
                "old_version": current_ver,
                "new_version": next_ver,
                "old_config_hash": old_hash,
                "new_config_hash": cfg_hash,
                "policy": json.loads(payload_str),
            }

    def fetch_version_snapshot(self, target_version: int) -> dict[str, Any] | None:
        """Retrieve a specific historical policy version snapshot."""
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT version, config_hash, policy_json, author, reason, created_at FROM policy_versions WHERE version = ?",
                (target_version,),
            ).fetchone()
            if row is None:
                return None
            return {
                "version": int(row["version"]),
                "config_hash": str(row["config_hash"]),
                "policy": json.loads(row["policy_json"]),
                "author": str(row["author"]),
                "reason": str(row["reason"]),
                "created_at": str(row["created_at"]),
            }

    def append_journal_entry(self, entry: dict[str, Any]) -> int:
        """Append a pre-hashed schedule receipt to SQLite and return its sequence number."""
        with self.immediate_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO schedule_journal (
                    entry_id, request_id, gaffer_name, config_hash, policy_version,
                    selected_json, quotas_json, blocked_json, created_at, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["entry_id"],
                    entry["request_id"],
                    entry["gaffer_name"],
                    entry["config_hash"],
                    entry["policy_version"],
                    canonical_json(entry["selected_slot_ids"]),
                    canonical_json(entry["zone_quotas"]),
                    canonical_json(entry["blocked_slot_ids"]),
                    entry["created_at"],
                    entry["prev_hash"],
                    entry["entry_hash"],
                ),
            )
            return int(cur.lastrowid)

    def fetch_last_journal_tail(self) -> tuple[int, str]:
        """Return (last_seq_no, last_entry_hash) or (0, genesis_zeros) if empty."""
        with self.read_conn() as conn:
            row = conn.execute(
                "SELECT seq_no, entry_hash FROM schedule_journal ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return 0, "0" * 64
            return int(row["seq_no"]), str(row["entry_hash"])

    def fetch_journal_entries(self) -> list[dict[str, Any]]:
        """Return all journal entries ordered by seq_no ascending."""
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT seq_no, entry_id, request_id, gaffer_name, config_hash, policy_version,
                       selected_json, quotas_json, blocked_json, created_at, prev_hash, entry_hash
                FROM schedule_journal
                ORDER BY seq_no ASC
                """
            ).fetchall()
            return [
                {
                    "seq_no": int(r["seq_no"]),
                    "entry_id": str(r["entry_id"]),
                    "request_id": str(r["request_id"]),
                    "gaffer_name": str(r["gaffer_name"]),
                    "config_hash": str(r["config_hash"]),
                    "policy_version": int(r["policy_version"]),
                    "selected_slot_ids": json.loads(r["selected_json"]),
                    "zone_quotas": json.loads(r["quotas_json"]),
                    "blocked_slot_ids": json.loads(r["blocked_json"]),
                    "created_at": str(r["created_at"]),
                    "prev_hash": str(r["prev_hash"]),
                    "entry_hash": str(r["entry_hash"]),
                }
                for r in rows
            ]
