"""SQLite persistence layer for the youth hockey coach portal."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

DB_PATH = Path(__file__).parent / "coach_portal.db"

PLAYER_COLUMNS = [
    "player_name",
    "goals",
    "assists",
    "puck_tracking_kpi",
    "puck_protection_kpi",
]


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS players (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                goals INTEGER NOT NULL DEFAULT 0,
                assists INTEGER NOT NULL DEFAULT 0,
                puck_tracking_kpi REAL NOT NULL DEFAULT 0.0,
                puck_protection_kpi REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS game_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_log TEXT NOT NULL,
                processed_summary TEXT,
                created_at TEXT NOT NULL
            )
            """
        )


def get_player_registry() -> pd.DataFrame:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                player_name AS Player,
                goals AS Goals,
                assists AS Assists,
                puck_tracking_kpi AS "Puck Tracking KPI",
                puck_protection_kpi AS "Puck Protection KPI"
            FROM players
            ORDER BY player_name COLLATE NOCASE
            """
        ).fetchall()

    if not rows:
        return pd.DataFrame(
            columns=[
                "Player",
                "Goals",
                "Assists",
                "Puck Tracking KPI",
                "Puck Protection KPI",
            ]
        )

    return pd.DataFrame([dict(row) for row in rows])


def upsert_player_stats(player_stats: dict[str, Any]) -> None:
    name = str(player_stats.get("player_name", "")).strip()
    if not name:
        return

    goals = max(0, int(player_stats.get("goals", 0) or 0))
    assists = max(0, int(player_stats.get("assists", 0) or 0))
    puck_tracking = _clamp_kpi(player_stats.get("puck_tracking_kpi", 0))
    puck_protection = _clamp_kpi(player_stats.get("puck_protection_kpi", 0))
    timestamp = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO players (
                player_name,
                goals,
                assists,
                puck_tracking_kpi,
                puck_protection_kpi,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(player_name) DO UPDATE SET
                goals = players.goals + excluded.goals,
                assists = players.assists + excluded.assists,
                puck_tracking_kpi = excluded.puck_tracking_kpi,
                puck_protection_kpi = excluded.puck_protection_kpi,
                updated_at = excluded.updated_at
            """,
            (name, goals, assists, puck_tracking, puck_protection, timestamp),
        )


def save_game_log(raw_log: str, processed_summary: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO game_logs (raw_log, processed_summary, created_at)
            VALUES (?, ?, ?)
            """,
            (raw_log, processed_summary, timestamp),
        )


def _clamp_kpi(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(100.0, round(numeric, 1)))
