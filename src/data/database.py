"""SQLite database for sumo data. Provides fast queryable storage
that can be incrementally updated without re-fetching from the API."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "sumo.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: sqlite3.Connection):
    """Create tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS rikishi (
            id INTEGER PRIMARY KEY,
            shikona_en TEXT,
            shikona_jp TEXT,
            birth_date TEXT,
            height REAL,
            weight REAL,
            heya TEXT,
            debut TEXT,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS banzuke (
            basho_id TEXT NOT NULL,
            division TEXT NOT NULL,
            rikishi_id INTEGER NOT NULL,
            side TEXT,          -- east/west
            rank TEXT,
            rank_value INTEGER,
            raw_json TEXT,
            PRIMARY KEY (basho_id, division, rikishi_id)
        );

        CREATE TABLE IF NOT EXISTS match (
            basho_id TEXT NOT NULL,
            day INTEGER NOT NULL,
            east_id INTEGER NOT NULL,
            west_id INTEGER NOT NULL,
            winner_id INTEGER,
            kimarite TEXT,
            division TEXT,
            east_shikona TEXT,
            west_shikona TEXT,
            raw_json TEXT,
            PRIMARY KEY (basho_id, day, east_id, west_id)
        );

        CREATE INDEX IF NOT EXISTS idx_match_east ON match(east_id);
        CREATE INDEX IF NOT EXISTS idx_match_west ON match(west_id);
        CREATE INDEX IF NOT EXISTS idx_match_basho ON match(basho_id);
        CREATE INDEX IF NOT EXISTS idx_banzuke_basho ON banzuke(basho_id);
        CREATE INDEX IF NOT EXISTS idx_banzuke_rikishi ON banzuke(rikishi_id);
    """)
    conn.commit()


def upsert_rikishi(conn: sqlite3.Connection, profile: dict):
    """Insert or update a rikishi profile."""
    conn.execute("""
        INSERT OR REPLACE INTO rikishi (id, shikona_en, shikona_jp, birth_date, height, weight, heya, debut, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        profile.get("id"),
        profile.get("shikonaEn"),
        profile.get("shikonaJp"),
        profile.get("birthDate"),
        profile.get("height"),
        profile.get("weight"),
        profile.get("heya"),
        profile.get("debut"),
        json.dumps(profile, ensure_ascii=False),
    ))


def upsert_banzuke_entry(conn: sqlite3.Connection, basho_id: str, division: str, side: str, entry: dict):
    """Insert or update a banzuke entry."""
    rid = entry.get("rikishiID") or entry.get("rikishi_id")
    if not rid:
        return
    conn.execute("""
        INSERT OR REPLACE INTO banzuke (basho_id, division, rikishi_id, side, rank, rank_value, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        basho_id, division, int(rid), side,
        entry.get("rank"), entry.get("rankValue"),
        json.dumps(entry, ensure_ascii=False),
    ))


def upsert_match(conn: sqlite3.Connection, match: dict):
    """Insert or update a match record."""
    conn.execute("""
        INSERT OR REPLACE INTO match
            (basho_id, day, east_id, west_id, winner_id, kimarite, division, east_shikona, west_shikona, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        match.get("bashoId"),
        match.get("day"),
        match.get("eastId"),
        match.get("westId"),
        match.get("winnerId"),
        match.get("kimarite"),
        match.get("division"),
        match.get("eastShikona"),
        match.get("westShikona"),
        json.dumps(match, ensure_ascii=False),
    ))


def import_from_cache(cache_dir: Path, db_path: Path = DB_PATH):
    """Import all data from JSON cache files into SQLite."""
    conn = get_connection(db_path)
    init_db(conn)

    # Import banzuke
    count = 0
    for f in sorted(cache_dir.glob("api_basho_*_banzuke_*")):
        data = json.loads(f.read_text())
        if not isinstance(data, dict):
            continue
        bid = data.get("bashoId", "")
        if not bid:
            continue
        division = data.get("division", "Makuuchi")
        for side in ("east", "west"):
            for entry in data.get(side, []):
                upsert_banzuke_entry(conn, bid, division, side, entry)
                count += 1
    conn.commit()
    print(f"  Imported {count} banzuke entries")

    # Import profiles
    count = 0
    for f in cache_dir.glob("api_rikishi_*"):
        if "matches" in f.name or "banzuke" in f.name or "rikishis" in f.name:
            continue
        data = json.loads(f.read_text())
        if isinstance(data, dict) and "id" in data:
            upsert_rikishi(conn, data)
            count += 1
    conn.commit()
    print(f"  Imported {count} rikishi profiles")

    # Import matches
    count = 0
    seen = set()
    for f in sorted(cache_dir.glob("api_rikishi_*_matches_*")):
        data = json.loads(f.read_text())
        records = data.get("records", []) if isinstance(data, dict) else data
        for m in records:
            key = (m.get("bashoId"), m.get("day"), m.get("eastId"), m.get("westId"))
            if key not in seen:
                seen.add(key)
                upsert_match(conn, m)
                count += 1
    conn.commit()
    print(f"  Imported {count} unique matches")

    conn.close()
    print(f"Database saved to {db_path}")


def load_profiles(conn: sqlite3.Connection) -> dict[int, dict]:
    """Load all rikishi profiles as dicts."""
    rows = conn.execute("SELECT id, raw_json FROM rikishi").fetchall()
    return {row["id"]: json.loads(row["raw_json"]) for row in rows}


def load_matches(conn: sqlite3.Connection) -> list[dict]:
    """Load all matches sorted by basho and day."""
    rows = conn.execute(
        "SELECT raw_json FROM match ORDER BY basho_id, day"
    ).fetchall()
    return [json.loads(row["raw_json"]) for row in rows]


def load_banzuke(conn: sqlite3.Connection) -> dict[str, dict[int, dict]]:
    """Load banzuke as {basho_id: {rikishi_id: entry_dict}}."""
    rows = conn.execute("SELECT basho_id, rikishi_id, raw_json FROM banzuke").fetchall()
    banzuke: dict[str, dict[int, dict]] = {}
    for row in rows:
        bid = row["basho_id"]
        if bid not in banzuke:
            banzuke[bid] = {}
        banzuke[bid][row["rikishi_id"]] = json.loads(row["raw_json"])
    return banzuke


def get_rikishi_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM rikishi").fetchone()[0]


def get_match_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM match").fetchone()[0]


def get_basho_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(DISTINCT basho_id) FROM banzuke").fetchone()[0]


if __name__ == "__main__":
    cache = Path(__file__).parent / "cache"
    print("Importing JSON cache into SQLite...")
    import_from_cache(cache)
