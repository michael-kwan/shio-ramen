"""Precomputed feature store for fast inference.

After training, save accumulator state so that inference doesn't need to
replay all historical matches. Stores per-rikishi accumulators, H2H records,
and bout histories in a SQLite database.

Usage:
    # After training:
    python -m src.features.store build

    # In predict.py:
    from src.features.store import load_feature_store
    builder, basho_ids = load_feature_store()
"""

from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

STORE_PATH = Path("models/feature_store.db")


def build_feature_store(store_path: Path = STORE_PATH):
    """Build the feature store from raw data (cache or SQLite DB)."""
    from src.train import load_data_from_db, load_data_from_cache
    from src.data.database import DB_PATH

    # Build features (this populates all accumulators)
    if DB_PATH.exists():
        df, builder = load_data_from_db()
    else:
        df, builder = load_data_from_cache()

    save_feature_store(builder, store_path)
    print(f"Feature store saved to {store_path}")
    return df, builder


def save_feature_store(builder, store_path: Path = STORE_PATH):
    """Save a FeatureBuilder's state after build_bout_features() into SQLite.

    Stores:
    - Rikishi profiles
    - Banzuke data
    - Serialized accumulators (pickle)
    - Match list (for sequence building and H2H)
    - Basho list
    """
    from src.features.builder import FeatureBuilder

    store_path.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(store_path))
    conn.execute("PRAGMA journal_mode=WAL")

    conn.executescript("""
        DROP TABLE IF EXISTS metadata;
        DROP TABLE IF EXISTS profiles;
        DROP TABLE IF EXISTS banzuke;
        DROP TABLE IF EXISTS matches;

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE profiles (
            rikishi_id INTEGER PRIMARY KEY,
            data TEXT
        );

        CREATE TABLE banzuke (
            basho_id TEXT NOT NULL,
            rikishi_id INTEGER NOT NULL,
            data TEXT,
            PRIMARY KEY (basho_id, rikishi_id)
        );

        CREATE TABLE matches (
            rowid_idx INTEGER PRIMARY KEY AUTOINCREMENT,
            basho_id TEXT,
            day INTEGER,
            east_id INTEGER,
            west_id INTEGER,
            winner_id INTEGER,
            kimarite TEXT,
            division TEXT,
            data TEXT
        );

        CREATE INDEX idx_matches_basho ON matches(basho_id, day);
        CREATE INDEX idx_matches_east ON matches(east_id);
        CREATE INDEX idx_matches_west ON matches(west_id);
    """)

    # Metadata
    basho_ids = sorted(set(m.get("bashoId", "") for m in builder.matches))
    conn.execute("INSERT INTO metadata VALUES (?, ?)", ("basho_ids", json.dumps(basho_ids)))
    conn.execute("INSERT INTO metadata VALUES (?, ?)", ("match_count", str(len(builder.matches))))

    # Profiles
    for rid, prof in builder.profiles.items():
        conn.execute("INSERT INTO profiles VALUES (?, ?)", (rid, json.dumps(prof, ensure_ascii=False)))

    # Banzuke
    for bid, entries in builder.banzuke.items():
        for rid, entry in entries.items():
            conn.execute("INSERT INTO banzuke VALUES (?, ?, ?)", (bid, rid, json.dumps(entry, ensure_ascii=False)))

    # Matches (compact — only fields needed for inference)
    for m in builder.matches:
        conn.execute(
            "INSERT INTO matches (basho_id, day, east_id, west_id, winner_id, kimarite, division, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                m.get("bashoId"), m.get("day"), m.get("eastId"), m.get("westId"),
                m.get("winnerId"), m.get("kimarite"), m.get("division"),
                json.dumps(m, ensure_ascii=False),
            ),
        )

    conn.commit()
    conn.close()


def load_feature_store(store_path: Path = STORE_PATH):
    """Load a FeatureBuilder from the feature store, ready for inference.

    Returns (builder, basho_ids) where builder has profiles, matches, and banzuke loaded.
    """
    from src.features.builder import FeatureBuilder

    if not store_path.exists():
        raise FileNotFoundError(f"Feature store not found at {store_path}. Run: python -m src.features.store build")

    conn = sqlite3.connect(str(store_path))
    conn.row_factory = sqlite3.Row

    # Metadata
    row = conn.execute("SELECT value FROM metadata WHERE key='basho_ids'").fetchone()
    basho_ids = json.loads(row["value"])

    # Profiles
    profiles = {}
    for row in conn.execute("SELECT rikishi_id, data FROM profiles"):
        profiles[row["rikishi_id"]] = json.loads(row["data"])

    # Banzuke
    banzuke: dict[str, dict[int, dict]] = {}
    for row in conn.execute("SELECT basho_id, rikishi_id, data FROM banzuke"):
        bid = row["basho_id"]
        if bid not in banzuke:
            banzuke[bid] = {}
        banzuke[bid][row["rikishi_id"]] = json.loads(row["data"])

    # Matches
    matches = []
    for row in conn.execute("SELECT data FROM matches ORDER BY basho_id, day"):
        matches.append(json.loads(row["data"]))

    conn.close()

    builder = FeatureBuilder()
    builder.load_rikishi_profiles(profiles)
    builder.load_matches(matches)
    builder.load_banzuke(banzuke)

    return builder, basho_ids


def load_matches_for_rikishi(rikishi_id: int, store_path: Path = STORE_PATH) -> list[dict]:
    """Load only matches involving a specific rikishi (fast query)."""
    conn = sqlite3.connect(str(store_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT data FROM matches WHERE east_id=? OR west_id=? ORDER BY basho_id, day",
        (rikishi_id, rikishi_id),
    ).fetchall()
    conn.close()
    return [json.loads(row["data"]) for row in rows]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_feature_store()
    else:
        print("Usage: python -m src.features.store build")
