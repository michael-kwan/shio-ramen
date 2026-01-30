"""Sumo API client with local JSON caching and rate limiting."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx

BASE_URL = "https://sumo-api.com"
CACHE_DIR = Path(__file__).parent / "cache"
MIN_REQUEST_INTERVAL = 1.0  # seconds between requests


class SumoAPIClient:
    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request_time = 0.0
        self._client = httpx.Client(base_url=BASE_URL, timeout=30.0)

    def _cache_path(self, endpoint: str, params: dict | None = None) -> Path:
        key = endpoint + (json.dumps(params, sort_keys=True) if params else "")
        h = hashlib.sha256(key.encode()).hexdigest()[:16]
        safe_name = endpoint.strip("/").replace("/", "_")
        return self.cache_dir / f"{safe_name}_{h}.json"

    def _rate_limit(self):
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)
        self._last_request_time = time.monotonic()

    def get(self, endpoint: str, params: dict | None = None) -> dict | list:
        cache_file = self._cache_path(endpoint, params)
        if cache_file.exists():
            return json.loads(cache_file.read_text())

        self._rate_limit()
        resp = self._client.get(endpoint, params=params)
        resp.raise_for_status()
        data = resp.json()
        cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        return data

    def get_all_pages(self, endpoint: str, limit: int = 100) -> list:
        """Fetch all pages from a paginated endpoint."""
        all_records = []
        skip = 0
        while True:
            data = self.get(endpoint, params={"limit": limit, "skip": skip})
            records = data.get("records", data) if isinstance(data, dict) else data
            if not records:
                break
            all_records.extend(records)
            if isinstance(data, dict) and len(records) < data.get("limit", limit):
                break
            skip += limit
        return all_records

    # --- Convenience methods ---

    def get_rikishi_list(self, limit: int = 1000, skip: int = 0) -> dict:
        return self.get("/api/rikishis", params={"limit": limit, "skip": skip})

    def get_rikishi(self, rikishi_id: int) -> dict:
        return self.get(f"/api/rikishi/{rikishi_id}")

    def get_rikishi_matches(self, rikishi_id: int, limit: int = 1000, skip: int = 0) -> dict:
        return self.get(
            f"/api/rikishi/{rikishi_id}/matches",
            params={"limit": limit, "skip": skip},
        )

    def get_basho_banzuke(self, basho_id: str, division: str = "Makuuchi") -> dict:
        return self.get(f"/api/basho/{basho_id}/banzuke/{division}")

    def get_head_to_head(self, rikishi_id: int, opponent_id: int) -> dict:
        return self.get(f"/api/rikishi/{rikishi_id}/matches/{opponent_id}")

    def search_rikishi(self, name: str) -> list:
        """Search for rikishi by shikonaEn (ring name)."""
        data = self.get("/api/rikishis", params={"shikonaEn": name, "limit": 10})
        return data.get("records", []) if isinstance(data, dict) else data

    def close(self):
        self._client.close()
