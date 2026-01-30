"""Bulk data download script: fetches Makuuchi and Juryo rikishi and match data."""

from __future__ import annotations

import argparse
from datetime import datetime

from tqdm import tqdm

from src.data.api_client import SumoAPIClient

# Basho are held in months 1,3,5,7,9,11
BASHO_MONTHS = [1, 3, 5, 7, 9, 11]


def generate_basho_ids(start_year: int = 2000, end_year: int | None = None) -> list[str]:
    if end_year is None:
        end_year = datetime.now().year
    ids = []
    for year in range(start_year, end_year + 1):
        for month in BASHO_MONTHS:
            basho_id = f"{year}{month:02d}"
            # Don't include future basho
            if int(basho_id) <= int(datetime.now().strftime("%Y%m")):
                ids.append(basho_id)
    return ids


def scrape_all(start_year: int = 2000, end_year: int | None = None, divisions: list[str] | None = None):
    client = SumoAPIClient()

    if divisions is None:
        divisions = ["Makuuchi", "Juryo"]

    # 1. Fetch all basho banzuke to identify rikishi
    basho_ids = generate_basho_ids(start_year, end_year)
    print(f"Fetching banzuke for {len(basho_ids)} basho, divisions: {divisions}...")

    rikishi_ids: set[int] = set()
    for basho_id in tqdm(basho_ids, desc="Banzuke"):
        for division in divisions:
            try:
                banzuke = client.get_basho_banzuke(basho_id, division)
                if isinstance(banzuke, dict):
                    for entry in banzuke.get("east", []) + banzuke.get("west", []):
                        rid = entry.get("rikishiID") or entry.get("rikishi_id")
                        if rid:
                            rikishi_ids.add(int(rid))
            except Exception as e:
                print(f"  Skipping {basho_id}/{division}: {e}")

    print(f"Found {len(rikishi_ids)} unique rikishi across {', '.join(divisions)}")

    # 2. Fetch rikishi profiles
    print("Fetching rikishi profiles...")
    for rid in tqdm(sorted(rikishi_ids), desc="Profiles"):
        try:
            client.get_rikishi(rid)
        except Exception as e:
            print(f"  Skipping rikishi {rid}: {e}")

    # 3. Fetch match histories
    print("Fetching match histories...")
    for rid in tqdm(sorted(rikishi_ids), desc="Matches"):
        try:
            skip = 0
            while True:
                data = client.get_rikishi_matches(rid, limit=1000, skip=skip)
                records = data.get("records", []) if isinstance(data, dict) else data
                if not records or len(records) == 0:
                    break
                skip += 1000
                if len(records) < 1000:
                    break
        except Exception as e:
            print(f"  Skipping matches for rikishi {rid}: {e}")

    client.close()
    print("Done!")


def main():
    parser = argparse.ArgumentParser(description="Scrape sumo data from sumo-api.com")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--divisions", nargs="+", default=["Makuuchi", "Juryo"],
                        help="Divisions to scrape (default: Makuuchi Juryo)")
    args = parser.parse_args()
    scrape_all(args.start_year, args.end_year, args.divisions)


if __name__ == "__main__":
    main()
