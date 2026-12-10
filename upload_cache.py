"""One-off: copy the local repository cache (tech-cache.db / .json) into the shared Postgres cache.

    python upload_cache.py [local cache path]

The connection string comes from TECH_CACHE_URL (environment, .env or .streamlit/secrets.toml) and is never
printed. Existing shared rows are only overwritten when the local copy is newer, so teammates' data is safe.
Safe to re-run.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import closing

import analyzer

BATCH = 200


def main() -> int:
    local_path = sys.argv[1] if len(sys.argv) > 1 else analyzer.CACHE_FILE
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.getenv("TECH_CACHE_URL"):
        try:
            import streamlit as st
            url = st.secrets.get("TECH_CACHE_URL")
            if isinstance(url, str) and url.strip():
                os.environ["TECH_CACHE_URL"] = url.strip()
        except Exception:  # noqa: BLE001 - no secrets file
            pass
    url = os.getenv("TECH_CACHE_URL", "")
    if not url.lower().startswith(analyzer.Cache.SHARED_PREFIXES):
        print("TECH_CACHE_URL is not set to a postgres:// or postgresql:// connection string.")
        return 1

    local = analyzer.Cache(local_path)
    if local.shared:
        print("The local cache path must be a file, not the shared database.")
        return 1
    entries = {k: v for k, v in local.data.items() if isinstance(v, dict) and not v.get("error")}
    print(f"Local cache: {len(entries)} entries from {local_path}")
    if not entries:
        return 0

    shared = analyzer.Cache(url)
    if not shared.shared:
        print("Could not connect to the shared database (check the connection string and psycopg install).")
        return 1
    sent = 0
    with closing(shared._connect_shared()) as conn, conn:
        with conn.cursor() as cur:
            items = list(entries.items())
            for start in range(0, len(items), BATCH):
                rows = [(k, json.dumps(v, separators=(",", ":"))) for k, v in items[start:start + BATCH]]
                cur.executemany(
                    f"INSERT INTO {shared.SHARED_TABLE} (key, value) VALUES (%s, %s::jsonb) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now() "
                    f"WHERE coalesce({shared.SHARED_TABLE}.value->>'cache_refreshed_at', '') "
                    "< coalesce(EXCLUDED.value->>'cache_refreshed_at', '')", rows)
                sent += len(rows)
                print(f"  processed {sent}/{len(items)}", end="\r", flush=True)
    with closing(shared._connect_shared()) as conn:
        total = conn.execute(f"SELECT count(*) FROM {shared.SHARED_TABLE}").fetchone()[0]
    print(f"\nDone. The shared table now holds {total} rows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
