"""Resumable, polite async crawler for PakWheels used-car search pages.

Usage
-----
    python -m carpred.scrape --max-page 20          # small smoke run
    python -m carpred.scrape --max-page 2600        # full marketplace sweep
    python -m carpred.scrape --pages 1-50           # explicit range

Listings are de-duplicated by ``ad_id`` in SQLite (``data/raw/listings.db``),
so the crawl can be stopped and re-run at any time without losing work.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sqlite3
import sys
from datetime import datetime, timezone

import httpx

from . import config
from .parse import parse_search_page

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    ad_id        INTEGER PRIMARY KEY,
    url          TEXT,
    title        TEXT,
    make         TEXT,
    model        TEXT,
    variant      TEXT,
    city         TEXT,
    year         INTEGER,
    mileage_km   INTEGER,
    fuel         TEXT,
    engine_cc    INTEGER,
    transmission TEXT,
    price        INTEGER,
    featured     INTEGER,
    spec_extras  TEXT,
    raw_specs    TEXT,
    page         INTEGER,
    scraped_at   TEXT
);
CREATE TABLE IF NOT EXISTS pages_done (
    page       INTEGER PRIMARY KEY,
    n_listings INTEGER,
    fetched_at TEXT
);
"""

COLS = [
    "ad_id", "url", "title", "make", "model", "variant", "city", "year",
    "mileage_km", "fuel", "engine_cc", "transmission", "price", "featured",
    "spec_extras", "raw_specs", "page", "scraped_at",
]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.RAW_LISTINGS_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def _write_rows(conn: sqlite3.Connection, rows: list[dict], page: int) -> int:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    placeholders = ",".join("?" * len(COLS))
    sql = f"INSERT OR REPLACE INTO listings ({','.join(COLS)}) VALUES ({placeholders})"
    payload = []
    for r in rows:
        r = dict(r)
        r["featured"] = int(bool(r.get("featured")))
        r["page"] = page
        r["scraped_at"] = r.get("scraped_at") or now
        payload.append([r.get(c) for c in COLS])
    conn.executemany(sql, payload)
    conn.execute(
        "INSERT OR REPLACE INTO pages_done (page, n_listings, fetched_at) VALUES (?,?,?)",
        (page, len(rows), now),
    )
    conn.commit()
    return len(rows)


async def _fetch_page(client: httpx.AsyncClient, page: int, sem: asyncio.Semaphore) -> str | None:
    url = f"{config.BASE_SEARCH_URL}?page={page}"
    async with sem:
        for attempt in range(config.MAX_RETRIES):
            try:
                resp = await client.get(url, headers={"User-Agent": random.choice(config.USER_AGENTS)})
                if resp.status_code == 200:
                    return resp.text
                if resp.status_code in (301, 302, 303, 307, 308) or resp.status_code == 404:
                    return None  # past the pagination ceiling
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(config.RETRY_BACKOFF_SEC * (attempt + 1) + random.random())
                    continue
                return None
            except (httpx.TimeoutException, httpx.TransportError):
                await asyncio.sleep(config.RETRY_BACKOFF_SEC * (attempt + 1) + random.random())
        return None
    await asyncio.sleep(0)  # unreachable, keeps linters calm
    return None


async def crawl(pages: list[int], concurrency: int, delay: float, resume: bool) -> None:
    """Crawl in sequential batches so we can stop at the pagination ceiling."""
    conn = _connect()
    done: set[int] = set()
    if resume:
        done = {r[0] for r in conn.execute("SELECT page FROM pages_done")}

    todo = [p for p in pages if p not in done]
    if done:
        print(f"[resume] {len(done)} pages already done; {len(todo)} to fetch")
    if not todo:
        print("Nothing to fetch.")
        _final_report(conn)
        return

    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    started = datetime.now(timezone.utc)
    total_new = 0
    batch_size = max(concurrency * 5, 25)
    empty_batches = 0
    STOP_AFTER_EMPTY_BATCHES = 2  # two fully-empty batches -> ceiling reached

    async with httpx.AsyncClient(
        http2=True,
        timeout=config.REQUEST_TIMEOUT_SEC,
        follow_redirects=False,
        limits=httpx.Limits(max_connections=concurrency * 2,
                            max_keepalive_connections=concurrency),
        headers={"Accept-Language": "en-US,en;q=0.9"},
    ) as client:

        async def handle(p: int) -> int:
            nonlocal total_new
            html = await _fetch_page(client, p, sem)
            await asyncio.sleep(delay + random.random() * config.REQUEST_JITTER_SEC)
            rows = parse_search_page(html) if html else []
            async with lock:
                n = _write_rows(conn, rows, p)
                total_new += n
                if p % 25 == 0 or n == 0:
                    elapsed = max((datetime.now(timezone.utc) - started).total_seconds(), 1)
                    print(f"  page {p:>5} -> {n:>3} rows | total {total_new:>7} "
                          f"({total_new/elapsed:.1f} rows/s)", flush=True)
            return n

        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            results = await asyncio.gather(*(handle(p) for p in batch))
            if sum(results) == 0:
                empty_batches += 1
                if empty_batches >= STOP_AFTER_EMPTY_BATCHES:
                    print(f"Reached pagination ceiling near page {batch[-1]}; stopping.")
                    break
            else:
                empty_batches = 0

    _final_report(conn)
    conn.close()


def _final_report(conn: sqlite3.Connection) -> None:
    total = conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
    pages = conn.execute("SELECT COUNT(*) FROM pages_done").fetchone()[0]
    pages_with_data = conn.execute("SELECT COUNT(*) FROM pages_done WHERE n_listings>0").fetchone()[0]
    print("\n=== crawl summary ===")
    print(f"pages fetched : {pages} ({pages_with_data} with listings)")
    print(f"unique listings: {total}")
    print(f"db             : {config.RAW_LISTINGS_DB}")


def export_jsonl(conn: sqlite3.Connection | None = None) -> int:
    own = conn is None
    conn = conn or _connect()
    conn.row_factory = sqlite3.Row
    n = 0
    with open(config.RAW_LISTINGS_JSONL, "w", encoding="utf-8") as f:
        for row in conn.execute("SELECT * FROM listings"):
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            n += 1
    if own:
        conn.close()
    return n


def _parse_pages(spec: str | None, max_page: int) -> list[int]:
    if not spec:
        return list(range(1, max_page + 1))
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Crawl PakWheels used-car search pages.")
    ap.add_argument("--pages", help="e.g. 1-50 or 1,5,9 (overrides --max-page)")
    ap.add_argument("--max-page", type=int, default=20, help="crawl pages 1..max-page")
    ap.add_argument("--concurrency", type=int, default=config.CONCURRENCY)
    ap.add_argument("--delay", type=float, default=config.REQUEST_DELAY_SEC)
    ap.add_argument("--no-resume", action="store_true", help="re-fetch pages already done")
    args = ap.parse_args(argv)

    pages = _parse_pages(args.pages, args.max_page)
    print(f"Crawling {len(pages)} pages (concurrency={args.concurrency}, delay={args.delay}s)")
    asyncio.run(crawl(pages, args.concurrency, args.delay, resume=not args.no_resume))
    n = export_jsonl()
    print(f"exported {n} rows -> {config.RAW_LISTINGS_JSONL}")


if __name__ == "__main__":
    sys.exit(main())
