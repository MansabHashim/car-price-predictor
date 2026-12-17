"""Enrich listings with detail-page fields that matter for price.

Adds, per ``ad_id``: registered city, colour, assembly (Local/Imported),
body type, and a set of car features (alloy wheels, sunroof, airbags...).

Modes
-----
    python -m carpred.enrich --per-model 6        # fast stratified sample
    python -m carpred.enrich                      # everything pending (polite)
    python -m carpred.enrich --proxy-file px.txt  # fan out across proxies

PakWheels sits behind Cloudflare, which temporarily bans an IP (HTTP 429 /
Error 1015) if pushed too hard. This crawler therefore:
  * owns a **token-bucket rate limiter** (start low, ramp gently while healthy),
  * **pauses all workers** when any 429 arrives and honours ``Retry-After``,
  * **halves the rate** on every block, so it self-throttles to a safe speed,
  * is fully **resumable** (only ad_ids missing from ``enrichment`` are fetched).

With ``--proxy-file`` each proxy is a separate IP/worker pool so aggregate
throughput scales with the number of proxies.
"""
from __future__ import annotations

import argparse
import asyncio
import random
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone

import httpx
import numpy as np
from selectolax.lexbor import LexborHTMLParser

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS enrichment (
    ad_id          INTEGER PRIMARY KEY,
    registered_in  TEXT,
    color          TEXT,
    assembly       TEXT,
    body_type      TEXT,
    feature_count  INTEGER,
    features       TEXT,
    has_alloy      INTEGER,
    has_sunroof    INTEGER,
    has_airbags    INTEGER,
    has_ac         INTEGER,
    has_power_steer INTEGER,
    enriched_at    TEXT
);
"""

_KEY_FLAGS = {
    "has_alloy": ("alloy",),
    "has_sunroof": ("sunroof",),
    "has_airbags": ("airbag", "air bag"),
    "has_ac": ("air conditioning", "climate control", "a/c"),
    "has_power_steer": ("power steering",),
}
COLS = ["ad_id", "registered_in", "color", "assembly", "body_type",
        "feature_count", "features", "has_alloy", "has_sunroof",
        "has_airbags", "has_ac", "has_power_steer", "enriched_at"]


def _clean(s: str | None) -> str | None:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def parse_detail(html: str) -> dict:
    tree = LexborHTMLParser(html)
    out: dict = {}
    specs: dict[str, str] = {}
    pending = None
    for li in tree.css("ul#scroll_car_detail > li"):
        is_key = li.attributes.get("class", "") == "ad-data"
        text = _clean(li.text())
        if is_key:
            pending = text
        elif pending:
            specs[pending] = text
            pending = None
    out["registered_in"] = specs.get("Registered In")
    out["color"] = specs.get("Color")
    out["assembly"] = specs.get("Assembly")
    out["body_type"] = specs.get("Body Type")

    features = []
    for li in tree.css("ul.car-feature-list li"):
        img = li.css_first("img.feature-icon")
        name = (img.attributes.get("alt") if img else None) or _clean(li.text())
        if name:
            features.append(name)
    features = list(dict.fromkeys(features))
    out["features"] = "|".join(features)
    out["feature_count"] = len(features)
    low = " ".join(features).lower()
    for flag, needles in _KEY_FLAGS.items():
        out[flag] = int(any(n in low for n in needles))
    return out


def _load_proxies(arg: str | None, path: str | None) -> list[str]:
    items: list[str] = []
    if path:
        with open(path, encoding="utf-8") as f:
            items += [ln.strip() for ln in f if ln.strip()]
    if arg:
        items += [p.strip() for p in re.split(r"[,\s]+", arg) if p.strip()]
    out = []
    for p in items:
        if not re.match(r"^[a-z0-9]+://", p, re.I):
            p = "http://" + p
        out.append(p)
    return out


class SafeRate:
    """Shared rate limiter + global pause, ban-aware.

    Workers call ``wait()`` before each request; on a 429 one worker calls
    ``blocked(retry_after)`` which pauses *everyone* for the server's cooldown
    and permanently lowers the rate for this run.
    """

    def __init__(self, rate: float, max_rate: float, min_rate: float = 1.5):
        self.rate = rate
        self.max_rate = max_rate
        self.min_rate = min_rate
        self._next = time.monotonic()
        self._pause_until = time.monotonic()          # start immediately
        self._lock = asyncio.Lock()
        self._ok = 0
        self._blocks = 0
        self._last_ramp = time.monotonic()

    async def wait(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                pause_left = self._pause_until - now
                if pause_left > 0:
                    wait_for = min(pause_left, 10.0)
                    slot = None
                else:
                    self._next = max(now, self._next)
                    wait_for = self._next - now
                    slot = self._next
                    self._next += 1.0 / self.rate
            if slot is not None:
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
                return
            await asyncio.sleep(wait_for)

    async def ok(self) -> None:
        async with self._lock:
            self._ok += 1
            # ramp only after a healthy stretch (>=30s since last ramp, no blocks)
            now = time.monotonic()
            if self._ok % 50 == 0 and now - self._last_ramp >= 30 and self._blocks == 0:
                self.rate = min(self.max_rate, self.rate * 1.08)
                self._last_ramp = now

    async def blocked(self, retry_after: float | None) -> None:
        async with self._lock:
            self._blocks += 1
            self._ok = 0
            wait_s = max(retry_after or 30.0, 5.0)
            self._pause_until = max(self._pause_until, time.monotonic() + wait_s)
            self.rate = max(self.min_rate, self.rate * 0.5)
            self._last_ramp = time.monotonic() + 30  # don't ramp back immediately
            self._next = self._pause_until

    @property
    def stats(self):
        return self.rate, self._ok, self._blocks


async def _fetch(client, url: str, rl: SafeRate, tries: int = 5,
                 fast_fail: bool = False) -> str | None:
    """Fetch one detail page with ban-aware retries. Returns html/''/None."""
    for _ in range(tries):
        await rl.wait()
        try:
            r = await client.get(url, headers={"User-Agent": random.choice(config.USER_AGENTS)})
        except (httpx.TimeoutException, httpx.TransportError):
            if not fast_fail:
                await asyncio.sleep(1.0 + random.random())
            continue
        if r.status_code == 200:
            await rl.ok()
            return r.text
        if r.status_code in (404, 410):
            return ""
        if r.status_code == 429:
            ra = None
            try:
                ra = float(r.headers.get("retry-after", ""))
            except (TypeError, ValueError):
                ra = None
            await rl.blocked(ra)
            continue
        await asyncio.sleep(1.0 + random.random())
    return None


async def enrich(limit: int | None, concurrency: int, per_model: int | None,
                 proxies: list[str] | None, start_rps: float, max_rps: float,
                 workers_per_proxy: int = 8, rotate_proxy: str | None = None,
                 direct: bool = False) -> None:
    conn = sqlite3.connect(config.RAW_LISTINGS_DB)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.commit()

    rows = conn.execute(
        """SELECT l.ad_id, l.url, l.make, l.model FROM listings l
           LEFT JOIN enrichment e ON e.ad_id = l.ad_id
           WHERE e.ad_id IS NULL AND l.url IS NOT NULL"""
    ).fetchall()

    if per_model:
        import pandas as pd
        frame = pd.DataFrame(rows, columns=["ad_id", "url", "make", "model"])
        frame["_r"] = np.random.default_rng(42).random(len(frame))
        picked = (frame.sort_values("_r").groupby(["make", "model"], sort=False)
                       .head(per_model).drop(columns="_r"))
        rows = list(picked[["ad_id", "url"]].itertuples(index=False, name=None))
        print(f"Stratified sample: up to {per_model}/model -> {len(rows)} listings", flush=True)

    if limit:
        rows = rows[:limit]
    if not rows:
        print("All listings already enriched.")
        return
    rows = [(r[0], r[1]) for r in rows]

    proxies = proxies or []
    started = datetime.now(timezone.utc)
    total = len(rows)
    stats = {"done": 0, "specs": 0, "fail": 0}
    lock = asyncio.Lock()
    queue: asyncio.Queue = asyncio.Queue()
    for r in rows:
        queue.put_nowait(r)

    # --- Rotating-gateway mode -------------------------------------------
    # A rotating proxy gateway (e.g. Webshare) hands out a random exit IP per
    # *connection* and sticks to it while the connection lives. Many exits are
    # blocked by PakWheels/Cloudflare, so each worker keeps a persistent
    # connection; when its IP gets blocked it drops the connection, opens a
    # fresh one (new IP) and retries the same listing. Once a worker finds a
    # clean exit IP it reuses it for many listings.
    if rotate_proxy:
        max_attempts = 30
        rot_stats = {"swaps": 0, "blocks": 0, "timeouts": 0}

        def new_rot_client() -> httpx.AsyncClient:
            return httpx.AsyncClient(
                proxy=rotate_proxy, http2=False,
                timeout=httpx.Timeout(15.0, connect=8.0),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
                headers={
                    "User-Agent": random.choice(config.USER_AGENTS),
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )

        async def fetch_sticky(client, url: str) -> tuple[str, str | None]:
            try:
                r = await client.get(url)
            except (httpx.TimeoutException, httpx.TransportError):
                return "fail", None
            if r.status_code == 200:
                body = r.text
                if "scroll_car_detail" in body or "car-feature-list" in body:
                    return "ok", body
                return "blocked", None
            if r.status_code in (403, 429):
                return "blocked", None
            if r.status_code in (404, 410):
                return "gone", ""
            return "fail", None

        async def store(ad_id: int, html: str | None) -> None:
            data = parse_detail(html) if html else {}
            rec = {"ad_id": ad_id,
                   "enriched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   **{k: data.get(k) for k in COLS if k not in ("ad_id", "enriched_at")}}
            async with lock:
                stats["done"] += 1
                if html is None:
                    stats["fail"] += 1
                else:
                    conn.execute(
                        f"INSERT OR REPLACE INTO enrichment ({','.join(COLS)}) "
                        f"VALUES ({','.join('?' * len(COLS))})",
                        [rec.get(c) for c in COLS],
                    )
                    if data.get("assembly"):
                        stats["specs"] += 1
                    if stats["done"] % 25 == 0:
                        conn.commit()
                if stats["done"] % 100 == 0 or stats["done"] == total:
                    el = max((datetime.now(timezone.utc) - started).total_seconds(), 1)
                    done_rate = stats["done"] / el
                    eta = (total - stats["done"]) / max(done_rate, 0.01)
                    print(f"  {stats['done']:>6}/{total}  {done_rate:5.1f}/s  "
                          f"workers={concurrency} swaps={rot_stats['swaps']} "
                          f"blocks={rot_stats['blocks']} specs={stats['specs']:<6} "
                          f"fail={stats['fail']:<3} ~eta {eta/60:5.1f}m", flush=True)

        lo_gap = 1.0 / max(start_rps, 0.05)
        hi_gap = 1.0 / max(max_rps, 0.05)

        async def rot_worker(wid: int) -> None:
            client = new_rot_client()
            try:
                while True:
                    try:
                        ad_id, url = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    html: str | None = None
                    for attempt in range(max_attempts):
                        kind, body = await fetch_sticky(client, url)
                        if kind in ("ok", "gone"):
                            html = body
                            break
                        if kind == "blocked":
                            rot_stats["blocks"] += 1
                        else:
                            rot_stats["timeouts"] += 1
                        rot_stats["swaps"] += 1
                        await client.aclose()
                        client = new_rot_client()
                    await store(ad_id, html)
                    await asyncio.sleep(random.uniform(lo_gap, hi_gap))
            finally:
                await client.aclose()

        print(f"Enriching {total} listings via rotating proxy: {concurrency} sticky "
              f"workers, gap {lo_gap:.2f}-{hi_gap:.2f}s per request", flush=True)
        await asyncio.gather(*[asyncio.create_task(rot_worker(i)) for i in range(concurrency)])
        conn.commit()
        total_db = conn.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0]
        print(f"\nDone. {total_db} listings enriched in {config.RAW_LISTINGS_DB}", flush=True)
        conn.close()
        return

    client_kwargs = dict(
        http2=True, timeout=config.REQUEST_TIMEOUT_SEC, follow_redirects=True,
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        headers={"Accept-Language": "en-US,en;q=0.9"},
    )
    proxy_kwargs = dict(
        http2=False,
        timeout=httpx.Timeout(15.0, connect=8.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=workers_per_proxy + 4,
                            max_keepalive_connections=workers_per_proxy),
        headers={"Accept-Language": "en-US,en;q=0.9"},
    )
    # Each pool (one proxy = one IP) gets its own rate limiter, so added
    # proxies genuinely multiply total throughput. Without proxies there is
    # one pool for our own IP. `direct=True` adds our own IPv4 and IPv6
    # egress pools (two separate IPs, two separate rate-limit buckets)
    # alongside any proxies.
    pools: list[dict] = []
    if proxies:
        for p in proxies:
            pools.append({"client": httpx.AsyncClient(proxy=p, **proxy_kwargs),
                          "n": workers_per_proxy, "rl": SafeRate(start_rps, max_rps),
                          "proxy": p, "name": p, "streak": 0, "dead": False})
    if direct or not proxies:
        if direct:
            direct_specs = [("direct-v4", "0.0.0.0"), ("direct-v6", "::")]
        else:
            direct_specs = [("direct", None)]
        for name, local_addr in direct_specs:
            kw = dict(client_kwargs)
            if local_addr:
                tr = httpx.AsyncHTTPTransport(local_address=local_addr, http2=True)
                client = httpx.AsyncClient(transport=tr, timeout=kw["timeout"],
                                           follow_redirects=True,
                                           headers={"Accept-Language": "en-US,en;q=0.9"})
            else:
                client = httpx.AsyncClient(**kw)
            pools.append({"client": client, "n": concurrency,
                          "rl": SafeRate(start_rps, max_rps), "proxy": None,
                          "name": name, "streak": 0, "dead": False})
    nworkers = sum(p["n"] for p in pools)
    print(f"Enriching {total} listings with {len(pools)} pools / {nworkers} workers "
          f"({', '.join(p['name'] for p in pools[:12])}"
          f"{' ...' if len(pools) > 12 else ''}), "
          f"{start_rps}->{max_rps} req/s per IP", flush=True)

    async def handle(pool, ad_id: int, url: str) -> bool:
        """Fetch+store one listing. Returns False if the proxy looked dead."""
        html = await _fetch(pool["client"], url, pool["rl"],
                            tries=2 if pool["proxy"] else 5,
                            fast_fail=bool(pool["proxy"]))
        data = parse_detail(html) if html else {}
        rec = {"ad_id": ad_id,
               "enriched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               **{k: data.get(k) for k in COLS if k not in ("ad_id", "enriched_at")}}
        async with lock:
            stats["done"] += 1
            if html is None:
                # transient failure (e.g. still blocked) — leave pending so a later pass retries it
                stats["fail"] += 1
                if pool["proxy"]:
                    pool["streak"] += 1
            else:
                pool["streak"] = 0
                conn.execute(
                    f"INSERT OR REPLACE INTO enrichment ({','.join(COLS)}) "
                    f"VALUES ({','.join('?' * len(COLS))})",
                    [rec.get(c) for c in COLS],
                )
                if data.get("assembly"):
                    stats["specs"] += 1
                if stats["done"] % 25 == 0:
                    conn.commit()
            if stats["done"] % 100 == 0 or stats["done"] == total:
                el = max((datetime.now(timezone.utc) - started).total_seconds(), 1)
                alive = [p for p in pools if not p["dead"]]
                st = [p["rl"].stats for p in alive]
                rate = sum(s[0] for s in st)
                blocks = sum(s[2] for s in st)
                done_rate = stats["done"] / el
                eta = (total - stats["done"]) / max(done_rate, 0.01)
                print(f"  {stats['done']:>6}/{total}  {done_rate:5.1f}/s  "
                      f"ips={len(alive)}/{len(pools)} limit={rate:5.1f}/s "
                      f"blocks={blocks:<2} specs={stats['specs']:<6} "
                      f"fail={stats['fail']:<3} ~eta {eta/60:5.1f}m", flush=True)
        if pool["proxy"] and pool["streak"] >= 3:
            pool["dead"] = True
            return False
        return True

    async def worker(pool):
        while True:
            if pool["dead"]:
                return
            try:
                ad_id, url = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            await handle(pool, ad_id, url)

    tasks = [asyncio.create_task(worker(pool))
             for pool in pools for _ in range(pool["n"])]
    await asyncio.gather(*tasks)
    for pool in pools:
        await pool["client"].aclose()
    conn.commit()

    total_db = conn.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0]
    print(f"\nDone. {total_db} listings enriched in {config.RAW_LISTINGS_DB}", flush=True)
    conn.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Enrich listings from PakWheels detail pages.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-model", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--start-rps", type=float, default=8.0)
    ap.add_argument("--max-rps", type=float, default=12.0)
    ap.add_argument("--proxy-file", type=str, default=None)
    ap.add_argument("--proxies", type=str, default=None)
    ap.add_argument("--workers-per-proxy", type=int, default=8)
    ap.add_argument("--rotate-proxy", type=str, default=None,
                    help="rotating proxy gateway URL (new IP per connection)")
    ap.add_argument("--direct", action="store_true",
                    help="also use our own IPv4 and IPv6 egress IPs as pools")
    args = ap.parse_args(argv)
    proxies = _load_proxies(args.proxies, args.proxy_file)
    rotate = args.rotate_proxy
    if rotate and not re.match(r"^[a-z]+://", rotate, re.I):
        rotate = "http://" + rotate
    asyncio.run(enrich(args.limit, args.concurrency, args.per_model, proxies,
                       args.start_rps, args.max_rps, args.workers_per_proxy,
                       rotate_proxy=rotate, direct=args.direct))


if __name__ == "__main__":
    sys.exit(main())
