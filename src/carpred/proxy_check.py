"""Proxy checker: keep only proxies that can actually load a PakWheels page.

Free proxies die fast and most lack HTTPS CONNECT support, so the only test
that matters is a real PakWheels detail-page fetch over HTTPS:
  * HTTP 200
  * contains real listing markup (``scroll_car_detail`` / ``car-feature-list``)
  * not a Cloudflare block/challenge

Output is a proxy file usable by ``python -m carpred.enrich --proxy-file``.
"""
from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time
from pathlib import Path

import httpx

from . import config

DEFAULT_TEST_URL = (
    "https://www.pakwheels.com/used-cars/toyota-corolla-2005-for-sale-in-multan-11207013"
)
SCHEMES = {"http", "https", "socks4", "socks5"}


def load_candidates(paths: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for path in paths:
        p = Path(path)
        scheme = p.stem.lower()
        default = f"{scheme}://" if scheme in SCHEMES else "http://"
        with open(p, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#") or " " in s:
                    continue
                if "://" in s:
                    s = s.lower()
                else:
                    s = default + s
                if s not in seen:
                    seen.add(s)
                    out.append(s)
    return out


async def _probe(proxy: str, url: str, timeout: float):
    async with httpx.AsyncClient(
        proxy=proxy,
        timeout=httpx.Timeout(timeout, connect=timeout, read=timeout,
                              write=timeout, pool=timeout),
        follow_redirects=True,
        headers={"User-Agent": random.choice(config.USER_AGENTS)},
    ) as c:
        return await c.get(url)


async def _one(sem: asyncio.Semaphore, proxy: str, url: str, timeout: float,
               generic: bool, good_cb) -> None:
    async with sem:
        try:
            r = await asyncio.wait_for(_probe(proxy, url, timeout), timeout + 1.5)
            if r.status_code != 200:
                good_cb(proxy, False, f"http {r.status_code}")
                return
            body = r.text
            if generic:
                good_cb(proxy, True, r.text.strip()[:40])
            elif "scroll_car_detail" in body or "car-feature-list" in body:
                good_cb(proxy, True, "ok")
            elif ("just a moment" in body.lower() or "attention required" in body.lower()
                  or "cf-chl" in body.lower()):
                good_cb(proxy, False, "cf challenge")
            elif "error 1015" in body.lower() or "rate limited" in body.lower():
                good_cb(proxy, False, "pw 1015")
            else:
                good_cb(proxy, False, "unexpected page")
        except Exception as e:  # noqa: BLE001
            good_cb(proxy, False, type(e).__name__)


async def main_async(args) -> None:
    cands = load_candidates(args.files)
    print(f"Loaded {len(cands)} unique proxies; testing against PakWheels "
          f"({args.concurrency} concurrent, {args.timeout}s timeout)...", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    ok: list[str] = []
    reasons: dict[str, int] = {}
    done = 0
    t0 = time.monotonic()

    def cb(proxy: str, good: bool, why: str) -> None:
        nonlocal done
        done += 1
        if good:
            ok.append(proxy)
            print(f"  [+] {proxy}  ({len(ok)} working, {done}/{len(cands)})", flush=True)
        else:
            reasons[why] = reasons.get(why, 0) + 1
        if done % 2000 == 0:
            top = ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:5])
            print(f"  ... {done}/{len(cands)} tested, {len(ok)} working, "
                  f"{time.monotonic() - t0:.0f}s  [{top}]", flush=True)

    generic = "pakwheels" not in args.test_url
    tasks = [asyncio.create_task(_one(sem, p, args.test_url, args.timeout, generic, cb))
             for p in cands]
    await asyncio.gather(*tasks)

    top = ", ".join(f"{k}:{v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:6])
    print(f"Done in {time.monotonic() - t0:.0f}s: {len(ok)}/{len(cands)} usable ({top})", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ok) + ("\n" if ok else ""), encoding="utf-8")
    print(f"Wrote {len(ok)} working proxies to {out}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Check free proxies against PakWheels.")
    ap.add_argument("files", nargs="+", help="proxy list files (scheme inferred from filename)")
    ap.add_argument("--out", default="data/proxies/working.txt")
    ap.add_argument("--concurrency", type=int, default=500)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--test-url", default=DEFAULT_TEST_URL)
    args = ap.parse_args(argv)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
