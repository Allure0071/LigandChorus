#!/usr/bin/env python3
"""Concurrent resumable AFDB v6 downloader with token-bucket rate limit & shared 429/403 backoff."""
import argparse
import concurrent.futures
import gzip
import http.client
import os
import pathlib
import ssl
import threading
import time

_SSL_CTX = ssl.create_default_context()
_TLS = threading.local()
_LOCK = threading.Lock()
_NEXT_ALLOWED = 0.0
_BACKOFF_UNTIL = 0.0
_RL_RETRIES = 0


def wait_slot(rate: float):
    global _NEXT_ALLOWED
    interval = 1.0 / max(rate, 0.2)
    while True:
        with _LOCK:
            now = time.monotonic()
            wait_b = _BACKOFF_UNTIL - now
            if wait_b > 0:
                pass
            elif now >= _NEXT_ALLOWED:
                _NEXT_ALLOWED = now + interval
                return
            else:
                wait_b = _NEXT_ALLOWED - now
                _NEXT_ALLOWED += interval
                break
        time.sleep(min(wait_b, 2.0))
    if wait_b > 0:
        time.sleep(wait_b)


def trigger_backoff(secs: float):
    global _BACKOFF_UNTIL, _RL_RETRIES
    with _LOCK:
        _RL_RETRIES += 1
        target = time.monotonic() + secs
        if target > _BACKOFF_UNTIL:
            _BACKOFF_UNTIL = target


def fetch_one(uni: str, out_dir: pathlib.Path, rate: float) -> tuple[str, bool, str]:
    out_cif = out_dir / f"AF-{uni}-F1-model_v6.cif.gz"
    if out_cif.is_file() and out_cif.stat().st_size > 300:
        return uni, True, "cached"
    out_pdb = out_dir / f"AF-{uni}-F1-model_v6.pdb.gz"
    if out_pdb.is_file() and out_pdb.stat().st_size > 300:
        return uni, True, "cached"

    part = out_dir / f"AF-{uni}-F1-model_v6.cif.gz.part.{os.getpid()}.{threading.get_ident()}"
    urls = [
        f"/files/AF-{uni}-F1-model_v6.cif",
        f"/files/AF-{uni}-F1-model_v6.pdb",
    ]
    saw_404_cif = False
    for attempt in range(8):
        req_path = urls[1] if saw_404_cif else urls[0]
        dst = out_pdb if req_path.endswith(".pdb") else out_cif
        wait_slot(rate)
        conn = getattr(_TLS, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection("alphafold.ebi.ac.uk", 443, timeout=25, context=_SSL_CTX)
            _TLS.conn = conn
        try:
            conn.request("GET", req_path, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip", "Connection": "keep-alive"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status == 200 and len(data) > 300:
                if data[:2] != b"\x1f\x8b":
                    data = gzip.compress(data, compresslevel=1)
                part.write_bytes(data)
                os.replace(part, dst)
                return uni, True, "downloaded"
            if resp.status == 404:
                if not saw_404_cif:
                    saw_404_cif = True
                    continue
                return uni, False, "miss_404"
            if resp.status in (403, 429, 500, 502, 503, 504):
                ra = resp.getheader("Retry-After")
                try:
                    wait_s = float(ra) if ra else min(45.0, 8.0 * (attempt + 1))
                except ValueError:
                    wait_s = min(45.0, 8.0 * (attempt + 1))
                trigger_backoff(wait_s)
                try:
                    conn.close()
                except Exception:
                    pass
                _TLS.conn = None
                continue
        except Exception:
            part.unlink(missing_ok=True)
            try:
                conn.close()
            except Exception:
                pass
            _TLS.conn = None
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    part.unlink(missing_ok=True)
    return uni, False, "failed_retry"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uniprots-file", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rate", type=float, default=2.4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    unis = [l.strip() for l in args.uniprots_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[AFDB-v6] Targets={len(unis):,}, workers={args.workers}, rate={args.rate}/s", flush=True)
    t0 = time.monotonic()
    ok = miss404 = fail = cached = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, u, args.out_dir, args.rate) for u in unis]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, success, tag = fut.result()
            if success:
                ok += 1
                if tag == "cached":
                    cached += 1
            elif tag == "miss_404":
                miss404 += 1
            else:
                fail += 1
            if i % 250 == 0 or i == len(unis):
                el = max(time.monotonic() - t0, 1e-3)
                print(
                    f"[AFDB-v6] {i:,}/{len(unis):,} | ok={ok:,} (cached={cached:,}) | "
                    f"miss_404={miss404:,} | fail={fail:,} | rl_retries={_RL_RETRIES:,} | {i/el:.2f}/s ({el:.1f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
