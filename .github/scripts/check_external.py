"""Weekly check for public URLs in tracked Markdown. No credentials or downloads."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import urldefrag, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

HOSTS = {
    "github.com", "allure0071.github.io", "raw.githubusercontent.com",
    "img.shields.io", "www.rcsb.org", "arxiv.org", "papers.neurips.cc",
    "papers.nips.cc", "camo.githubusercontent.com", "www.github.com",
}
ROOT = Path(__file__).resolve().parents[2]


def allowed(url):
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc.lower() in HOSTS


class PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise HTTPError(req.full_url, 403, "unreviewed redirect", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def probe(url):
    if not allowed(url):
        return "review host or scheme"
    opener = build_opener(PublicRedirect)
    for attempt in range(3):
        try:
            request = Request(url, method="HEAD" if not attempt else "GET",
                              headers={"User-Agent": "LigandChorus-doc-check/1.0"})
            with opener.open(request, timeout=12) as response:
                return response.status
        except HTTPError as exc:
            result = exc.code
            exc.close()
            if result == 429:
                break
        except (OSError, ValueError) as exc:
            result = type(exc).__name__
        if attempt < 2:
            time.sleep(attempt + 1)
    return result


def main():
    sources = defaultdict(list)
    tracked = subprocess.check_output(["git", "ls-files", "-z", "*.md"], cwd=ROOT)
    for name in tracked.decode().split("\0")[:-1]:
        for number, line in enumerate((ROOT / name).read_text(encoding="utf-8-sig").splitlines(), 1):
            for url in re.findall(r"""https?://[^\s<>()\x60"\]]+""", line):
                sources[urldefrag(url.rstrip(".,。，")).url].append(f"{name} line {number}")
    broken = review = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for url, result in zip(sources, pool.map(probe, sources)):
            if isinstance(result, int) and 200 <= result < 300:
                continue
            if result in (404, 410):
                broken += 1
                kind = "error"
            else:
                review += 1
                kind = "warning"
            print(f"::{kind}::{result} at {', '.join(sources[url])} ({urlsplit(url).hostname})")
    print(f"{len(sources)} URLs checked, {broken} broken, {review} require review")
    if broken:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
