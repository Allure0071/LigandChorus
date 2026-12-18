"""Static publication checks. Never import project code or request external URLs."""
from decimal import Decimal
import json
import posixpath
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[2]
if (root / ".git").exists():
    files = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")[:-1])
else:
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
errors = []
links = {}
secret = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|gh[pousr]_[\w]{35,}|github_pat_[\w]{70,}|\bAKIA[A-Z0-9]{16}\b|xox[baprs]-[\w-]{20,}")
private = re.compile(r"(?i)(?<!\w)[a-z]:[\\/]|/data_raid\d*/|/home/[\w.-]+/|(?<![\d.])(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])")


def check(ok, name, message):
    if not ok:
        errors.append(f"{name} - {message}")


def markdown(name, text):
    links[name] = []
    for match in re.finditer(r"\]\(([^)\n]+)\)", text):
        url = urlsplit(match[1].strip("<>"))
        if url.scheme or url.netloc:
            continue
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(url.path))) if url.path else name
        links[name].append(target)
        line = text.count("\n", 0, match.start()) + 1
        check(target in files or any(f.startswith(target + "/") for f in files), name, f"broken link at line {line}")
        if url.fragment and target in files and target.endswith(".md"):
            body = (root / target).read_text(encoding="utf-8-sig")
            ids = set(re.findall(r'(?:name|id)="([^"]+)"', body))
            for title in re.findall(r"^#+\s+(.+)$", body, re.M):
                ids.add(re.sub(r"[^\w -]", "", title.lower()).strip().replace(" ", "-"))
            check(unquote(url.fragment) in ids, name, f"unknown anchor at line {line}")


for name in sorted(files):
    path = root / name
    if path.is_symlink() or not path.is_file():
        errors.append(f"{name} - missing file or symbolic link")
        continue
    if path.stat().st_size > 20 * 1024 * 1024:
        errors.append(f"{name} - larger than 20 MiB")
        continue
    raw = path.read_bytes()
    if b"\0" in raw[:8192]:
        continue
    text = raw.decode("utf-8-sig", errors="replace")
    check(not secret.search(text), name, "possible credential")
    ext = path.suffix.lower()
    if ext in {".md", ".html"}:
        check(not private.search(text), name, "private path or network address")
    try:
        if ext == ".py":
            compile(raw, name, "exec")
            check(not re.search(r"[ \t]+$|^ *\t", text, re.M), name, "whitespace or tab indentation")
        elif ext == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    json.loads(line)
        elif ext == ".json":
            json.loads(raw)
        elif ext == ".svg":
            check(ET.fromstring(raw).tag.split("}")[-1] == "svg", name, "invalid SVG root")
        elif ext == ".md":
            markdown(name, text)
    except (ValueError, SyntaxError, UnicodeError, ET.ParseError) as exc:
        errors.append(f"{name} - {type(exc).__name__} at line {getattr(exc, 'lineno', '?')}")

showcase = "--showcase" in sys.argv or "docs/index.html" in files
if showcase:
    page = "docs/index.html"
    html = (root / page).read_text(encoding="utf8")
    slides = re.findall(r'<section [^>]*id="page-(\d+)"[^>]*data-page="(\d+)"', html)
    check(slides == [(str(i), str(i)) for i in range(1, 21)], page, "expected pages 1 through 20")
    base = "https://allure0071.github.io/LigandChorus/"
    check(f'rel="canonical" href="{base}"' in html, page, "canonical URL")
    for key in ("og:image", "twitter:image"):
        check(f'"{key}" content="{base}share-v14.png"' in html, page, key)
    png = (root / "docs/share-v14.png").read_bytes()
    check(png[:8] == b"\x89PNG\r\n\x1a\n" and png[16:24] == struct.pack(">II", 1280, 640), page, "share card")
    zh, en = [{n[:-7] for n in files if n.startswith("docs/figures/") and n.endswith("_" + lang + ".svg")} for lang in ("zh", "en")]
    check(zh == en and len(zh) == 7, page, "expected seven bilingual figure pairs")
else:
    a, b = "README.md", "README_CN.md"
    check(set(links.get(a, [])) - {a, b} == set(links.get(b, [])) - {a, b}, a, "bilingual link mismatch")
    for name, other in [(a, b), (b, a)]:
        check(other in links.get(name, []), name, "language switch missing")
    def metrics(name):
        return re.findall(r"\d+(?:\.\d+)?%", (root / name).read_text(encoding="utf8"))
    check(metrics(a) == metrics(b), a, "bilingual percentage mismatch")

    # Compare the historical table by metric, preserving the order of the chart.
    def rows(name):
        headings = {a: "### Historical benchmark", b: "### 历史评测", "RESULTS.md": "## V3 comparison"}
        table = (root / name).read_text(encoding="utf8").split(headings[name])[-1]
        table = table.split("\n| ", 1)[1].split("\n\n", 1)[0]
        return [[cell.strip() for cell in line.strip("| ").split("|")] for line in table.splitlines()[2:]]

    def value(cell):
        return Decimal(cell.split()[0].rstrip("%"))

    def numbers(cell):
        return re.findall(r"\d+", cell)

    source = rows("RESULTS.md")
    check(len(source) == 5, "RESULTS.md", "expected four rates and one timing row")
    for name in (a, b):
        data = rows(name)
        check(len(data) == len(source), name, "benchmark row count differs")
        for entry, reference in zip(data, source[-1:] + source[:-1]):
            sample = numbers(reference[1])
            if "× 2" in reference[1]:
                sample[1] = str(int(sample[0]) * int(sample[1]))
            check(numbers(entry[1]) == sample, name, "sample size mismatch")
            check([value(entry[2]), value(entry[-1])] == [value(reference[2]), value(reference[-1])],
                  name, "AR or V3-M5 value differs from RESULTS.md")
    expected = []
    for entry in source[:-1]:
        expected.extend([entry[2], entry[-1], f"{value(entry[-1]) - value(entry[2]):+.2f}"])
    expected.extend([source[-1][2], source[-1][-1], f"{value(source[-1][2]) / value(source[-1][-1]):.2f}×"])
    for chart in ("assets/enzbench-dev-v3-m5-en.svg", "assets/enzbench-dev-v3-m5-zh.svg"):
        labels = " ".join(ET.parse(root / chart).getroot().itertext())
        check(re.findall(r"[+-]\d+\.\d+|\d+\.\d+(?:%| s|×)", labels) == expected, chart, "results chart differs from RESULTS.md")

if errors:
    sys.exit("\n".join(errors))
print(f"Publication checks passed for {len(files)} files")
