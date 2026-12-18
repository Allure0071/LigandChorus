"""Build a deterministic bilingual directory from tracked Markdown headings."""
import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
INDEX = "docs/README.md"
GROUPS = {
    "current": "Current / 当前文档",
    "records": "Research records / 研究记录",
    "proposal": "Proposal / 方案讨论",
    "archive": "Archive / 历史归档",
}


def group(name):
    if name == "docs/ROAD_B_CATALYTIC_INPAINTING_PLAN.md":
        return "proposal"
    if name in {"docs/M5_DISCUSSION_2026-12-18.md", "RESULTS.md", "CHANGELOG.md"}:
        return "records"
    if name in {"reproduction/README.md", "reproduction/dataset_v4_1/README.md"}:
        return "current"
    if name.startswith("reproduction/") or name in {"docs/plan1.md", "docs/plan2.md", "docs/EVALUATION_PROTOCOL.md"}:
        return "archive"
    return "current"


def render():
    files = subprocess.check_output(["git", "ls-files", "-z", "*.md"], cwd=ROOT)
    groups = {key: [] for key in GROUPS}
    for name in sorted(files.decode().split("\0")[:-1]):
        if name == INDEX or name.startswith(".github/"):
            continue
        body = (ROOT / name).read_text(encoding="utf-8-sig")
        heading = re.search(r"^# +(.+)$", body, re.M)
        title = heading[1].strip() if heading else Path(name).stem
        title = {"README.md": "LigandChorus · English", "README_CN.md": "LigandChorus · 中文"}.get(name, title)
        title = title.translate(str.maketrans("", "", "[]|"))
        groups[group(name)].append(f"- [{title}](../{quote(name)})")
    lines = ["# Documentation / 文档目录", "",
             "[English](../README.md) · [中文](../README_CN.md) · [Availability / 公开状态](../AVAILABILITY.md)", "",
             "Generated from tracked Markdown files. Run `python .github/scripts/docs_index.py --write` after staging new documents.",
             "本目录自动生成。历史记录保留原文，当前发布范围以公开状态表为准。Blind-65 remains sealed / 盲测名单封存。", ""]
    for key, label in GROUPS.items():
        lines.extend([f"## {label}", "", *groups[key], ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    path = ROOT / INDEX
    content = render()
    if parser.parse_args().write:
        path.write_bytes(content.encode())
    elif not path.exists() or path.read_bytes() != content.encode():
        raise SystemExit("Refresh the directory with python .github/scripts/docs_index.py --write")
    print("Documentation directory verified")
