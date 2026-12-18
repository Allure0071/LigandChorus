"""Check the distribution built from the sdist without importing project code."""
import sys
import tarfile
import zipfile
from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

root = Path(__file__).resolve().parents[2]
output = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "dist"
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


wheel, = output.glob("*.whl")
sdist, = output.glob("*.tar.gz")
sources = {p.relative_to(root).as_posix() for p in (root / "ligandchorus").rglob("*.py")}
sources.add("ligandchorus/_vendor/LIGANDMPNN_LICENSE")
with tarfile.open(sdist) as archive:
    entries = {str(PurePosixPath(*PurePosixPath(n).parts[1:])) for n in archive.getnames()}
    require(sources.union({"pyproject.toml", "README.md"}) <= entries, "Incomplete sdist")

with zipfile.ZipFile(wheel) as archive:
    names = set(archive.namelist())
    require(archive.testzip() is None and sources <= names, "Damaged or incomplete wheel")
    require(not any(n.endswith((".pt", ".pth", ".npz")) for n in names), "Unexpected data in wheel")
    meta, = [n for n in names if n.endswith(".dist-info/METADATA")]
    metadata = BytesParser().parsebytes(archive.read(meta))
    for field in ("Name", "Version", "Requires-Python"):
        require(metadata[field] == project[field.lower()], f"Unexpected {field}")
    requirements = [Requirement(dep) for dep in metadata.get_all("Requires-Dist", [])]
    for dep in project["dependencies"]:
        require(Requirement(dep) in requirements, f"Missing dependency {dep}")
    extras = {canonicalize_name(e) for e in metadata.get_all("Provides-Extra", [])}
    require(set(project.get("optional-dependencies", {})) <= extras, "Missing extras")
    parser = ConfigParser()
    parser.read_string(archive.read(meta.replace("METADATA", "entry_points.txt")).decode())
    require(dict(parser["console_scripts"]) == project["scripts"], "Entry points differ")
print(f"Verified {sdist.name} and {wheel.name}")
