import re
from pathlib import Path

import sensor_duplicate_finder

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "venv", "build", "dist", "data", ".pytest_cache", ".ruff_cache"}
FILES = [
    p
    for p in ROOT.rglob("*")
    if p.is_file()
    and not SKIP & set(p.relative_to(ROOT).parts)
    and "__pycache__" not in p.parts
    and not any(part.endswith(".egg-info") for part in p.parts)
]


def test_versions_agree():
    version = sensor_duplicate_finder.__version__
    assert f'version = "{version}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(
        rf"^version: {re.escape(version)}$",
        (ROOT / "CITATION.cff").read_text(encoding="utf-8"),
        re.M,
    )


def test_text_files_are_plain_ascii():
    assert len(FILES) > 15
    for p in FILES:
        assert p.read_bytes().isascii(), p


def test_links_between_the_files_exist():
    checked = 0
    for page in (ROOT / "README.md", ROOT / "results" / "README.md"):
        for target, section in re.findall(r"\]\(([^)#]*)(?:#([^)]*))?\)", page.read_text("utf-8")):
            if "://" in target:
                continue
            other = page.parent / target
            assert other.is_file(), target
            if section:
                titles = re.findall(r"^#+ (.*)$", other.read_text("utf-8"), re.M)
                assert section in [t.lower().replace(" ", "-") for t in titles]
            checked += 1
    assert checked > 5
