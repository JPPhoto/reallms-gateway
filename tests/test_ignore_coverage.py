"""Ignore-coverage tests: every key filename documented in the user
surfaces (README.md, config.example.toml) must be matched by an ignore
rule in BOTH .gitignore and .dockerignore, so a broad ``git add`` or a
Docker build context can never accidentally stage or bake a key file.

The documented filenames are the acceptance surface. The .gitignore
rules are verified with ``git check-ignore --no-index`` (the ignore
RULES only - no index, no file content read, no real key file touched)
from the repository root and for the mounted ``config/`` directory;
the .dockerignore patterns are checked as text.
"""

from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Every key filename documented in README.md / config.example.toml.
DOCUMENTED_KEY_FILES = [
    "dest-api-key.txt",
    "gateway-upstream-key.txt",
    "qwen4-upstream-key.txt",
    "upstream-api-key.txt",
]


def _git_check_ignore(path: str) -> bool:
    """True when ``git check-ignore`` would ignore ``path``. Run from
    the repository root with ``--no-index``: only the ignore rules are
    evaluated - the index is not consulted and the file is never read
    or touched (synthetic paths only)."""
    result = subprocess.run(  # noqa: S603 -- fixed argv: git check-ignore, synthetic paths only
        ["git", "check-ignore", "-v", "--no-index", path],  # noqa: S607 -- "git" from PATH is the point (the repo's own verification method)
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    # exit 0 = ignored, exit 1 = not ignored, >1 = error
    assert result.returncode <= 1, f"git check-ignore failed: {result.stderr}"
    return result.returncode == 0


@pytest.mark.parametrize("name", DOCUMENTED_KEY_FILES)
def test_gitignore_covers_root_level_key_file(name):
    assert _git_check_ignore(name), f"{name} is not ignored by .gitignore"


@pytest.mark.parametrize("name", DOCUMENTED_KEY_FILES)
def test_gitignore_covers_mounted_config_dir_key_file(name):
    assert _git_check_ignore(f"config/{name}"), (
        f"config/{name} is not ignored by .gitignore"
    )


def test_dockerignore_patterns_cover_key_file_family():
    patterns = [
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for name in DOCUMENTED_KEY_FILES:
        assert any(fnmatch.fnmatchcase(name, pat) for pat in patterns), (
            f"{name} is not covered by any .dockerignore pattern"
        )
