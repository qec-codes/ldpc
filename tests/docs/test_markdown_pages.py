"""The Markdown pages of the repository: their code fences, and the check in tools/lint."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINT = ROOT / "tools" / "lint" / "check_doc_citations.py"


def test_every_code_fence_opens_and_closes_on_a_line_of_its_own() -> None:
    """A closing fence with text behind it leaves the block open in a renderer."""
    folders = ("docs", "examples", "benchmarks", "stim_circuits")
    pages = [*ROOT.glob("*.md"), *(page for folder in folders for page in (ROOT / folder).rglob("*.md"))]
    assert len(pages) > 15
    for page in pages:
        inside = False
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                assert re.fullmatch(r"\s*```" if inside else r"\s*```[\w+.-]*", line), f"{page.relative_to(ROOT)}:{number}"
                inside = not inside
        assert not inside, page.relative_to(ROOT)


def test_the_page_check_finds_a_commit_and_an_extension_digest(tmp_path: Path) -> None:
    (tmp_path / "tools" / "lint").mkdir(parents=True)
    script = shutil.copy(LINT, tmp_path / "tools" / "lint")

    date = "2000-01-01T00:00:00Z"  # so that the commit's name is the same each time

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                               *args], cwd=tmp_path, env={**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
                              capture_output=True, text=True, check=True).stdout.strip()

    def check(text: str) -> tuple[int, str]:
        (tmp_path / "page.md").write_text(text)
        git("add", "page.md")
        done = subprocess.run([sys.executable, script], capture_output=True, text=True)
        return done.returncode, done.stdout

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "first")
    commit = git("rev-parse", "HEAD")
    assert check("Another repository's commit deadbeef1.\n")[0] == 0
    assert check(f"See #12 at {commit}.\n")[0] == 0  # a line that names a pull request keeps its commit
    assert check(f"Measured\nat {commit[:12]}.\n") == (1, f"page.md:2: names a commit of this repository: {commit[:12]}\n")
    assert check("The build `_core` 0123456789ab.\n")[0] == 1
