#!/usr/bin/env python3
"""Fail if a tracked Markdown file cites a commit or build of this repository.

The check scans for hexadecimal tokens of 7 to 40 characters that git resolves to a commit here, and for extension
digests (``_core`` followed by eight or more hexadecimal characters). Lines citing a published ref or pull request
(``PUBLISHED``) are skipped. Commits from other repositories do not resolve here.

    python tools/lint/check_doc_citations.py
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOKEN = re.compile(r"(?<![0-9A-Za-z_/.\-])(?=[a-f]*[0-9])(?=[0-9]*[a-f])([0-9a-f]{7,40})(?![0-9A-Za-z_\-])")
#: Match an extension digest in any form used in the docs, even across a line break.
DIGEST = re.compile(r"_core\b[`\s:]*(?:sha256[\s:]*)?(?:begins[\s`]*)?`?[0-9a-f]{8,}")
PUBLISHED = re.compile(r"origin/|\bPR\s?#?\d+|pull/\d+|(?<![\w&/(])#\d+(?![\w-])", re.IGNORECASE)


def git(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], input=stdin, capture_output=True, text=True, check=True).stdout


def main() -> int:
    tokens, found = [], []
    for path in git("ls-files", "*.md").splitlines():
        text = (ROOT / path).read_text(encoding="utf-8")
        found += [f"{path}: names an extension digest: {match[0]}" for match in DIGEST.finditer(text)]
        tokens += [(match[1], f"{path}:{number}") for number, line in enumerate(text.splitlines(), 1)
                   if not PUBLISHED.search(line) for match in TOKEN.finditer(line)]
    kinds = git("cat-file", "--batch-check=%(objecttype)", stdin="".join(f"{token}^{{commit}}\n" for token, _ in tokens))
    found += [f"{site}: names a commit of this repository: {token}"
              for (token, site), kind in zip(tokens, kinds.splitlines(), strict=True) if kind == "commit"]
    print("\n".join(found) or f"{len(tokens)} hexadecimal tokens, no commit and no extension digest")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
