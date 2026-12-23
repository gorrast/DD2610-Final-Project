"""Committed files carry placeholder paths such as `<repo>` and `<data>`, and no email addresses
[docs/isolation-rules.md: Session log]."""

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".py", ".txt", ".toml", ".json", ".csv", ".ipynb", ".sh", ".ps1", ".yml", ".yaml", ".cfg",
                 ".gitignore", ".gitattributes", ""}
ABSOLUTE_PATH = re.compile(r"(?i)\b[a-z]:[\\/]+(users|documents|home)\b|/home/[a-z]|/Users/[A-Z]")
# the domain's first label must contain a letter, so metric names such as "SAC@98.pdf" do not match
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
ALLOWED_EMAILS = {"noreply@anthropic.com"}


def repo_files():
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout
    for rel in out.splitlines():
        path = REPO / rel
        if path.is_file() and (path.suffix in TEXT_SUFFIXES or path.name.startswith(".")):
            yield rel, path


def test_no_absolute_paths_or_emails_in_repository_files():
    problems = []
    for rel, path in repo_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if ABSOLUTE_PATH.search(line):
                problems.append(f"{rel}:{i}: absolute path")
            for m in EMAIL.finditer(line):
                if m.group(0) not in ALLOWED_EMAILS:
                    problems.append(f"{rel}:{i}: email address")
    assert not problems, "\n".join(problems)


def test_email_pattern():
    at = "@"  # assembled here, so the scan above does not flag this file
    assert EMAIL.search(f"write to first.last{at}example.org today")
    assert EMAIL.search(f"a{at}mail2.example.se")
    assert not EMAIL.search("figures/SAC@98.pdf")

