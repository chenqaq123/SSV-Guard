#!/usr/bin/env python
"""Fail if the tree carries secrets, absolute paths or experiment artifacts.

Run before committing:

    python tools/check_clean.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {".py", ".ipynb", ".json", ".md", ".txt", ".cfg", ".toml", ".yaml", ".yml"}
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "outputs", "staging"}

# Anything that would tie the code to one machine or one account, plus the
# obvious credential shapes.
FORBIDDEN = [
    (re.compile(r"/home/[A-Za-z0-9_]"), "absolute home-directory path"),
    (re.compile(r"/Users/[A-Za-z0-9_]"), "absolute home-directory path"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}"), "API key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "GitHub token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS access key"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "email address"),
    (re.compile(r"\bhf_[A-Za-z0-9]{30,}"), "HuggingFace token"),
]

# Binary or bulky artifacts that belong in outputs/, never in the repository.
FORBIDDEN_SUFFIXES = {".png", ".jpg", ".jpeg", ".pdf", ".pt", ".pth", ".tar", ".npy", ".npz",
                      ".safetensors", ".csv"}
ALLOWED_DATA = {ROOT / "data" / "imagenet_classes.txt"}


def iter_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or set(path.relative_to(ROOT).parts) & SKIP_DIRS:
            continue
        files.append(path)
    return sorted(files)


def main() -> int:
    problems: list[str] = []

    for path in iter_files():
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and path not in ALLOWED_DATA:
            problems.append(f"{relative}: experiment artifact should not be tracked")
            continue
        if path.suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            problems.append(f"{relative}: not valid UTF-8 text")
            continue
        for pattern, label in FORBIDDEN:
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{relative}:{line}: {label} ({match.group(0)[:24]}...)")
        if path.suffix == ".ipynb" and '"outputs": [' in text.replace('"outputs": []', ""):
            problems.append(f"{relative}: notebook still carries outputs")

    for problem in problems:
        print(problem)
    print(f"\n{len(problems)} problem(s) in {len(iter_files())} file(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
