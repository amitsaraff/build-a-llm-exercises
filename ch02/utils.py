"""Shared helpers for the chapter 2 exercises."""

import urllib.request
from pathlib import Path

VERDICT_URL = (
    "https://raw.githubusercontent.com/rasbt/"
    "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
    "the-verdict.txt"
)
VERDICT_PATH = Path(__file__).parent / "the-verdict.txt"


def load_verdict(path: Path = VERDICT_PATH, url: str = VERDICT_URL) -> str:
    """Return the sample text used throughout chapter 2, downloading it first
    if it isn't already present on disk."""
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path.read_text(encoding="utf-8")
