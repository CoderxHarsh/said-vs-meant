"""Pronunciations from the lexicon that ships with speechocean762."""
import re
from pathlib import Path


def load(path: Path) -> dict[str, set[str]]:
    lex: dict[str, set[str]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        phones = " ".join(re.sub(r"\d", "", p) for p in parts[1:])  # drop stress marks
        lex.setdefault(parts[0].upper(), set()).add(phones)
    return lex


def homophones(a: str, b: str, lex: dict[str, set[str]]) -> bool:
    """True when both words are in the lexicon and share a pronunciation."""
    pa, pb = lex.get(a), lex.get(b)
    return bool(pa and pb and pa & pb)
