"""Match NHS service names from the knowledge base in plain text."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT
from kb_entries import cached_kb_entries, iter_match_forms, load_kb_entries

BOUNDARY_CHARS = set(" \t\n\r.,;:!?()[]{}\"'/-–—")


def load_kb_names(kb_path: Path | None = None) -> list[dict[str, str]]:
    """Backward-compatible list of {code, name} for callers that expect it."""
    entries = load_kb_entries(kb_path)
    return [{"code": e.code, "name": e.canonical_name} for e in entries]


def _name_variants(name: str) -> list[str]:
    variants = [name.strip()]
    if "(" in name:
        compact = re.sub(r"\s+\(", "(", name.strip())
        spaced = re.sub(r"\s*\(", " (", compact)
        variants.extend([compact, spaced])
    return list(dict.fromkeys(variants))


def _compile_kb_pattern(variant: str) -> re.Pattern[str]:
    escaped = re.escape(variant)
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)


@lru_cache(maxsize=4)
def _cached_patterns(kb_path: str) -> tuple[tuple[str, str, re.Pattern[str]], ...]:
    """Patterns for canonical names + aliases (manual and auto)."""
    # Support verifier's pipe-joined multi-path key by using the first path.
    path = Path(kb_path.split("|")[0])
    entries = cached_kb_entries(str(path.resolve()), True)
    patterns: list[tuple[str, str, re.Pattern[str]]] = []
    for code, canonical_name, surface in iter_match_forms(entries):
        patterns.append((code, canonical_name, _compile_kb_pattern(surface)))
    patterns.sort(key=lambda item: len(item[2].pattern), reverse=True)
    return tuple(patterns)


class NHSKBMatcher:
    """Find known NHS service names in text using longest-match-first lookup."""

    def __init__(self, kb_path: Path | None = None):
        self.kb_path = Path(kb_path or PROJECT_ROOT / "NHS_KB.xlsx")
        self._patterns = _cached_patterns(str(self.kb_path.resolve()))

    @property
    def name_count(self) -> int:
        return len(self._patterns)

    def find_entities(self, text: str) -> list[dict[str, Any]]:
        if not text.strip():
            return []

        occupied = [False] * len(text)
        entities: list[dict[str, Any]] = []

        for code, canonical_name, pattern in self._patterns:
            for match in pattern.finditer(text):
                start, end = match.span()
                if start < end and any(occupied[start:end]):
                    continue
                if not _has_valid_boundary(text, start, end):
                    continue

                for idx in range(start, end):
                    occupied[idx] = True

                entities.append(
                    {
                        "text": text[start:end],
                        "canonical_name": canonical_name,
                        "code": code,
                        "start": start,
                        "end": end,
                        "label": "NHS",
                    }
                )

        entities.sort(key=lambda item: item["start"])
        return entities


def _has_valid_boundary(text: str, start: int, end: int) -> bool:
    if start > 0:
        prev = text[start - 1]
        if prev.isalnum() or prev in "&/+":
            return False
    if end < len(text):
        nxt = text[end]
        if nxt.isalnum() or nxt in "&/+":
            return False
    return True
