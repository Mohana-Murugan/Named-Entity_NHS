"""Verify detected NHS entities against Excel knowledge base files."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from config import PROJECT_ROOT
from kb_matcher import _cached_patterns, _has_valid_boundary, _name_variants


def _normalize_name(name: str) -> str:
    compact = re.sub(r"\s+\(", "(", name.strip())
    return re.sub(r"\s+", " ", compact).casefold()


@lru_cache(maxsize=8)
def _load_kb_index(kb_paths_key: str) -> dict[str, dict[str, str]]:
    """Build normalized-name lookup from one or more Excel KB files."""
    paths = [Path(p) for p in kb_paths_key.split("|") if p]
    index: dict[str, dict[str, str]] = {}

    for path in paths:
        if not path.exists():
            continue
        df = pd.read_excel(path)
        required = {"Code", "Canonical_Name"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")

        for row in df[["Code", "Canonical_Name"]].dropna().itertuples(index=False):
            code = str(row.Code).strip()
            canonical = str(row.Canonical_Name).strip()
            if not canonical:
                continue

            for variant in _name_variants(canonical):
                key = _normalize_name(variant)
                if key in index:
                    continue
                index[key] = {
                    "code": code,
                    "canonical_name": canonical,
                    "kb_source": path.name,
                }

    if not index:
        raise ValueError("No NHS names loaded from knowledge base files.")
    return index


class NHSKBVerifier:
    """Match model-detected names to Excel KB rows."""

    def __init__(self, kb_paths: list[Path] | None = None):
        if kb_paths is None:
            kb_paths = [PROJECT_ROOT / "NHS_KB.xlsx"]
        self.kb_paths = [Path(p) for p in kb_paths]
        key = "|".join(str(p.resolve()) for p in self.kb_paths)
        self._index = _load_kb_index(key)
        self._patterns = _cached_patterns(key)

    @property
    def entry_count(self) -> int:
        return len(self._index)

    def lookup(self, detected_text: str) -> dict[str, str] | None:
        key = _normalize_name(detected_text)
        return self._index.get(key)

    def find_in_text(self, text: str) -> list[dict[str, Any]]:
        """Scan full text for KB names (all results are verified)."""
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
                        "start": start,
                        "end": end,
                        "label": "NHS_SERVICE",
                        "verified": True,
                        "code": code,
                        "canonical_name": canonical_name,
                        "kb_source": self.kb_paths[0].name,
                        "source": "kb_scan",
                    }
                )

        entities.sort(key=lambda item: item["start"])
        return entities

    def _refine_span(self, full_text: str, entity: dict[str, Any]) -> dict[str, Any] | None:
        """Find a KB name inside a noisy model span."""
        segment = entity["text"]
        base_start = entity["start"]
        best: dict[str, Any] | None = None

        for code, canonical_name, pattern in self._patterns:
            for match in pattern.finditer(segment):
                rel_start, rel_end = match.span()
                start = base_start + rel_start
                end = base_start + rel_end
                if not _has_valid_boundary(full_text, start, end):
                    continue
                candidate = {
                    "text": full_text[start:end],
                    "start": start,
                    "end": end,
                    "label": "NHS_SERVICE",
                    "verified": True,
                    "code": code,
                    "canonical_name": canonical_name,
                    "kb_source": self.kb_paths[0].name,
                    "source": "model_refined",
                    "confidence": entity.get("confidence"),
                    "original_text": entity["text"],
                }
                span_len = end - start
                if best is None or span_len > (best["end"] - best["start"]):
                    best = candidate

        return best

    def verify_entities(self, full_text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        verified: list[dict[str, Any]] = []
        for entity in entities:
            match = self.lookup(entity["text"])
            if match:
                verified.append(
                    {
                        **entity,
                        "verified": True,
                        "code": match["code"],
                        "canonical_name": match["canonical_name"],
                        "kb_source": match["kb_source"],
                        "source": "model",
                    }
                )
                continue

            refined = self._refine_span(full_text, entity)
            if refined:
                verified.append(refined)
                continue

            verified.append(
                {
                    **entity,
                    "verified": False,
                    "code": "",
                    "canonical_name": "",
                    "kb_source": "",
                    "source": "model",
                }
            )
        return verified
