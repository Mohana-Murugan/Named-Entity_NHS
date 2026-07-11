"""Merge and deduplicate NHS entity spans."""

from __future__ import annotations

from typing import Any


def spans_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return not (left["end"] <= right["start"] or right["end"] <= left["start"])


def merge_confirmed_entities(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep non-overlapping entities, preferring longer spans."""
    candidates: list[dict[str, Any]] = []
    for group in groups:
        candidates.extend(group)

    candidates.sort(key=lambda item: (-(item["end"] - item["start"]), item["start"]))
    kept: list[dict[str, Any]] = []
    for entity in candidates:
        if any(spans_overlap(entity, existing) for existing in kept):
            continue
        kept.append(entity)

    kept.sort(key=lambda item: item["start"])
    return kept
