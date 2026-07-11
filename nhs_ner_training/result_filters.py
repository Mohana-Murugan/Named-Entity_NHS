"""Post-process NER results: clean text, drop noise, dedupe NHS names."""

from __future__ import annotations

import re
from typing import Any

# Role / meeting noise often tagged by the model on board minutes
NOISE_PHRASES = (
    "non-executive director",
    "executive director",
    "chief executive",
    "deputy chief",
    "board chair",
    "chief nurse",
    "chief finance",
    "council of governors",
    "board of directors",
    "fit for the future",
    "operational performance",
    "deep dive",
    "nhs england",
    "finance and commercial",
)

NOISE_EXACT = {
    "chair",
    "response",
    "assessment unit",
    "public",
    "private",
    "agenda",
    "minutes",
    "apologies",
    "matters arising",
}


def clean_document_text(text: str) -> str:
    """Strip HTML/markdown artifacts that pollute detection and highlighting."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</p\s*>", "\n", cleaned)
    cleaned = re.sub(r"(?i)<p[^>]*>", "", cleaned)
    cleaned = re.sub(r"(?i)&nbsp;", " ", cleaned)
    cleaned = re.sub(r"(?i)&amp;", "&", cleaned)
    cleaned = re.sub(r"(?i)&lt;", "<", cleaned)
    cleaned = re.sub(r"(?i)&gt;", ">", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _looks_like_noise(text: str) -> bool:
    value = text.strip()
    folded = value.casefold()
    if folded in NOISE_EXACT:
        return True
    if any(phrase in folded for phrase in NOISE_PHRASES):
        return True
    # Person + role patterns: "Jane Bailey Non-Executive Director"
    if re.search(
        r"\b(director|chair|officer|governor|professor|prof\.?|dame|sir)\b",
        folded,
    ) and not re.search(r"\b(nhs|trust|hospital|clinic|camhs|cmht|team|service|ward)\b", folded):
        return True
    return False


def is_plausible_nhs_name(text: str) -> bool:
    """Drop tiny / generic spans that collide with common English words."""
    value = text.strip()
    if len(value) < 5:
        return False
    if _looks_like_noise(value):
        return False
    words = value.split()
    # Single short token without digits (e.g. "Response") is usually a false hit
    if len(words) == 1 and len(value) < 12 and not any(ch.isdigit() for ch in value):
        return False
    return True


def filter_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entities if is_plausible_nhs_name(str(e.get("text", "")))]


def dedupe_unique_names(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    One row per NHS service (by code / canonical / text).
    Keeps first occurrence; adds Occurrences count.
    """
    unique: list[dict[str, Any]] = []
    index: dict[str, int] = {}

    for entity in entities:
        code = str(entity.get("code") or "").strip().upper()
        canonical = str(entity.get("canonical_name") or "").strip().casefold()
        detected = str(entity.get("text") or "").strip().casefold()
        key = code or canonical or detected
        if not key:
            continue
        if key in index:
            unique[index[key]]["Occurrences"] = int(unique[index[key]].get("Occurrences", 1)) + 1
            continue
        row = dict(entity)
        row["Occurrences"] = 1
        index[key] = len(unique)
        unique.append(row)

    unique.sort(key=lambda item: str(item.get("canonical_name") or item.get("text") or "").casefold())
    return unique
