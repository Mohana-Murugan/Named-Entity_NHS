"""Alias and misspelling augmentation for NHS service names."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


COMMON_ABBREVIATIONS = {
    "COMMUNITY": "COMM",
    "HOSPITAL": "HOSP",
    "MENTAL HEALTH": "MH",
    "SERVICE": "SVC",
    "CENTRE": "CTR",
    "DEPARTMENT": "DEPT",
    "TREATMENT": "TX",
}


@dataclass
class ServiceEntry:
    code: str
    canonical_name: str
    aliases: list[str]


def _make_abbreviation(name: str) -> str | None:
    upper = name.upper()
    for full, abbr in COMMON_ABBREVIATIONS.items():
        if full in upper:
            return upper.replace(full, abbr)
    words = upper.split()
    if len(words) >= 3:
        return "".join(word[0] for word in words if word.isalpha())
    return None


def _make_misspelling(name: str, rng: random.Random) -> str:
    """Introduce a light typo suitable for training robustness."""
    chars = list(name)
    if len(chars) < 4:
        return name
    idx = rng.randint(1, len(chars) - 2)
    if rng.random() < 0.5 and chars[idx].isalpha():
        chars[idx] = rng.choice("aeiou")
    else:
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def _make_parenthetical_variant(name: str) -> str | None:
    match = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", name.strip())
    if not match:
        return None
    base, inner = match.group(1).strip(), match.group(2).strip()
    return base if base else None


def build_service_entries(
    records: list[dict[str, str]],
    rng: random.Random,
    max_aliases: int = 3,
) -> list[ServiceEntry]:
    """Build canonical names plus optional aliases for each KB row."""
    entries: list[ServiceEntry] = []
    for row in records:
        canonical = str(row["Canonical_Name"]).strip()
        code = str(row["Code"]).strip()
        aliases: list[str] = []

        abbrev = _make_abbreviation(canonical)
        if abbrev and abbrev != canonical:
            aliases.append(abbrev)

        paren = _make_parenthetical_variant(canonical)
        if paren and paren not in aliases:
            aliases.append(paren)

        if rng.random() < 0.2:
            aliases.append(_make_misspelling(canonical, rng))

        unique_aliases = []
        seen = {canonical.upper()}
        for alias in aliases:
            key = alias.upper()
            if key not in seen:
                seen.add(key)
                unique_aliases.append(alias)
            if len(unique_aliases) >= max_aliases:
                break

        entries.append(
            ServiceEntry(code=code, canonical_name=canonical, aliases=unique_aliases)
        )
    return entries


def pick_surface_form(entry: ServiceEntry, rng: random.Random) -> str:
    """Return canonical name or one of its aliases."""
    options = [entry.canonical_name, *entry.aliases]
    return rng.choice(options)


def all_surface_forms(entry: ServiceEntry) -> list[str]:
    return [entry.canonical_name, *entry.aliases]
