"""Load NHS KB entries and pick surface forms (canonical or alias)."""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "nhs_ner_training"))

from kb_entries import KBEntry, load_kb_entries  # noqa: E402

__all__ = ["KBEntry", "load_entries", "pick_surface_form", "to_document_case"]


def load_entries(kb_path: Path, include_auto_aliases: bool = True) -> list[KBEntry]:
    return load_kb_entries(kb_path, include_auto_aliases=include_auto_aliases)


def to_document_case(name: str) -> str:
    if not name:
        return name

    def title_word(word: str) -> str:
        if word.isupper() and len(word) <= 4 and any(ch.isdigit() for ch in word):
            return word
        if word.isupper() and len(word) <= 3:
            return word
        return word[:1].upper() + word[1:].lower() if word else word

    parts = re.split(r"(\s+|\(|\)|/)", name.strip())
    result: list[str] = []
    for part in parts:
        if not part or part.isspace() or part in {"(", ")", "/"}:
            result.append(part)
            continue
        if part.isupper() and len(part) <= 4 and any(ch.isdigit() for ch in part):
            result.append(part)
        elif "&" in part:
            result.append(part.upper())
        else:
            words = part.split("-")
            result.append("-".join(title_word(w) for w in words))
    return "".join(result)


def pick_surface_form(entry: KBEntry, rng: random.Random, alias_ratio: float) -> str:
    forms = entry.all_forms
    if len(forms) == 1 or rng.random() > alias_ratio:
        chosen = entry.canonical_name
    else:
        chosen = rng.choice(forms)

    # Keep compact uppercase codes as-is; title-case longer phrases
    if chosen.isupper() and len(chosen) <= 10 and " " not in chosen:
        return chosen
    if chosen.isupper() or chosen == entry.canonical_name:
        return to_document_case(chosen)
    return chosen
