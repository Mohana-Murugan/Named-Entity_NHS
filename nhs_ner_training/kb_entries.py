"""Load NHS KB entries with optional aliases and auto short-forms."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

from config import PROJECT_ROOT

# Phrase-level replacements used to build short forms for training/matching.
# Longer phrases must come first.
PHRASE_ABBREVIATIONS = {
    "COMMUNITY MENTAL HEALTH": "CMHT",
    "COMM MENTAL HEALTH": "CMHT",
    "MENTAL HEALTH": "MH",
    "HOME TREATMENT TEAM": "HTT",
    "CRISIS RESOLUTION": "CRT",
    "LEARNING DISABILITIES": "LD",
    "SUBSTANCE MISUSE": "SMS",
    "PRIMARY CARE": "PC",
    "OUTPATIENT": "OPD",
    "ACCIDENT AND EMERGENCY": "A&E",
    "EMERGENCY DEPARTMENT": "ED",
    "NATIONAL HEALTH SERVICE": "NHS",
}


WORD_ABBREVIATIONS = {
    "COMMUNITY": "COMM",
    "HOSPITAL": "HOSP",
    "SERVICE": "SVC",
    "SERVICES": "SVCS",
    "CENTRE": "CTR",
    "CENTER": "CTR",
    "DEPARTMENT": "DEPT",
    "TREATMENT": "TX",
    "TEAM": "TM",
    "CLINIC": "CLN",
    "FOUNDATION": "FT",
    "TRUST": "TR",
}


def _cmht_style_aliases(name: str) -> list[str]:
    """Map COMM MENTAL HEALTH (...) / COMM MENTAL HEALTH AW1 → CMHT NTH1 / CMHT AW1."""
    upper = " ".join(name.upper().split())
    out: list[str] = []

    paren = re.match(r"^COMM(?:UNITY)?\s+MENTAL\s+HEALTH\s*\(([^)]+)\)\s*$", upper)
    if paren:
        code = paren.group(1).strip()
        if code:
            out.extend([f"CMHT {code}", f"CMHT ({code})", f"CMHT{code}"])
        return out

    spaced = re.match(r"^COMM(?:UNITY)?\s+MENTAL\s+HEALTH\s+(.+)$", upper)
    if spaced:
        rest = spaced.group(1).strip()
        if rest:
            out.extend([f"CMHT {rest}", f"CMHT-{rest}"])
        return out

    if upper in {"COMM MENTAL HEALTH", "COMMUNITY MENTAL HEALTH"}:
        out.append("CMHT")
    return out


def _parenthetical_parts(name: str) -> list[str]:
    """
    Expand NAME (CODE) into usable short/partial forms.

    Example:
      OLD AGE PSYCHIATRY (NT1) →
        OLD AGE PSYCHIATRY, NT1, OLD AGE PSYCHIATRY NT1, OLD AGE PSYCHIATRY-NT1
    """
    match = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", name.strip())
    if not match:
        return []
    base, inner = match.group(1).strip(), match.group(2).strip()
    out: list[str] = []
    if base:
        out.append(base)
    if inner and len(inner) >= 2:
        out.append(inner)
    # Space / hyphen forms as written in clinical notes (no parentheses)
    if base and inner:
        out.extend(
            [
                f"{base} {inner}",
                f"{base}-{inner}",
                f"{base} - {inner}",
            ]
        )
    return out


def _dash_variants(name: str) -> list[str]:
    """AIREDALE - ACDAT → AIREDALE ACDAT / AIREDALE-ACDAT."""
    upper = name.strip()
    if " - " not in upper and "–" not in upper and "—" not in upper:
        return []
    compact = re.sub(r"\s*[-–—]\s*", " ", upper)
    hyphen = re.sub(r"\s*[-–—]\s*", "-", upper)
    out = []
    if compact != upper:
        out.append(compact)
    if hyphen != upper:
        out.append(hyphen)
    return out


def _phrase_and_word_aliases(name: str) -> list[str]:
    upper = name.upper()
    out: list[str] = []
    for full, abbr in PHRASE_ABBREVIATIONS.items():
        if full in upper:
            out.append(upper.replace(full, abbr))
            # Only apply the longest matching phrase once for clarity
            break
    replaced = upper
    for full, abbr in WORD_ABBREVIATIONS.items():
        if re.search(rf"\b{re.escape(full)}\b", replaced):
            replaced = re.sub(rf"\b{re.escape(full)}\b", abbr, replaced)
    if replaced != upper:
        out.append(replaced)
    words = [w for w in re.findall(r"[A-Za-z0-9]+", upper) if w]
    if len(words) >= 3:
        initials = "".join(w[0] for w in words if w.isalpha())
        if 2 <= len(initials) <= 6:
            out.append(initials)
    return out


def derive_auto_aliases(canonical_name: str, max_aliases: int = 8) -> list[str]:
    """Generate short-form candidates from a canonical NHS name."""
    canonical = " ".join(canonical_name.split()).strip()
    if not canonical:
        return []

    candidates: list[str] = []
    candidates.extend(_cmht_style_aliases(canonical))
    candidates.extend(_parenthetical_parts(canonical))
    candidates.extend(_dash_variants(canonical))
    candidates.extend(_phrase_and_word_aliases(canonical))

    unique: list[str] = []
    seen = {canonical.casefold()}
    for alias in candidates:
        text = " ".join(alias.split()).strip()
        if not text:
            continue
        # Avoid ultra-short ambiguous forms (e.g. "MH", "ED") unless multi-token/digit.
        if len(text) < 4 and " " not in text and not any(ch.isdigit() for ch in text):
            continue
        if len(text) < 3:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(text)
        if len(unique) >= max_aliases:
            break
    return unique


@dataclass(frozen=True)
class KBEntry:
    code: str
    canonical_name: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def all_forms(self) -> list[str]:
        """Canonical + aliases, unique, longest first for matching preference."""
        forms: list[str] = []
        seen: set[str] = set()
        for value in (self.canonical_name, *self.aliases):
            text = " ".join(str(value).split()).strip()
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            forms.append(text)
        forms.sort(key=len, reverse=True)
        return forms


def _split_alias_cell(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    parts = re.split(r"[|;,]", text)
    return [" ".join(part.split()).strip() for part in parts if part.strip()]


def _load_alias_map_from_sheet(path: Path) -> dict[str, list[str]]:
    """Optional sheet named Aliases with columns Code, Alias (or Aliases)."""
    try:
        xl = pd.ExcelFile(path)
    except Exception:
        return {}
    sheet_name = None
    for candidate in xl.sheet_names:
        if candidate.strip().lower() in {"aliases", "alias"}:
            sheet_name = candidate
            break
    if sheet_name is None:
        return {}

    df = pd.read_excel(path, sheet_name=sheet_name)
    cols = {c.lower(): c for c in df.columns}
    if "code" not in cols:
        return {}
    alias_col = cols.get("alias") or cols.get("aliases")
    if not alias_col:
        return {}

    mapping: dict[str, list[str]] = {}
    for row in df.itertuples(index=False):
        code = str(getattr(row, cols["code"])).strip()
        raw_alias = getattr(row, alias_col)
        if not code or code.lower() == "nan":
            continue
        mapping.setdefault(code, []).extend(_split_alias_cell(raw_alias))
    return mapping


def load_kb_entries(
    kb_path: Path | None = None,
    *,
    include_auto_aliases: bool = True,
    max_auto_aliases: int = 8,
) -> list[KBEntry]:
    """
    Load KB rows with aliases from:
    1) optional `Aliases` column on the main sheet (separated by | ; ,)
    2) optional `Aliases` sheet with Code + Alias/Aliases
    3) auto-derived short forms (enabled by default)
    """
    path = Path(kb_path or PROJECT_ROOT / "NHS_KB.xlsx")
    df = pd.read_excel(path)
    required = {"Code", "Canonical_Name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    alias_col = None
    for col in df.columns:
        if str(col).strip().lower() in {"aliases", "alias"}:
            alias_col = col
            break

    sheet_alias_map = _load_alias_map_from_sheet(path)
    entries: list[KBEntry] = []

    for row in df.itertuples(index=False):
        code = str(getattr(row, "Code")).strip()
        canonical = str(getattr(row, "Canonical_Name")).strip()
        if not code or not canonical or canonical.lower() == "nan":
            continue

        aliases: list[str] = []
        if alias_col is not None:
            aliases.extend(_split_alias_cell(getattr(row, alias_col)))
        aliases.extend(sheet_alias_map.get(code, []))
        if include_auto_aliases:
            aliases.extend(derive_auto_aliases(canonical, max_aliases=max_auto_aliases))

        # De-dupe while preserving order
        seen = {canonical.casefold()}
        clean_aliases: list[str] = []
        for alias in aliases:
            text = " ".join(str(alias).split()).strip()
            key = text.casefold()
            if not text or key in seen:
                continue
            seen.add(key)
            clean_aliases.append(text)

        entries.append(
            KBEntry(code=code, canonical_name=canonical, aliases=tuple(clean_aliases))
        )

    if not entries:
        raise ValueError(f"No NHS names found in {path}")
    return entries


@lru_cache(maxsize=8)
def cached_kb_entries(kb_path: str, include_auto_aliases: bool = True) -> tuple[KBEntry, ...]:
    return tuple(
        load_kb_entries(Path(kb_path), include_auto_aliases=include_auto_aliases)
    )


def iter_match_forms(entries: Iterable[KBEntry]) -> list[tuple[str, str, str]]:
    """
    Flatten entries to (code, canonical_name, surface_form) for regex matching.
    Canonical forms are always kept. Ambiguous shared aliases are dropped.
    """
    canonical_keys = {e.canonical_name.casefold() for e in entries}

    alias_codes: dict[str, set[str]] = {}
    for entry in entries:
        for form in entry.aliases:
            variants = [form]
            if "(" in form:
                compact = re.sub(r"\s+\(", "(", form)
                spaced = re.sub(r"\s*\(", " (", compact)
                variants.extend([compact, spaced])
            for variant in variants:
                alias_codes.setdefault(variant.casefold(), set()).add(entry.code)

    rows: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        forms = [entry.canonical_name, *entry.aliases]
        for form in forms:
            is_canonical = form.casefold() == entry.canonical_name.casefold()
            variants = [form]
            if "(" in form:
                compact = re.sub(r"\s+\(", "(", form)
                spaced = re.sub(r"\s*\(", " (", compact)
                variants.extend([compact, spaced])
            for variant in variants:
                key = variant.casefold()
                if not is_canonical:
                    # Drop aliases claimed by multiple codes, or that equal another canonical
                    if key in canonical_keys and key != entry.canonical_name.casefold():
                        continue
                    if len(alias_codes.get(key, set())) > 1:
                        continue
                item_key = (entry.code, key)
                if item_key in seen:
                    continue
                seen.add(item_key)
                rows.append((entry.code, entry.canonical_name, variant))
    rows.sort(key=lambda item: len(item[2]), reverse=True)
    return rows


def write_aliases_template(
    kb_path: Path,
    output_path: Path | None = None,
    max_auto_aliases: int = 6,
) -> Path:
    """
    Write a CSV template of auto aliases for review/editing.
    Columns: Code, Canonical_Name, Aliases (pipe-separated).
    """
    entries = load_kb_entries(kb_path, include_auto_aliases=True, max_auto_aliases=max_auto_aliases)
    out = Path(output_path or Path(kb_path).with_name("NHS_KB_aliases_template.csv"))
    rows = [
        {
            "Code": e.code,
            "Canonical_Name": e.canonical_name,
            "Aliases": " | ".join(e.aliases),
        }
        for e in entries
        if e.aliases
    ]
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
