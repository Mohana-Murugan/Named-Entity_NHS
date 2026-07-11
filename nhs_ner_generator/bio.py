"""BIO tagging utilities for NHS NER dataset generation."""

from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"\w+(?:[./'-]\w+)*|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    text: str


def tokenize(text: str) -> list[str]:
    """Tokenize words and keep punctuation as separate tokens."""
    return TOKEN_PATTERN.findall(text.strip())


def find_entity_spans(text: str, entity_names: list[str]) -> list[EntitySpan]:
    """Find non-overlapping entity spans, preferring longer names first."""
    spans: list[EntitySpan] = []
    occupied: list[tuple[int, int]] = []

    for name in sorted(set(entity_names), key=len, reverse=True):
        if not name or not name.strip():
            continue
        pattern = re.compile(re.escape(name.strip()), re.IGNORECASE)
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            spans.append(EntitySpan(start=start, end=end, text=text[start:end]))
            occupied.append((start, end))

    spans.sort(key=lambda span: span.start)
    return spans


def char_span_to_token_indices(text: str, tokens: list[str], start: int, end: int) -> list[int]:
    """Map a character span to token indices."""
    indices: list[int] = []
    cursor = 0
    for idx, token in enumerate(tokens):
        token_start = text.find(token, cursor)
        if token_start == -1:
            continue
        token_end = token_start + len(token)
        cursor = token_end
        if token_end <= start or token_start >= end:
            continue
        indices.append(idx)
    return indices


def spans_from_bio(tokens: list[str], tags: list[str], label_name: str = "NHS") -> list[str]:
    """Build human-readable entity spans, e.g. ['NHS: Royal London Hospital']."""
    spans: list[str] = []
    current: list[str] = []
    attach_left = {".", ",", ";", ":", "!", "?", ")", "'"}

    def join_tokens(parts: list[str]) -> str:
        text = ""
        for part in parts:
            if not text:
                text = part
            elif part in attach_left:
                text += part
            elif text.endswith(("(", "/", "-")):
                text += part
            else:
                text += f" {part}"
        return text

    def flush() -> None:
        if current:
            spans.append(f"{label_name}: {join_tokens(current)}")
            current.clear()

    for token, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            flush()
            current.append(token)
        elif tag.startswith("I-") and current:
            current.append(token)
        else:
            flush()
    flush()
    return spans


def annotate_bio(
    text: str,
    entity_names: list[str],
    b_label: str = "B-NHS",
    i_label: str = "I-NHS",
    include_spans: bool = True,
) -> dict[str, list]:
    """Create BIO-tagged example from text and known entity names."""
    tokens = tokenize(text)
    ner_tags = ["O"] * len(tokens)

    for span in find_entity_spans(text, entity_names):
        token_indices = char_span_to_token_indices(text, tokens, span.start, span.end)
        if not token_indices:
            continue
        ner_tags[token_indices[0]] = b_label
        for idx in token_indices[1:]:
            ner_tags[idx] = i_label

    example: dict[str, list] = {"tokens": tokens, "ner_tags": ner_tags}
    if include_spans:
        label_name = b_label.split("-", 1)[-1] if "-" in b_label else "NHS"
        example["spans"] = spans_from_bio(tokens, ner_tags, label_name=label_name)
    return example


def is_valid_example(example: dict[str, list[str]], expect_entities: bool) -> bool:
    """Validate token/tag alignment and optional entity presence."""
    tokens = example.get("tokens", [])
    tags = example.get("ner_tags", [])
    if not tokens or len(tokens) != len(tags):
        return False
    if expect_entities:
        return any(tag.startswith("B-") for tag in tags)
    return all(tag == "O" for tag in tags)


def strip_markdown_noise(text: str) -> str:
    """Remove common markdown wrappers while keeping readable content."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    return cleaned.strip()
