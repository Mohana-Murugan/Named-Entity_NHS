"""Dataset loading and label alignment for BioBERT token classification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

TOKEN_PATTERN = re.compile(r"\w+(?:[./'-]\w+)*|[^\w\s]", re.UNICODE)


def whitespace_tokenize(text: str) -> list[str]:
    """Tokenize like the NHS training dataset (words + separate punctuation)."""
    return TOKEN_PATTERN.findall(text.strip())


def load_json_split(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_dataset_from_json(dataset_dir: Path) -> DatasetDict:
    splits = {}
    mapping = {
        "train": "train.json",
        "validation": "validation.json",
        "test": "test.json",
    }
    for split_name, filename in mapping.items():
        path = dataset_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset split: {path}")
        splits[split_name] = Dataset.from_list(load_json_split(path))
    return DatasetDict(splits)


def load_dataset_from_disk(dataset_dir: Path) -> DatasetDict:
    hf_path = dataset_dir / "hf_dataset"
    if hf_path.exists():
        from datasets import load_from_disk

        return load_from_disk(str(hf_path))
    return load_dataset_from_json(dataset_dir)


def encode_labels(examples: dict[str, list[Any]], label2id: dict[str, int]) -> dict[str, list[int]]:
    return {"label_ids": [[label2id[tag] for tag in tags] for tags in examples["ner_tags"]]}


def tokenize_and_align_labels(
    examples: dict[str, list[Any]],
    tokenizer,
    label2id: dict[str, int],
    max_length: int,
) -> dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=max_length,
        padding=False,
    )

    all_labels: list[list[int]] = []
    for idx, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=idx)
        aligned: list[int] = []
        previous_word_id = None
        for word_id in word_ids:
            if word_id is None:
                aligned.append(-100)
            elif word_id != previous_word_id:
                tag = labels[word_id]
                aligned.append(tag if isinstance(tag, int) else label2id[tag])
            else:
                aligned.append(-100)
            previous_word_id = word_id
        all_labels.append(aligned)

    tokenized["labels"] = all_labels
    return tokenized


def spans_from_bio(tokens: list[str], tags: list[str]) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    current_tokens: list[str] = []
    start_idx: int | None = None

    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if current_tokens and start_idx is not None:
                entities.append(_make_entity(current_tokens, start_idx, idx - 1))
            current_tokens = [tokens[idx]]
            start_idx = idx
        elif tag.startswith("I-") and current_tokens:
            current_tokens.append(tokens[idx])
        else:
            if current_tokens and start_idx is not None:
                entities.append(_make_entity(current_tokens, start_idx, idx - 1))
            current_tokens = []
            start_idx = None

    if current_tokens and start_idx is not None:
        entities.append(_make_entity(current_tokens, start_idx, len(tokens) - 1))

    return entities


def _make_entity(token_slice: list[str], start: int, end: int) -> dict[str, Any]:
    return {
        "text": " ".join(token_slice),
        "start_token": start,
        "end_token": end,
        "label": "NHS",
    }


def extract_bold_nhs_entities(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract NHS names from markdown **bold** spans and return plain text + entities."""
    plain_parts: list[str] = []
    entities: list[dict[str, Any]] = []
    pos = 0
    cursor = 0

    while cursor < len(raw_text):
        if raw_text[cursor : cursor + 2] == "**":
            end = raw_text.find("**", cursor + 2)
            if end == -1:
                plain_parts.append("**")
                pos += 2
                cursor += 2
                continue
            name = raw_text[cursor + 2 : end]
            start = pos
            plain_parts.append(name)
            pos += len(name)
            entities.append(
                {
                    "text": name,
                    "start": start,
                    "end": pos,
                    "label": "NHS",
                    "source": "markdown_bold",
                }
            )
            cursor = end + 2
            continue

        plain_parts.append(raw_text[cursor])
        pos += 1
        cursor += 1

    return "".join(plain_parts), entities


def has_markdown_bold(text: str) -> bool:
    return bool(re.search(r"\*\*.+?\*\*", text, flags=re.DOTALL))


TRAILING_PUNCT = ".,;:!?"


def trim_entity_spans(text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trimmed: list[dict[str, Any]] = []
    for entity in entities:
        start, end = entity["start"], entity["end"]
        while end > start and text[end - 1] in TRAILING_PUNCT:
            end -= 1
        if end <= start:
            continue
        trimmed.append({**entity, "start": start, "end": end, "text": text[start:end]})
    return trimmed


def split_entities_on_punctuation(text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split merged model spans at commas and periods into separate candidate entities."""
    split: list[dict[str, Any]] = []

    for entity in entities:
        start, end = entity["start"], entity["end"]
        chunk = text[start:end]
        if "," not in chunk and "." not in chunk:
            split.append(entity)
            continue

        cursor = start
        for part in re.split(r"[,]", chunk):
            part = part.strip().strip(".")
            if len(part) < 2:
                continue
            idx = text.find(part, cursor, end)
            if idx == -1:
                idx = text.find(part, start, end)
            if idx == -1:
                continue
            part_end = idx + len(part)
            split.append(
                {
                    **entity,
                    "text": text[idx:part_end],
                    "start": idx,
                    "end": part_end,
                }
            )
            cursor = part_end

    return split if split else entities


def char_spans_from_token_entities(text: str, tokens: list[str], entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    cursor = 0
    token_offsets: list[tuple[int, int]] = []
    for token in tokens:
        start = text.find(token, cursor)
        if start == -1:
            token_offsets.append((cursor, cursor + len(token)))
            cursor += len(token) + 1
            continue
        end = start + len(token)
        token_offsets.append((start, end))
        cursor = end

    for entity in entities:
        start_token = entity["start_token"]
        end_token = entity["end_token"]
        if start_token < len(token_offsets) and end_token < len(token_offsets):
            start_char = token_offsets[start_token][0]
            end_char = token_offsets[end_token][1]
            enriched.append(
                {
                    **entity,
                    "start": start_char,
                    "end": end_char,
                    "text": text[start_char:end_char],
                }
            )
    return enriched
