#!/usr/bin/env python3
"""Generate realistic clinical NER data for tagging NHS names (from NHS_KB)."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "nhs_ner_generator"))

from bio import annotate_bio, is_valid_example  # noqa: E402

LABEL_LIST = ["O", "B-NHS", "I-NHS"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}

PATIENT_NAMES = [
    "Sarah Johnson",
    "Michael Taylor",
    "Emma Williams",
    "James Brown",
    "Olivia Davies",
    "Daniel Wilson",
    "Sophie Evans",
    "Thomas Roberts",
    "Charlotte Hughes",
    "William Morgan",
    "Amira Khan",
    "Noah Patel",
    "Grace Campbell",
    "Harry Mitchell",
    "Isla Thompson",
]

SINGLE_TEMPLATES = [
    "Patient {patient} attended {entity} after referral from primary care.",
    "Patient {patient} was assessed at {entity} following referral for cognitive decline.",
    "Community follow-up was coordinated by {entity} with no further intervention required.",
    "Her final review was completed by {entity} and discharge planning was updated.",
    "Referral sent to {entity} following GP review this morning.",
    "Ongoing care delegated to {entity} under shared care protocol.",
    "Specialist reviews were carried out by {entity} during this admission.",
    "Additional mental health support was provided through {entity}.",
    "Follow-up appointments were arranged through {entity} before discharge.",
    "The care coordinator contacted {entity} regarding ongoing support.",
    "Urgent referral made to {entity} due to worsening symptoms.",
    "Discharge plan includes follow-up at {entity} within two weeks.",
    "Please update the record to show referral to {entity}.",
    "Patient advised to contact {entity} if symptoms recur.",
    "On discharge, patient to attend {entity} for follow-up.",
    "Letter sent to {entity} requesting MDT input.",
    "Discussed options; {patient} agrees to engagement with {entity}.",
    "Seen in clinic. Plan: refer to {entity}.",
    "R/V at {entity} in 4/52.",
    "Hi team, please arrange transport to {entity} for tomorrow's appointment.",
]

MULTI_TEMPLATES = [
    (
        "Patient {patient} attended {entity1} after referral. "
        "She subsequently received assessments at {entity2} and {entity3}."
    ),
    (
        "Community follow-up was coordinated by {entity1}, and her final review "
        "was completed by {entity2} with no further intervention required."
    ),
    (
        "Specialist reviews were carried out by {entity1} and {entity2}. "
        "Additional mental health support was provided through {entity3}."
    ),
    (
        "Patient {patient} was assessed at {entity1} following referral. "
        "Follow-up continued at {entity2} and {entity3}."
    ),
    (
        "Care pathway updated: initial contact at {entity1}, then {entity2}, "
        "with discharge planning via {entity3}."
    ),
    (
        "Patient transferred from {entity1} to {entity2} for specialist input, "
        "with community support from {entity3}."
    ),
    (
        "Please coordinate between {entity1} and {entity2}; "
        "copy {entity3} on all correspondence."
    ),
]

LONG_TEMPLATES = [
    (
        "Patient {patient} attended {entity1} after referral from primary care. "
        "She subsequently received assessments at {entity2}, {entity3}, and {entity4}. "
        "Community follow-up was coordinated by {entity5}, and her final review was completed by {entity6}."
    ),
    (
        "Patient {patient} was assessed at {entity1} following referral for cognitive decline. "
        "Specialist reviews were carried out by {entity2} and {entity3}. "
        "Additional mental health support was provided through {entity4} and {entity5}. "
        "Follow-up appointments were arranged through {entity6}."
    ),
]

NEGATIVE_TEMPLATES = [
    "Patient {patient} was reviewed in clinic today with no change to treatment plan.",
    "Blood results reviewed for {patient}; no urgent action required at this time.",
    "Follow-up appointment scheduled for next month at the local surgery.",
    "Patient {patient} declined further intervention at this stage.",
    "No safeguarding concerns identified during review of {patient}.",
    "Stable on current medication. Continue current plan for {patient}.",
    "Hi, please send the updated clinic schedule when convenient.",
    "Patient discharged home with standard safety-net advice.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clinical-style NHS NER dataset")
    parser.add_argument("--kb-path", type=Path, default=PROJECT_ROOT / "NHS_KB.xlsx")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output")
    parser.add_argument(
        "--extra-examples",
        type=int,
        default=1500,
        help="Extra multi-entity / negative examples beyond one-per-name coverage",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_kb_names(kb_path: Path) -> list[str]:
    """Load NHS names only (Canonical_Name). Codes are ignored."""
    df = pd.read_excel(kb_path)
    if "Canonical_Name" not in df.columns:
        raise ValueError("NHS_KB.xlsx must contain a Canonical_Name column")
    names = df["Canonical_Name"].dropna().astype(str).str.strip().tolist()
    return [name for name in names if name]


def to_document_case(name: str) -> str:
    """Convert KB canonical names to mixed case seen in clinical notes."""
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


def encode_example(example: dict[str, Any]) -> dict[str, Any]:
    """Convert string BIO tags to integer IDs and keep spans."""
    tags = example["ner_tags"]
    return {
        "tokens": example["tokens"],
        "ner_tags": [LABEL2ID[tag] for tag in tags],
        "spans": example.get("spans", []),
    }


def split_dataset(
    examples: list[dict[str, Any]],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = examples.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def make_single(name: str, rng: random.Random) -> dict[str, Any] | None:
    patient = rng.choice(PATIENT_NAMES)
    entity = to_document_case(name)
    text = rng.choice(SINGLE_TEMPLATES).format(patient=patient, entity=entity)
    example = annotate_bio(text, [entity], b_label="B-NHS", i_label="I-NHS")
    if not is_valid_example(example, expect_entities=True):
        # Fall back to uppercase KB form if casing broke matching
        text = rng.choice(SINGLE_TEMPLATES).format(patient=patient, entity=name)
        example = annotate_bio(text, [name], b_label="B-NHS", i_label="I-NHS")
        if not is_valid_example(example, expect_entities=True):
            return None
    return encode_example(example)


def make_multi(names: list[str], rng: random.Random, long: bool = False) -> dict[str, Any] | None:
    patient = rng.choice(PATIENT_NAMES)
    k = 6 if long else 3
    picked_raw = rng.sample(names, k=min(k, len(names)))
    picked = [to_document_case(n) for n in picked_raw]
    if long:
        text = rng.choice(LONG_TEMPLATES).format(
            patient=patient,
            entity1=picked[0],
            entity2=picked[1],
            entity3=picked[2],
            entity4=picked[3],
            entity5=picked[4],
            entity6=picked[5],
        )
    else:
        text = rng.choice(MULTI_TEMPLATES).format(
            patient=patient,
            entity1=picked[0],
            entity2=picked[1],
            entity3=picked[2],
        )
    example = annotate_bio(text, picked, b_label="B-NHS", i_label="I-NHS")
    if not is_valid_example(example, expect_entities=True):
        return None
    return encode_example(example)


def make_negative(rng: random.Random) -> dict[str, Any]:
    patient = rng.choice(PATIENT_NAMES)
    text = rng.choice(NEGATIVE_TEMPLATES).format(patient=patient)
    example = annotate_bio(text, [], b_label="B-NHS", i_label="I-NHS")
    return encode_example(example)


def generate_examples(names: list[str], extra_examples: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    seen_tokens: set[tuple[str, ...]] = set()

    # Full coverage: at least one positive example per NHS name
    for name in names:
        example = make_single(name, rng)
        if example is None:
            continue
        key = tuple(example["tokens"])
        if key in seen_tokens:
            # Slightly vary by retrying once
            example = make_single(name, rng)
            if example is None:
                continue
            key = tuple(example["tokens"])
        seen_tokens.add(key)
        examples.append(example)

    # Extra realistic multi-entity / negative samples
    target = len(examples) + extra_examples
    attempts = 0
    while len(examples) < target and attempts < extra_examples * 20:
        attempts += 1
        roll = rng.random()
        if roll < 0.12:
            example = make_negative(rng)
        elif roll < 0.30:
            example = make_multi(names, rng, long=True)
        else:
            example = make_multi(names, rng, long=False)
        if example is None:
            continue
        key = tuple(example["tokens"])
        if key in seen_tokens:
            continue
        seen_tokens.add(key)
        examples.append(example)

    return examples


def export_splits(splits: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        path = output_dir / f"{split_name}.json"
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(rows)} examples to {path}")

    hf = DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()})
    hf.save_to_disk(str(output_dir / "hf_dataset"))

    (output_dir / "label_list.json").write_text(
        json.dumps(LABEL_LIST, indent=2),
        encoding="utf-8",
    )
    (output_dir / "label2id.json").write_text(
        json.dumps(LABEL2ID, indent=2),
        encoding="utf-8",
    )

    covered = sum(1 for rows in splits.values() for r in rows if any(t == 1 for t in r["ner_tags"]))
    negatives = sum(1 for rows in splits.values() for r in rows if r["spans"] == [])
    meta = {
        "task": "NHS name NER (BIO)",
        "labels": LABEL_LIST,
        "label2id": LABEL2ID,
        "source_kb": "NHS_KB.xlsx (Canonical_Name only)",
        "fields": ["tokens", "ner_tags", "spans"],
        "num_examples": {k: len(v) for k, v in splits.items()},
        "positive_examples": covered,
        "negative_examples": negatives,
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Hugging Face dataset to {output_dir / 'hf_dataset'}")


def main() -> None:
    args = parse_args()
    names = load_kb_names(args.kb_path)
    print(f"Loaded {len(names)} NHS names from {args.kb_path} (codes ignored)")
    examples = generate_examples(names, args.extra_examples, args.seed)
    print(f"Generated {len(examples)} examples")
    splits = split_dataset(examples, args.seed)
    export_splits(splits, args.output_dir)


if __name__ == "__main__":
    main()
