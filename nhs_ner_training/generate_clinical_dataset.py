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

from datasets import Dataset, DatasetDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "nhs_ner_generator"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bio import annotate_bio, is_valid_example  # noqa: E402
from kb_entries import KBEntry, load_kb_entries, write_aliases_template  # noqa: E402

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
    parser.add_argument(
        "--alias-ratio",
        type=float,
        default=0.45,
        help="Probability of using an alias/short-form instead of canonical name",
    )
    parser.add_argument(
        "--write-alias-template",
        action="store_true",
        help="Write NHS_KB_aliases_template.csv for review, then exit",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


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


def pick_surface_form(entry: KBEntry, rng: random.Random, alias_ratio: float) -> str:
    """Choose canonical or alias, then apply document casing when useful."""
    forms = entry.all_forms
    if len(forms) == 1 or rng.random() > alias_ratio:
        chosen = entry.canonical_name
    else:
        chosen = rng.choice(forms)

    if chosen.isupper() and len(chosen) <= 8 and " " not in chosen:
        return chosen
    if chosen.isupper() or chosen == entry.canonical_name:
        return to_document_case(chosen)
    return chosen


def encode_example(example: dict[str, Any]) -> dict[str, Any]:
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


def make_single(
    entry: KBEntry,
    rng: random.Random,
    alias_ratio: float,
) -> dict[str, Any] | None:
    patient = rng.choice(PATIENT_NAMES)
    entity = pick_surface_form(entry, rng, alias_ratio)
    text = rng.choice(SINGLE_TEMPLATES).format(patient=patient, entity=entity)
    example = annotate_bio(text, [entity], b_label="B-NHS", i_label="I-NHS")
    if not is_valid_example(example, expect_entities=True):
        text = rng.choice(SINGLE_TEMPLATES).format(
            patient=patient, entity=entry.canonical_name
        )
        example = annotate_bio(
            text, [entry.canonical_name], b_label="B-NHS", i_label="I-NHS"
        )
        if not is_valid_example(example, expect_entities=True):
            return None
    return encode_example(example)


def make_multi(
    entries: list[KBEntry],
    rng: random.Random,
    alias_ratio: float,
    long: bool = False,
) -> dict[str, Any] | None:
    patient = rng.choice(PATIENT_NAMES)
    k = 6 if long else 3
    picked_entries = rng.sample(entries, k=min(k, len(entries)))
    picked = [pick_surface_form(e, rng, alias_ratio) for e in picked_entries]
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


def generate_examples(
    entries: list[KBEntry],
    extra_examples: int,
    seed: int,
    alias_ratio: float,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    seen_tokens: set[tuple[str, ...]] = set()

    for entry in entries:
        example = make_single(entry, rng, alias_ratio)
        if example is None:
            continue
        key = tuple(example["tokens"])
        if key in seen_tokens:
            example = make_single(entry, rng, alias_ratio)
            if example is None:
                continue
            key = tuple(example["tokens"])
        seen_tokens.add(key)
        examples.append(example)

        if entry.aliases and rng.random() < 0.35:
            alias_example = make_single(entry, rng, alias_ratio=1.0)
            if alias_example is not None:
                alias_key = tuple(alias_example["tokens"])
                if alias_key not in seen_tokens:
                    seen_tokens.add(alias_key)
                    examples.append(alias_example)

    target = len(examples) + extra_examples
    attempts = 0
    while len(examples) < target and attempts < extra_examples * 20:
        attempts += 1
        roll = rng.random()
        if roll < 0.12:
            example = make_negative(rng)
        elif roll < 0.30:
            example = make_multi(entries, rng, alias_ratio, long=True)
        else:
            example = make_multi(entries, rng, alias_ratio, long=False)
        if example is None:
            continue
        key = tuple(example["tokens"])
        if key in seen_tokens:
            continue
        seen_tokens.add(key)
        examples.append(example)

    return examples


def export_splits(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    alias_stats: dict[str, Any],
) -> None:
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
        "source_kb": "NHS_KB.xlsx (Canonical_Name + aliases)",
        "fields": ["tokens", "ner_tags", "spans"],
        "num_examples": {k: len(v) for k, v in splits.items()},
        "positive_examples": covered,
        "negative_examples": negatives,
        "alias_stats": alias_stats,
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved Hugging Face dataset to {output_dir / 'hf_dataset'}")


def main() -> None:
    args = parse_args()
    if args.write_alias_template:
        out = write_aliases_template(args.kb_path)
        print(f"Wrote alias template: {out}")
        return

    entries = load_kb_entries(args.kb_path, include_auto_aliases=True)
    with_aliases = sum(1 for e in entries if e.aliases)
    total_aliases = sum(len(e.aliases) for e in entries)
    print(
        f"Loaded {len(entries)} NHS names from {args.kb_path} "
        f"({with_aliases} with aliases, {total_aliases} alias forms)"
    )
    examples = generate_examples(
        entries, args.extra_examples, args.seed, alias_ratio=args.alias_ratio
    )
    print(f"Generated {len(examples)} examples")
    splits = split_dataset(examples, args.seed)
    export_splits(
        splits,
        args.output_dir,
        alias_stats={
            "entries": len(entries),
            "entries_with_aliases": with_aliases,
            "total_alias_forms": total_aliases,
            "alias_ratio": args.alias_ratio,
        },
    )


if __name__ == "__main__":
    main()
