#!/usr/bin/env python3
"""Generate contextual BIO-tagged NHS NER training data."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from datasets import Dataset, DatasetDict
from tqdm import tqdm

from augment import ServiceEntry, all_surface_forms, build_service_entries, pick_surface_form
from bio import annotate_bio, is_valid_example, strip_markdown_noise
from config import GeneratorConfig
from templates import (
    TEMPLATES,
    build_llm_user_prompt,
    choose_template,
    render_template_example,
    LLM_SYSTEM_PROMPT,
)


def load_kb(kb_path: Path) -> list[dict[str, str]]:
    df = pd.read_excel(kb_path)
    required = {"Code", "Canonical_Name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"KB file missing columns: {sorted(missing)}")
    records = df[["Code", "Canonical_Name"]].dropna().to_dict(orient="records")
    if not records:
        raise ValueError(f"No records found in {kb_path}")
    return records


def split_dataset(
    examples: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = examples.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def call_groq_llm(
    config: GeneratorConfig,
    user_prompt: str,
    temperature: float = 0.8,
) -> str:
    if not config.groq_api_key:
        raise RuntimeError("Groq API key not found. Set GROQ_API_KEY or Grog_API in .env")

    headers = {
        "Authorization": f"Bearer {config.groq_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.model_name,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 256,
    }
    response = requests.post(
        config.groq_base_url,
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def generate_text(
    config: GeneratorConfig,
    template_name: str,
    entities: list[str],
    negative: bool,
    rng: random.Random,
) -> tuple[str, str]:
    template = next(t for t in TEMPLATES if t.name == template_name)

    if config.use_llm:
        prompt = build_llm_user_prompt(template, entities, negative=negative)
        for attempt in range(config.max_retries):
            try:
                text = strip_markdown_noise(call_groq_llm(config, prompt))
                if text:
                    return text, "llm"
            except Exception:
                if attempt == config.max_retries - 1:
                    break
                time.sleep(1.5 * (attempt + 1))

    text = render_template_example(template, entities, rng, negative=negative)
    return text, "template"


def plan_coverage_examples(
    entries: list[ServiceEntry],
    rng: random.Random,
    negative_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """One positive example per NHS service, plus optional negatives."""
    plans = [
        {"negative": False, "entity_count": 1, "fixed_entries": [entry]}
        for entry in entries
    ]
    num_negative = int(len(entries) * negative_ratio)
    for _ in range(num_negative):
        plans.append({"negative": True, "entity_count": 0, "fixed_entries": None})
    rng.shuffle(plans)
    return plans


def plan_examples(config: GeneratorConfig, rng: random.Random, entries: list[ServiceEntry]) -> list[dict[str, Any]]:
    if config.one_per_entity:
        return plan_coverage_examples(entries, rng, config.negative_ratio)

    plans: list[dict[str, Any]] = []
    num_negative = int(config.num_examples * config.negative_ratio)
    num_positive = config.num_examples - num_negative
    num_multi = int(num_positive * config.multi_entity_ratio)
    num_single = num_positive - num_multi

    for _ in range(num_single):
        plans.append({"negative": False, "entity_count": 1, "fixed_entries": None})
    for _ in range(num_multi):
        count = rng.randint(2, config.max_entities_per_example)
        plans.append({"negative": False, "entity_count": count, "fixed_entries": None})
    for _ in range(num_negative):
        plans.append({"negative": True, "entity_count": 0, "fixed_entries": None})

    rng.shuffle(plans)
    return plans


def build_example(
    config: GeneratorConfig,
    plan: dict[str, Any],
    entries: list[ServiceEntry],
    rng: random.Random,
) -> dict[str, Any] | None:
    template = choose_template(rng)
    negative = plan["negative"]

    selected_entries: list[ServiceEntry] = []
    prompt_entities: list[str] = []
    surface_forms: list[str] = []
    annotation_forms: list[str] = []

    if not negative:
        if plan.get("fixed_entries"):
            selected_entries = plan["fixed_entries"]
        else:
            selected_entries = rng.sample(
                entries,
                k=min(plan["entity_count"], len(entries)),
            )
        prompt_entities = [entry.canonical_name for entry in selected_entries]
        surface_forms = [
            pick_surface_form(entry, rng) if not config.use_llm else entry.canonical_name
            for entry in selected_entries
        ]
        for entry in selected_entries:
            annotation_forms.extend(all_surface_forms(entry))
        annotation_forms = list(dict.fromkeys(annotation_forms))

    text, source = generate_text(
        config=config,
        template_name=template.name,
        entities=prompt_entities if config.use_llm else surface_forms,
        negative=negative,
        rng=rng,
    )

    example = annotate_bio(
        text=text,
        entity_names=annotation_forms if not negative else [],
        b_label=config.b_label,
        i_label=config.i_label,
    )

    if not is_valid_example(example, expect_entities=not negative):
        # Retry once with template fallback for reliability
        text = render_template_example(template, surface_forms, rng, negative=negative)
        example = annotate_bio(
            text=text,
            entity_names=annotation_forms,
            b_label=config.b_label,
            i_label=config.i_label,
        )
        source = "template_retry"
        if not is_valid_example(example, expect_entities=not negative):
            return None

    metadata = {
        "source": source,
        "template": template.name,
        "negative": negative,
        "entity_codes": [e.code for e in selected_entries],
        "entity_names": [e.canonical_name for e in selected_entries],
        "surface_forms": surface_forms,
        "text": text,
    }
    return {**example, **metadata}


def load_checkpoint(checkpoint_path: Path) -> list[dict[str, Any]]:
    if not checkpoint_path.exists():
        return []
    examples: list[dict[str, Any]] = []
    with checkpoint_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def append_checkpoint(checkpoint_path: Path, example: dict[str, Any]) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")


def filter_pending_plans(
    plans: list[dict[str, Any]],
    existing_examples: list[dict[str, Any]],
    target_negative_count: int,
) -> list[dict[str, Any]]:
    covered_codes: set[str] = set()
    neg_count = 0
    for example in existing_examples:
        if example.get("negative"):
            neg_count += 1
        else:
            covered_codes.update(example.get("entity_codes", []))

    pending: list[dict[str, Any]] = []
    negatives_needed = max(0, target_negative_count - neg_count)

    for plan in plans:
        if plan["negative"]:
            if negatives_needed > 0:
                pending.append(plan)
                negatives_needed -= 1
            continue

        fixed_entries = plan.get("fixed_entries")
        if fixed_entries and fixed_entries[0].code in covered_codes:
            continue
        pending.append(plan)

    return pending


def export_coverage_report(
    splits: dict[str, list[dict[str, Any]]],
    all_codes: set[str],
    output_dir: Path,
) -> None:
    covered: set[str] = set()
    for items in splits.values():
        for item in items:
            covered.update(item.get("entity_codes", []))

    missing = sorted(all_codes - covered)
    report = {
        "total_kb_entities": len(all_codes),
        "covered_entities": len(covered),
        "missing_entities": len(missing),
        "coverage_pct": round(100 * len(covered) / len(all_codes), 2) if all_codes else 0,
        "missing_codes": missing[:50],
    }
    (output_dir / "coverage_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(
        f"Entity coverage: {report['covered_entities']}/{report['total_kb_entities']} "
        f"({report['coverage_pct']}%)"
    )


def generate_dataset(config: GeneratorConfig) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(config.seed)
    records = load_kb(config.kb_path)
    entries = build_service_entries(records, rng)
    all_codes = {entry.code for entry in entries}

    if config.one_per_entity:
        config.num_examples = len(entries) + int(len(entries) * config.negative_ratio)

    plans = plan_examples(config, rng, entries)
    checkpoint_path = config.output_dir / "checkpoint.jsonl"
    examples: list[dict[str, Any]] = (
        load_checkpoint(checkpoint_path) if config.resume else []
    )
    target_negative_count = (
        int(len(entries) * config.negative_ratio) if config.one_per_entity else 0
    )

    if config.resume and examples:
        print(f"Resuming from checkpoint: {len(examples)} examples already saved")
        plans = filter_pending_plans(plans, examples, target_negative_count)
        print(f"Remaining to generate: {len(plans)} examples")

    for plan in tqdm(plans, desc="Generating examples"):
        example = build_example(config, plan, entries, rng)
        if example:
            examples.append(example)
            append_checkpoint(checkpoint_path, example)
        if config.use_llm:
            time.sleep(0.2)

    min_expected = config.num_examples if not config.one_per_entity else len(entries)
    if len(examples) < min_expected * 0.95:
        raise RuntimeError(
            f"Only generated {len(examples)} valid examples; expected ~{min_expected}"
        )

    splits = split_dataset(
        examples,
        config.train_ratio,
        config.val_ratio,
        config.test_ratio,
        config.seed,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    export_coverage_report(splits, all_codes, config.output_dir)
    return splits


def export_json(splits: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, items in splits.items():
        path = output_dir / f"{split_name}.json"
        export_items = [
            {"tokens": item["tokens"], "ner_tags": item["ner_tags"]} for item in items
        ]
        with path.open("w", encoding="utf-8") as f:
            json.dump(export_items, f, indent=2, ensure_ascii=False)


def export_huggingface(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    label_list: list[str],
) -> None:
    hf_splits = {}
    for split_name, items in splits.items():
        hf_splits[split_name] = Dataset.from_list(
            [{"tokens": item["tokens"], "ner_tags": item["ner_tags"]} for item in items]
        )

    dataset_dict = DatasetDict(hf_splits)
    dataset_dict.save_to_disk(str(output_dir / "hf_dataset"))
    (output_dir / "label_list.json").write_text(
        json.dumps(label_list, indent=2),
        encoding="utf-8",
    )


def export_metadata(splits: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    meta = {}
    for split_name, items in splits.items():
        meta[split_name] = [
            {
                "text": item["text"],
                "source": item["source"],
                "template": item["template"],
                "negative": item["negative"],
                "entity_codes": item["entity_codes"],
                "entity_names": item["entity_names"],
                "surface_forms": item["surface_forms"],
            }
            for item in items
        ]
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate NHS NER BIO dataset")
    parser.add_argument("--kb-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-examples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint.jsonl in the output directory",
    )
    parser.add_argument(
        "--one-per-entity",
        action="store_true",
        help="Generate one positive example per NHS name in the KB",
    )
    parser.add_argument(
        "--template-only",
        action="store_true",
        help="Skip LLM generation and use templates only",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = GeneratorConfig(
        kb_path=args.kb_path or GeneratorConfig.kb_path,
        output_dir=args.output_dir or GeneratorConfig.output_dir,
        num_examples=args.num_examples,
        seed=args.seed,
        use_llm=not args.template_only,
        one_per_entity=args.one_per_entity,
        resume=args.resume,
    )

    print(f"Loading KB from: {config.kb_path}")
    print(f"Model: {config.model_name}")
    print(f"LLM enabled: {config.use_llm}")
    print(f"One per entity: {config.one_per_entity}")
    print(f"Target examples: {config.num_examples if not config.one_per_entity else 'all KB names'}")

    splits = generate_dataset(config)

    export_json(splits, config.output_dir)
    export_huggingface(splits, config.output_dir, config.label_list)
    export_metadata(splits, config.output_dir)

    for split_name, items in splits.items():
        print(f"{split_name}: {len(items)} examples")

    print(f"Saved JSON, metadata, and Hugging Face dataset to {config.output_dir}")


if __name__ == "__main__":
    main()
