#!/usr/bin/env python3
"""
Generate varied NHS NER training data using an LLM (Groq).

Does NOT run automatically — you run this script when ready.

Examples:
  # Dry-run first example without writing many API calls
  python generate_llm_dataset.py --template-only --num-examples 20

  # Full LLM generation (uses Grog_API / MODEL from project .env)
  python generate_llm_dataset.py --one-per-entity --extra-examples 800

  # Resume interrupted run
  python generate_llm_dataset.py --one-per-entity --resume
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import requests
from datasets import Dataset, DatasetDict
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "nhs_ner_generator"))
sys.path.insert(0, str(PROJECT_ROOT / "nhs_ner_training"))

from bio import annotate_bio, is_valid_example, strip_markdown_noise  # noqa: E402

from config import LLMGeneratorConfig  # noqa: E402
from kb import KBEntry, load_entries, pick_surface_form  # noqa: E402
from prompts import (  # noqa: E402
    build_user_prompt,
    choose_style,
    fallback_text,
    LLM_SYSTEM_PROMPT,
)


def call_groq(config: LLMGeneratorConfig, user_prompt: str, temperature: float = 0.85) -> str:
    if not config.groq_api_key:
        raise RuntimeError(
            "Groq API key missing. Set GROQ_API_KEY or Grog_API in project .env"
        )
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
        "max_tokens": 280,
    }
    response = requests.post(
        config.groq_base_url,
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def encode_example(example: dict[str, Any], label2id: dict[str, int]) -> dict[str, Any]:
    tags = example["ner_tags"]
    return {
        "tokens": example["tokens"],
        "ner_tags": [label2id[t] if isinstance(t, str) else t for t in tags],
        "spans": example.get("spans", []),
    }


def split_dataset(
    examples: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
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


def plan_examples(
    config: LLMGeneratorConfig,
    entries: list[KBEntry],
    rng: random.Random,
) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []

    if config.one_per_entity:
        for entry in entries:
            plans.append(
                {
                    "negative": False,
                    "entity_count": 1,
                    "fixed_entries": [entry],
                }
            )
        num_neg = int(len(entries) * config.negative_ratio)
        for _ in range(num_neg):
            plans.append({"negative": True, "entity_count": 0, "fixed_entries": None})
        # Extra multi-entity / single random examples
        for _ in range(config.extra_examples):
            if rng.random() < config.multi_entity_ratio:
                count = rng.randint(2, min(config.max_entities_per_example, len(entries)))
                plans.append(
                    {"negative": False, "entity_count": count, "fixed_entries": None}
                )
            elif rng.random() < 0.85:
                plans.append(
                    {"negative": False, "entity_count": 1, "fixed_entries": None}
                )
            else:
                plans.append({"negative": True, "entity_count": 0, "fixed_entries": None})
    else:
        target = config.num_examples or 1000
        num_neg = int(target * config.negative_ratio)
        num_pos = target - num_neg
        num_multi = int(num_pos * config.multi_entity_ratio)
        num_single = num_pos - num_multi
        for _ in range(num_single):
            plans.append({"negative": False, "entity_count": 1, "fixed_entries": None})
        for _ in range(num_multi):
            count = rng.randint(2, min(config.max_entities_per_example, len(entries)))
            plans.append({"negative": False, "entity_count": count, "fixed_entries": None})
        for _ in range(num_neg):
            plans.append({"negative": True, "entity_count": 0, "fixed_entries": None})

    rng.shuffle(plans)
    return plans


def generate_text(
    config: LLMGeneratorConfig,
    surface_forms: list[str],
    negative: bool,
    rng: random.Random,
) -> tuple[str, str, str]:
    style = choose_style(rng)
    if config.use_llm:
        prompt = build_user_prompt(style, surface_forms, negative=negative)
        for attempt in range(config.max_retries):
            try:
                text = strip_markdown_noise(call_groq(config, prompt))
                if text:
                    return text, "llm", style.name
            except Exception:
                if attempt == config.max_retries - 1:
                    break
                time.sleep(1.5 * (attempt + 1))

    text = fallback_text(surface_forms, rng, negative=negative)
    return text, "template", style.name


def build_example(
    config: LLMGeneratorConfig,
    plan: dict[str, Any],
    entries: list[KBEntry],
    rng: random.Random,
) -> dict[str, Any] | None:
    negative = plan["negative"]
    selected: list[KBEntry] = []
    surfaces: list[str] = []

    if not negative:
        if plan.get("fixed_entries"):
            selected = list(plan["fixed_entries"])
        else:
            selected = rng.sample(entries, k=min(plan["entity_count"], len(entries)))
        surfaces = [
            pick_surface_form(entry, rng, config.alias_ratio) for entry in selected
        ]

    text, source, style_name = generate_text(config, surfaces, negative, rng)
    example = annotate_bio(
        text=text,
        entity_names=surfaces if not negative else [],
        b_label=config.b_label,
        i_label=config.i_label,
    )

    if not is_valid_example(example, expect_entities=not negative):
        # Template retry for reliable BIO alignment
        text = fallback_text(surfaces, rng, negative=negative)
        example = annotate_bio(
            text=text,
            entity_names=surfaces if not negative else [],
            b_label=config.b_label,
            i_label=config.i_label,
        )
        source = "template_retry"
        style_name = "fallback"
        if not is_valid_example(example, expect_entities=not negative):
            return None

    encoded = encode_example(example, config.label2id)
    encoded.update(
        {
            "text": text,
            "source": source,
            "style": style_name,
            "negative": negative,
            "entity_codes": [e.code for e in selected],
            "entity_names": [e.canonical_name for e in selected],
            "surface_forms": surfaces,
        }
    )
    return encoded


def load_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_checkpoint(path: Path, example: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")


def filter_pending_plans(
    plans: list[dict[str, Any]],
    existing: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    covered = set()
    neg_done = 0
    for ex in existing:
        if ex.get("negative"):
            neg_done += 1
        else:
            covered.update(ex.get("entity_codes", []))

    pending: list[dict[str, Any]] = []
    neg_budget = sum(1 for p in plans if p["negative"]) - neg_done
    for plan in plans:
        if plan["negative"]:
            if neg_budget > 0:
                pending.append(plan)
                neg_budget -= 1
            continue
        fixed = plan.get("fixed_entries")
        if fixed and fixed[0].code in covered:
            continue
        pending.append(plan)
    return pending


def export_splits(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    config: LLMGeneratorConfig,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        slim = [
            {"tokens": r["tokens"], "ner_tags": r["ner_tags"], "spans": r.get("spans", [])}
            for r in rows
        ]
        (output_dir / f"{name}.json").write_text(
            json.dumps(slim, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"{name}: {len(slim)} -> {output_dir / f'{name}.json'}")

    hf = DatasetDict(
        {
            name: Dataset.from_list(
                [
                    {
                        "tokens": r["tokens"],
                        "ner_tags": r["ner_tags"],
                        "spans": r.get("spans", []),
                    }
                    for r in rows
                ]
            )
            for name, rows in splits.items()
        }
    )
    hf.save_to_disk(str(output_dir / "hf_dataset"))

    (output_dir / "label_list.json").write_text(
        json.dumps(config.label_list, indent=2), encoding="utf-8"
    )
    (output_dir / "label2id.json").write_text(
        json.dumps(config.label2id, indent=2), encoding="utf-8"
    )

    meta = {
        name: [
            {
                "text": r.get("text"),
                "source": r.get("source"),
                "style": r.get("style"),
                "negative": r.get("negative"),
                "entity_codes": r.get("entity_codes"),
                "entity_names": r.get("entity_names"),
                "surface_forms": r.get("surface_forms"),
            }
            for r in rows
        ]
        for name, rows in splits.items()
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM NHS NER dataset generator")
    p.add_argument("--kb-path", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--num-examples", type=int, default=None)
    p.add_argument("--extra-examples", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alias-ratio", type=float, default=0.45)
    p.add_argument("--one-per-entity", action="store_true", default=True)
    p.add_argument("--no-one-per-entity", action="store_true")
    p.add_argument("--template-only", action="store_true", help="Skip LLM; templates only")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = LLMGeneratorConfig(
        kb_path=args.kb_path or LLMGeneratorConfig.kb_path,
        output_dir=args.output_dir or LLMGeneratorConfig.output_dir,
        num_examples=args.num_examples,
        extra_examples=args.extra_examples,
        seed=args.seed,
        alias_ratio=args.alias_ratio,
        one_per_entity=not args.no_one_per_entity,
        use_llm=not args.template_only,
        resume=args.resume,
    )

    print(f"KB: {config.kb_path}")
    print(f"Output: {config.output_dir}")
    print(f"Model: {config.model_name}")
    print(f"LLM enabled: {config.use_llm}")
    print(f"One per entity: {config.one_per_entity}")

    rng = random.Random(config.seed)
    entries = load_entries(config.kb_path, include_auto_aliases=config.include_auto_aliases)
    with_aliases = sum(1 for e in entries if e.aliases)
    print(f"Loaded {len(entries)} NHS names ({with_aliases} with aliases)")

    plans = plan_examples(config, entries, rng)
    checkpoint = config.output_dir / "checkpoint.jsonl"
    examples: list[dict[str, Any]] = load_checkpoint(checkpoint) if config.resume else []
    if examples:
        print(f"Resuming with {len(examples)} checkpointed examples")
        plans = filter_pending_plans(plans, examples)
        print(f"Remaining plans: {len(plans)}")

    for plan in tqdm(plans, desc="Generating"):
        example = build_example(config, plan, entries, rng)
        if example is None:
            continue
        examples.append(example)
        append_checkpoint(checkpoint, example)
        if config.use_llm:
            time.sleep(config.request_sleep_sec)

    if len(examples) < 10:
        raise RuntimeError(f"Too few examples generated: {len(examples)}")

    splits = split_dataset(
        examples, config.train_ratio, config.val_ratio, config.seed
    )
    export_splits(splits, config.output_dir, config)
    print(f"Done. Total examples: {len(examples)}")


if __name__ == "__main__":
    main()
