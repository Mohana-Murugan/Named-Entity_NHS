"""Prompts and style rotation for varied NHS clinical/admin sentences."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class StyleSpec:
    name: str
    description: str


STYLES: list[StyleSpec] = [
    StyleSpec("referral_note", "clinical GP referral note"),
    StyleSpec("progress_note", "mental health progress note"),
    StyleSpec("discharge_summary", "hospital discharge summary paragraph"),
    StyleSpec("email", "professional NHS email to a care coordinator"),
    StyleSpec("mdt_minute", "MDT meeting minute excerpt"),
    StyleSpec("crisis_note", "crisis/urgent care clinical note"),
    StyleSpec("community_followup", "community follow-up appointment note"),
    StyleSpec("board_admin", "short NHS trust admin/meeting text"),
]


LLM_SYSTEM_PROMPT = """You write realistic UK NHS clinical and administrative text.

Hard rules:
1. British English only.
2. Include EACH provided NHS service name EXACTLY as given (same spelling, spacing, casing, punctuation).
3. Do NOT invent any extra NHS service / team / trust names.
4. Do NOT add markdown, bullet lists, quotes, labels, JSON, or explanations.
5. Write 1-3 natural sentences with varied wording (avoid repeating the same stock phrases).
6. Output ONLY the requested text."""


FALLBACK_SINGLE = [
    "Patient was referred to {entity} for further assessment.",
    "Follow-up arranged via {entity} after MDT discussion.",
    "Care coordinator contacted {entity} regarding ongoing support.",
    "On discharge, ongoing care continues with {entity}.",
    "Urgent review requested from {entity} due to symptom escalation.",
]

FALLBACK_MULTI = [
    "Patient transferred from {entity1} to {entity2} for specialist input.",
    "Joint pathway agreed between {entity1} and {entity2}.",
    "Initial contact at {entity1}, then ongoing support through {entity2} and {entity3}.",
]

FALLBACK_NEGATIVE = [
    "Patient was reviewed in clinic today with no change to the treatment plan.",
    "Blood results reviewed; no urgent action required at this time.",
    "Follow-up appointment booked for next month at the local surgery.",
]


def choose_style(rng: random.Random) -> StyleSpec:
    return rng.choice(STYLES)


def build_user_prompt(
    style: StyleSpec,
    entities: list[str],
    negative: bool = False,
) -> str:
    if negative:
        return (
            f"Write a short {style.description} with NO NHS service or team names. "
            "Use generic clinical/admin wording only. Vary the phrasing."
        )

    if len(entities) == 1:
        return (
            f"Write a short {style.description} that naturally includes this NHS name "
            f'exactly once: "{entities[0]}". Vary sentence structure and wording.'
        )

    quoted = ", ".join(f'"{name}"' for name in entities)
    return (
        f"Write a short {style.description} that naturally includes ALL of these NHS names "
        f"exactly once each: {quoted}. Vary sentence structure and wording."
    )


def fallback_text(
    entities: list[str],
    rng: random.Random,
    negative: bool = False,
) -> str:
    if negative or not entities:
        return rng.choice(FALLBACK_NEGATIVE)
    if len(entities) == 1:
        return rng.choice(FALLBACK_SINGLE).format(entity=entities[0])
    if len(entities) == 2:
        return rng.choice(FALLBACK_MULTI[:2]).format(
            entity1=entities[0], entity2=entities[1]
        )
    return FALLBACK_MULTI[2].format(
        entity1=entities[0], entity2=entities[1], entity3=entities[2]
    )
