"""Document and sentence templates for NHS NER dataset generation."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentTemplate:
    name: str
    style: str
    single_entity: list[str]
    multi_entity: list[str]
    negative: list[str]


TEMPLATES: list[DocumentTemplate] = [
    DocumentTemplate(
        name="referral_note",
        style="clinical referral",
        single_entity=[
            "Patient was referred to {entity} today for further assessment.",
            "Referral sent to {entity} following GP review this morning.",
            "Urgent referral made to {entity} due to worsening symptoms.",
            "The care coordinator contacted {entity} regarding ongoing support.",
            "Discharge plan includes follow-up at {entity} within two weeks.",
        ],
        multi_entity=[
            "Patient transferred from {entity1} to {entity2} for specialist input.",
            "Joint review arranged between {entity1} and {entity2} next week.",
            "Care pathway updated: initial contact at {entity1}, then {entity2}.",
        ],
        negative=[
            "Patient was reviewed in clinic today with no change to treatment plan.",
            "Follow-up appointment scheduled for next month at the local surgery.",
            "Blood results reviewed; no urgent action required at this time.",
        ],
    ),
    DocumentTemplate(
        name="email",
        style="professional email",
        single_entity=[
            "Hi team, please arrange transport to {entity} for tomorrow's appointment.",
            "Could you confirm whether {entity} has received the referral paperwork?",
            "Please update the record to show referral to {entity}.",
            "The patient prefers contact via {entity} for mental health support.",
        ],
        multi_entity=[
            "Please coordinate between {entity1} and {entity2} for this case.",
            "Forwarding details for {entity1}; copy {entity2} on all correspondence.",
        ],
        negative=[
            "Hi, please send the updated clinic schedule when convenient.",
            "Thanks for your help with the notes from yesterday's meeting.",
            "Can you confirm the room booking for Thursday afternoon?",
        ],
    ),
    DocumentTemplate(
        name="markdown",
        style="markdown clinical summary",
        single_entity=[
            "## Referral\n\n- **Service:** {entity}\n- **Status:** Pending\n- **Notes:** Awaiting triage.",
            "### Care Plan\nPatient referred to `{entity}` for community follow-up.",
            "**Action:** Contact {entity} to confirm appointment slot.",
            "- Destination: {entity}\n- Priority: Routine",
        ],
        multi_entity=[
            "## Pathway\n1. Initial assessment at {entity1}\n2. Ongoing care via {entity2}",
            "**Transfers:** {entity1} -> {entity2}",
        ],
        negative=[
            "## Clinic Note\n\nPatient reviewed today. No new concerns documented.",
            "### Admin\nPlease update the shared drive with latest templates.",
        ],
    ),
    DocumentTemplate(
        name="clinical_note",
        style="clinical progress note",
        single_entity=[
            "Seen in clinic. Plan: refer to {entity}.",
            "Discussed options; patient agrees to engagement with {entity}.",
            "Contact made with {entity} regarding crisis support.",
            "R/V at {entity} in 4/52.",
            "Letter sent to {entity} requesting MDT input.",
        ],
        multi_entity=[
            "Shared care between {entity1} and {entity2} agreed.",
            "Step-down from {entity1} to {entity2} planned.",
        ],
        negative=[
            "Stable on current medication. Continue current plan.",
            "No safeguarding concerns identified during review.",
            "Patient declined further intervention at this stage.",
        ],
    ),
    DocumentTemplate(
        name="discharge_summary",
        style="discharge summary",
        single_entity=[
            "On discharge, patient to attend {entity} for follow-up.",
            "Ongoing care delegated to {entity} under shared care protocol.",
            "Patient advised to contact {entity} if symptoms recur.",
        ],
        multi_entity=[
            "Post-discharge pathway: {entity1} for acute care, {entity2} for community support.",
        ],
        negative=[
            "Patient discharged home with standard safety-net advice.",
            "No community follow-up required at this time.",
        ],
    ),
]


LLM_SYSTEM_PROMPT = """You write realistic UK NHS clinical and administrative text.
Rules:
- Use British English.
- Include the provided NHS service name(s) EXACTLY as given (same spelling and casing).
- Write 1-3 sentences only.
- Do not invent additional NHS service names beyond those provided.
- Do not add explanations, labels, or JSON.
- Output only the requested text."""


def build_llm_user_prompt(
    template: DocumentTemplate,
    entities: list[str],
    negative: bool = False,
) -> str:
    if negative:
        return (
            f"Write a short {template.style} with NO NHS service names. "
            "Use generic clinical/administrative language only."
        )
    if len(entities) == 1:
        return (
            f"Write a short {template.style} that naturally includes this NHS service name: "
            f"\"{entities[0]}\". Use the name exactly once."
        )
    joined = ", ".join(f"\"{name}\"" for name in entities)
    return (
        f"Write a short {template.style} that naturally includes ALL of these NHS service names: "
        f"{joined}. Use each name exactly once."
    )


def render_template_example(
    template: DocumentTemplate,
    entities: list[str],
    rng: random.Random,
    negative: bool = False,
) -> str:
    if negative:
        return rng.choice(template.negative)

    if len(entities) == 1:
        pattern = rng.choice(template.single_entity)
        return pattern.format(entity=entities[0])

    if len(entities) >= 2:
        pattern = rng.choice(template.multi_entity)
        return pattern.format(entity1=entities[0], entity2=entities[1])

    return rng.choice(template.negative)


def choose_template(rng: random.Random) -> DocumentTemplate:
    return rng.choice(TEMPLATES)
