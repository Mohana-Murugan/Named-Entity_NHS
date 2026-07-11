"""Configuration for NHS NER dataset generation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class GeneratorConfig:
    kb_path: Path = PROJECT_ROOT / "NHS_KB.xlsx"
    output_dir: Path = PROJECT_ROOT / "output"
    num_examples: int = 500
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    negative_ratio: float = 0.15
    multi_entity_ratio: float = 0.25
    max_entities_per_example: int = 3
    use_llm: bool = True
    llm_batch_size: int = 5
    max_retries: int = 3
    seed: int = 42
    one_per_entity: bool = False
    resume: bool = False
    checkpoint_interval: int = 1
    entity_label: str = "NHS"
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY") or os.getenv("Grog_API", "")
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("MODEL") or os.getenv("Model", "llama-3.1-8b-instant")
    )
    groq_base_url: str = "https://api.groq.com/openai/v1/chat/completions"

    def __post_init__(self) -> None:
        self.kb_path = Path(self.kb_path)
        self.output_dir = Path(self.output_dir)
        ratios = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratios - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    @property
    def b_label(self) -> str:
        return f"B-{self.entity_label}"

    @property
    def i_label(self) -> str:
        return f"I-{self.entity_label}"

    @property
    def label_list(self) -> list[str]:
        return ["O", self.b_label, self.i_label]
