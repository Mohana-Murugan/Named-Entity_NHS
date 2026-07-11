"""Training and inference configuration for NHS BioBERT NER."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TrainingConfig:
    dataset_dir: Path = PROJECT_ROOT / "output"
    model_name: str = "dmis-lab/biobert-base-cased-v1.1"
    output_dir: Path = PROJECT_ROOT / "models" / "nhs_biobert"
    labels: list[str] = field(
        default_factory=lambda: ["O", "B-NHS", "I-NHS"]
    )
    max_length: int = 128
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    save_total_limit: int = 2
    logging_steps: int = 50
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1"
    greater_is_better: bool = True

    def __post_init__(self) -> None:
        self.dataset_dir = Path(self.dataset_dir)
        self.output_dir = Path(self.output_dir)

    @property
    def label2id(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.labels)}

    @property
    def id2label(self) -> dict[int, str]:
        return {idx: label for label, idx in self.label2id.items()}


@dataclass
class InferenceConfig:
    kb_path: Path = PROJECT_ROOT / "NHS_KB.xlsx"
    model_dir: Path = PROJECT_ROOT / "models" / "nhs_bert_ner"
    max_length: int = 256
    stride: int = 32
    min_confidence: float = 0.70
    force_cpu: bool = False
    labels: list[str] = field(
        default_factory=lambda: ["O", "B-NHS", "I-NHS"]
    )

    def __post_init__(self) -> None:
        self.kb_path = Path(self.kb_path)
        self.model_dir = Path(self.model_dir)
