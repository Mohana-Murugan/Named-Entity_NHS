#!/usr/bin/env python3
"""BERT NER classifier for fine-tuning on NHS name tagging."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    BertForTokenClassification,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "output"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "nhs_bert_ner"

# NHS-only BIO labels (not PER/ORG/LOC/MISC)
LABELS = ["O", "B-NHS", "I-NHS"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


class NERDataset(Dataset):
    """Tokenize word lists and align integer NER labels to WordPiece tokens."""

    def __init__(
        self,
        tokens_list: list[list[str]],
        labels_list: list[list[int]],
        tokenizer: BertTokenizerFast,
        max_length: int = 128,
    ) -> None:
        self.tokens_list = tokens_list
        self.labels_list = labels_list
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.tokens_list)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tokens = self.tokens_list[idx]
        word_labels = self.labels_list[idx]

        encoding = self.tokenizer(
            tokens,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            is_split_into_words=True,
            return_tensors="pt",
        )

        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels: list[int] = []
        previous_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                aligned_labels.append(int(word_labels[word_idx]))
            else:
                # Ignore continuation subword pieces
                aligned_labels.append(-100)
            previous_word_idx = word_idx

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


class BERTNERClassifier:
    """BERT for NHS Named Entity Recognition (tag NHS names only)."""

    def __init__(
        self,
        model_name: str = "bert-base-cased",
        num_labels: int = len(LABELS),
        max_length: int = 128,
    ) -> None:
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.labels = LABELS
        self.label2id = LABEL2ID
        self.id2label = ID2LABEL

        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.model = BertForTokenClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
        )
        self.model.to(device)
        print(f"Device: {device}")

    def load_nhs_data(
        self,
        dataset_dir: Path | str = DEFAULT_DATASET_DIR,
        sample_size: int | None = None,
        seed: int = 42,
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[list[int]]]:
        """
        Load NHS NER dataset from local output/ (tokens + integer ner_tags).

        Expects train.json / validation.json / test.json produced by
        generate_clinical_dataset.py. Codes from NHS_KB are not used.
        """
        dataset_dir = Path(dataset_dir)
        print(f"Loading NHS NER dataset from {dataset_dir}...")

        train_path = dataset_dir / "train.json"
        test_path = dataset_dir / "test.json"
        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Missing splits in {dataset_dir}. "
                "Run: python nhs_ner_training/generate_clinical_dataset.py"
            )

        train_rows = json.loads(train_path.read_text(encoding="utf-8"))
        test_rows = json.loads(test_path.read_text(encoding="utf-8"))

        # Prefer validation as held-out if present; else use test only
        val_path = dataset_dir / "validation.json"
        if val_path.exists():
            val_rows = json.loads(val_path.read_text(encoding="utf-8"))
            # Merge val into eval set for this simple API (train / test)
            test_rows = val_rows + test_rows

        rng = random.Random(seed)
        if sample_size is not None:
            train_rows = rng.sample(train_rows, min(sample_size, len(train_rows)))
            test_n = max(1, sample_size // 4)
            test_rows = rng.sample(test_rows, min(test_n, len(test_rows)))

        train_tokens = [row["tokens"] for row in train_rows]
        train_labels = [self._normalize_labels(row["ner_tags"]) for row in train_rows]
        test_tokens = [row["tokens"] for row in test_rows]
        test_labels = [self._normalize_labels(row["ner_tags"]) for row in test_rows]

        print(f"Train samples: {len(train_tokens)}")
        print(f"Test samples: {len(test_tokens)}")
        print(f"Labels: {self.labels}")
        return train_tokens, train_labels, test_tokens, test_labels

    def _normalize_labels(self, tags: list[Any]) -> list[int]:
        """Accept integer IDs or string BIO tags."""
        out: list[int] = []
        for tag in tags:
            if isinstance(tag, int):
                out.append(tag)
            else:
                out.append(self.label2id[str(tag)])
        return out

    def train(
        self,
        train_tokens: list[list[str]],
        train_labels: list[list[int]],
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
    ) -> None:
        """Train the NHS NER model."""
        train_dataset = NERDataset(
            train_tokens, train_labels, self.tokenizer, self.max_length
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, total_steps // 10),
            num_training_steps=total_steps,
        )

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

            for batch in progress_bar:
                optimizer.zero_grad()

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                total_loss += loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

            print(
                f"Epoch {epoch + 1}, Average Loss: {total_loss / len(train_loader):.4f}"
            )

    def evaluate(
        self,
        test_tokens: list[list[str]],
        test_labels: list[list[int]],
        batch_size: int = 8,
    ) -> tuple[float, float]:
        """Evaluate token-level accuracy and weighted F1 (ignoring -100)."""
        test_dataset = NERDataset(
            test_tokens, test_labels, self.tokenizer, self.max_length
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.model.eval()
        predictions: list[int] = []
        true_labels: list[int] = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=2).cpu().numpy()
                labels_np = labels.cpu().numpy()

                for i in range(preds.shape[0]):
                    for j in range(preds.shape[1]):
                        if labels_np[i][j] != -100:
                            predictions.append(int(preds[i][j]))
                            true_labels.append(int(labels_np[i][j]))

        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average="weighted", zero_division=0)
        return float(accuracy), float(f1)

    def predict(self, tokens_list: list[list[str]]) -> list[list[str]]:
        """Predict NHS NER tags for lists of whitespace tokens."""
        predictions: list[list[str]] = []
        self.model.eval()

        for tokens in tokens_list:
            encoding = self.tokenizer(
                tokens,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
                is_split_into_words=True,
            )

            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=2).cpu().numpy()[0]

            word_ids = encoding.word_ids(batch_index=0)
            token_predictions: list[str] = []
            previous_word_idx = None
            for i, word_idx in enumerate(word_ids):
                if word_idx is not None and word_idx != previous_word_idx:
                    if word_idx < len(tokens):
                        token_predictions.append(self.labels[preds[i]])
                previous_word_idx = word_idx
            predictions.append(token_predictions)

        return predictions

    def save(self, output_dir: Path | str = DEFAULT_MODEL_DIR) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        (output_dir / "label_config.json").write_text(
            json.dumps(
                {
                    "labels": self.labels,
                    "label2id": self.label2id,
                    "id2label": {str(k): v for k, v in self.id2label.items()},
                    "model_name": self.model_name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved model to {output_dir}")

    def push_to_hub(self, repo_id: str) -> None:
        """Push fine-tuned NHS NER model to Hugging Face Hub."""
        self.model.push_to_hub(repo_id)
        self.tokenizer.push_to_hub(repo_id)
        print(f"Pushed model + tokenizer to https://huggingface.co/{repo_id}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BERT NER on NHS names")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-name", type=str, default="bert-base-cased")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional subset for smoke tests")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-to-hub", type=str, default=None, help="HF repo id, e.g. mona/nhs-bert-ner")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    clf = BERTNERClassifier(
        model_name=args.model_name,
        num_labels=len(LABELS),
        max_length=args.max_length,
    )

    train_tokens, train_labels, test_tokens, test_labels = clf.load_nhs_data(
        dataset_dir=args.dataset_dir,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    clf.train(
        train_tokens,
        train_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    accuracy, f1 = clf.evaluate(test_tokens, test_labels, batch_size=args.batch_size)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test F1 (weighted): {f1:.4f}")

    # Quick sanity check
    demo = [["Patient", "referred", "to", "Airedale", "Fresh", "Start", "today", "."]]
    print("Demo prediction:", clf.predict(demo))

    clf.save(args.output_dir)

    if args.push_to_hub:
        clf.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
