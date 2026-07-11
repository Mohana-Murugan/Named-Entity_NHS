#!/usr/bin/env python3
"""Run NHS BioBERT NER over markdown and text files."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from config import InferenceConfig
from entity_merge import merge_confirmed_entities
from kb_verify import NHSKBVerifier
from data_utils import (
    char_spans_from_token_entities,
    spans_from_bio,
    split_entities_on_punctuation,
    trim_entity_spans,
    whitespace_tokenize,
)

MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdx"}
TEXT_EXTENSIONS = {".txt", ".text"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tag NHS service names in files")
    parser.add_argument("input_path", type=Path, help="File or directory to process")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Write per-file JSON results")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--method", choices=["biobert"], default="biobert", help="Detection method")
    parser.add_argument("--kb-path", type=Path, default=None, help="Excel knowledge base for verification")
    parser.add_argument("--plain-text", action="store_true", help="Skip markdown cleanup")
    return parser.parse_args()


def strip_markdown(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned.strip()


def load_label_config(model_dir: Path) -> tuple[list[str], dict[int, str]]:
    config_path = model_dir / "label_config.json"
    if config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        labels = payload["labels"]
        id2label = {int(k): v for k, v in payload["id2label"].items()}
        return labels, id2label

    labels = ["O", "B-NHS", "I-NHS"]
    id2label = {idx: label for idx, label in enumerate(labels)}
    return labels, id2label


def iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(
        [
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in MARKDOWN_EXTENSIONS | TEXT_EXTENSIONS
        ]
    )


class NHSNERTagger:
    def __init__(self, config: InferenceConfig, load_model: bool = True):
        self.config = config
        self.verifier = NHSKBVerifier([config.kb_path])
        self._model_loaded = False
        self.labels: list[str] = []
        self.id2label: dict[int, str] = {}
        self.tokenizer = None
        self.model = None
        if load_model:
            self._load_model()

    def _load_model(self) -> None:
        if self._model_loaded:
            return
        self.labels, self.id2label = load_label_config(self.config.model_dir)
        self.tokenizer = BertTokenizerFast.from_pretrained(self.config.model_dir)
        self.model = BertForTokenClassification.from_pretrained(self.config.model_dir)
        self.model.eval()

        # MPS + Streamlit often segfaults on macOS; allow forcing CPU.
        force_cpu = getattr(self.config, "force_cpu", False) or os.getenv(
            "NHS_NER_FORCE_CPU", ""
        ).lower() in {"1", "true", "yes"}
        if force_cpu:
            self.model.to("cpu")
        elif torch.cuda.is_available():
            self.model.to("cuda")
        elif torch.backends.mps.is_available():
            self.model.to("mps")
        self._model_loaded = True

    @property
    def device(self) -> torch.device:
        self._load_model()
        return next(self.model.parameters()).device

    def predict_tokens(self, tokens: list[str]) -> tuple[list[str], list[float]]:
        self._load_model()
        if not tokens:
            return [], []

        predictions: list[str] = ["O"] * len(tokens)
        confidences: list[float] = [1.0] * len(tokens)
        max_length = self.config.max_length - 2
        stride = self.config.stride

        for window_start in range(0, len(tokens), max(1, max_length - stride)):
            window_tokens = tokens[window_start : window_start + max_length]
            if not window_tokens:
                break

            encoding = self.tokenizer(
                window_tokens,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.max_length,
            )
            word_ids = encoding.word_ids(batch_index=0)
            model_inputs = {
                k: v.to(self.device)
                for k, v in encoding.items()
                if isinstance(v, torch.Tensor)
            }

            with torch.no_grad():
                logits = self.model(**model_inputs).logits[0]
                probs = torch.softmax(logits, dim=-1)

            pred_ids = logits.argmax(dim=-1).tolist()

            for token_idx, word_id in enumerate(word_ids):
                if word_id is None:
                    continue
                global_idx = window_start + word_id
                if global_idx >= len(tokens):
                    continue
                tag = self.id2label[pred_ids[token_idx]]
                confidence = float(probs[token_idx][pred_ids[token_idx]].item())
                if predictions[global_idx] == "O" or tag.startswith("B-"):
                    predictions[global_idx] = tag
                    confidences[global_idx] = confidence

            if window_start + max_length >= len(tokens):
                break

        return predictions, confidences

    def _attach_entity_confidence(
        self,
        entities: list[dict[str, Any]],
        confidences: list[float],
    ) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for entity in entities:
            start_token = entity["start_token"]
            end_token = entity["end_token"]
            token_conf = confidences[start_token : end_token + 1]
            entity_conf = min(token_conf) if token_conf else 0.0
            enriched.append({**entity, "confidence": round(entity_conf, 4)})
        return enriched

    def predict_text(
        self,
        text: str,
        method: str = "biobert",
        verify: bool = True,
        full_kb_scan: bool = True,
    ) -> dict[str, Any]:
        tokens = whitespace_tokenize(text)
        tags, confidences = self.predict_tokens(tokens)
        token_entities = spans_from_bio(tokens, tags)
        entities = trim_entity_spans(
            text, char_spans_from_token_entities(text, tokens, token_entities)
        )
        entities = split_entities_on_punctuation(text, entities)
        entities = self._attach_entity_confidence(entities, confidences)

        rejected: list[dict[str, Any]] = []
        confirmed: list[dict[str, Any]] = []
        new_names: list[dict[str, Any]] = []

        if verify:
            # Full KB regex scan is O(names × text length) and can freeze long .md files.
            kb_hits = self.verifier.find_in_text(text) if full_kb_scan else []
            model_checked = self.verifier.verify_entities(text, entities)
            rejected = [entity for entity in model_checked if not entity.get("verified")]
            for entity in rejected:
                entity["status"] = "new_name"
            model_confirmed = [
                entity
                for entity in model_checked
                if entity.get("verified")
                and entity.get("confidence", 0.0) >= self.config.min_confidence
            ]
            for entity in model_confirmed:
                if entity.get("source") == "model":
                    entity["status"] = "verified"
            for entity in kb_hits:
                entity["status"] = "verified"
            confirmed = merge_confirmed_entities(kb_hits, model_confirmed)
            new_names = [
                entity
                for entity in rejected
                if entity.get("confidence", 0.0) >= max(0.55, self.config.min_confidence - 0.25)
            ]
        else:
            confirmed = [
                entity
                for entity in entities
                if entity.get("confidence", 0.0) >= self.config.min_confidence
            ]

        return {
            "text": text,
            "tokens": tokens,
            "ner_tags": tags,
            "entities": confirmed,
            "new_names": new_names,
            "rejected": new_names,
            "method": "biobert",
        }


def process_file(
    tagger: NHSNERTagger,
    path: Path,
    plain_text: bool = False,
    method: str = "biobert",
) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    text = raw_text if plain_text or path.suffix.lower() not in MARKDOWN_EXTENSIONS else strip_markdown(raw_text)
    result = tagger.predict_text(text, method=method)
    result["file"] = str(path)
    return result


def main() -> None:
    args = parse_args()
    config = InferenceConfig()
    if args.model_dir:
        config.model_dir = args.model_dir
    if args.max_length is not None:
        config.max_length = args.max_length
    if args.stride is not None:
        config.stride = args.stride
    if args.kb_path:
        config.kb_path = args.kb_path

    load_model = True
    tagger = NHSNERTagger(config, load_model=load_model)
    files = iter_files(args.input_path)
    if not files:
        raise SystemExit(f"No .md or .txt files found at {args.input_path}")

    results: list[dict[str, Any]] = []
    for path in files:
        result = process_file(tagger, path, plain_text=args.plain_text, method=args.method)
        results.append(result)
        print(f"\n{path}")
        confirmed = result["entities"]
        new_names = result.get("new_names", result.get("rejected", []))
        if confirmed:
            print("  Confirmed in Excel:")
            for entity in confirmed:
                print(
                    f"    - {entity['text']} | code={entity.get('code', '-')} | "
                    f"{entity.get('canonical_name', '-')}"
                )
        else:
            print("  - No confirmed NHS service names")

        if new_names:
            print("  New names (not in Excel):")
            for entity in new_names:
                print(f"    - {entity['text']} | confidence={entity.get('confidence', '-')}")

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for result in results:
            out_path = args.output_dir / (Path(result["file"]).stem + ".ner.json")
            export = {
                "file": result["file"],
                "entities": result["entities"],
                "tokens": result["tokens"],
                "ner_tags": result["ner_tags"],
            }
            out_path.write_text(json.dumps(export, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {len(results)} result files to {args.output_dir}")


if __name__ == "__main__":
    main()
