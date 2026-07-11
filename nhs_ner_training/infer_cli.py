#!/usr/bin/env python3
"""Standalone NHS NER inference worker (keeps torch out of Streamlit process)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["NHS_NER_FORCE_CPU"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "nhs_bert_ner"
DEFAULT_KB = PROJECT_ROOT / "NHS_KB.xlsx"
# Full KB regex scan becomes very slow above this size.
FULL_SCAN_CHAR_LIMIT = 12_000


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NHS NER inference and print JSON")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--kb-path", type=Path, default=DEFAULT_KB)
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--no-full-kb-scan",
        action="store_true",
        help="Skip expensive full-document KB regex scan (recommended for long .md files)",
    )
    args = parser.parse_args()

    text = args.text_file.read_text(encoding="utf-8")
    verify = not args.no_verify
    full_kb_scan = (not args.no_full_kb_scan) and len(text) <= FULL_SCAN_CHAR_LIMIT

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import InferenceConfig
    from predict import NHSNERTagger

    config = InferenceConfig(
        model_dir=args.model_dir,
        kb_path=args.kb_path,
        min_confidence=args.min_confidence,
        force_cpu=True,
    )
    tagger = NHSNERTagger(config, load_model=True)
    result = tagger.predict_text(
        text,
        method="biobert",
        verify=verify,
        full_kb_scan=full_kb_scan,
    )

    # Keep Streamlit payload small: do not echo huge token lists for long docs.
    tokens = result.get("tokens", [])
    ner_tags = result.get("ner_tags", [])
    if len(tokens) > 2_000:
        tokens = tokens[:2_000]
        ner_tags = ner_tags[:2_000]

    payload = {
        "text": result["text"],
        "tokens": tokens,
        "ner_tags": ner_tags,
        "entities": result.get("entities", []),
        "new_names": result.get("new_names", result.get("rejected", [])),
        "device": str(tagger.device),
        "full_kb_scan": full_kb_scan,
        "char_count": len(text),
    }
    json.dump(payload, sys.stdout, ensure_ascii=False, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
