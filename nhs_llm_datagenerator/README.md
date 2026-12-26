# NHS LLM Dataset Generator

Generate **varied** BIO-tagged NHS NER sentences with an LLM (Groq), using names/aliases from `NHS_KB.xlsx`.

Code only — run generation yourself when ready.

## Setup

Project `.env` (already used by this repo):

```env
Grog_API=your_groq_key
Model=llama-3.1-8b-instant
```

(`GROQ_API_KEY` / `MODEL` also work.)

```bash
cd /Users/mohana/Desktop/NHS-BERT-dataset
source .venv/bin/activate
```

## Run (when you are ready)

Template-only smoke test (no API):

```bash
cd nhs_llm_datagenerator
python generate_llm_dataset.py --template-only --num-examples 50 --no-one-per-entity --output-dir ../output_llm
```

Full LLM generation (one example per KB name + extras, aliases included):

```bash
cd nhs_llm_datagenerator
python generate_llm_dataset.py \
  --one-per-entity \
  --extra-examples 800 \
  --alias-ratio 0.45 \
  --kb-path ../NHS_KB.xlsx \
  --output-dir ../output_llm \
  --seed 42
```

Resume if interrupted:

```bash
python generate_llm_dataset.py --one-per-entity --resume --output-dir ../output_llm
```

## Output

```
output_llm/
├── train.json
├── validation.json
├── test.json
├── metadata.json
├── label_list.json
├── label2id.json
├── checkpoint.jsonl
└── hf_dataset/
```

Fields: `tokens`, integer `ner_tags` (`0=O`, `1=B-NHS`, `2=I-NHS`), `spans`.

## Layout

```
nhs_llm_datagenerator/
├── generate_llm_dataset.py   # main entry
├── config.py
├── prompts.py                # style rotation + LLM prompts
├── kb.py                     # KB + alias surface forms
└── README.md
```

Reuses `nhs_ner_generator/bio.py` (BIO tagging) and `nhs_ner_training/kb_entries.py` (aliases).

## After generation — train

```bash
python nhs_ner_training/bert_ner_classifier.py \
  --dataset-dir output_llm \
  --output-dir models/nhs_bert_ner \
  --epochs 3
```
