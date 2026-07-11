# NHS NER Dataset Generator

Generate contextual BIO-tagged training data for recognising NHS service names in clinical and administrative text.

## Features

- Reads NHS knowledge base from Excel (`Code`, `Canonical_Name`)
- Generates contextual sentences using **Llama via Groq API** (from `.env`)
- Falls back to rule-based templates if the API is unavailable
- BIO tagging with `B-NHS_SERVICE` / `I-NHS_SERVICE` / `O`
- Multiple document styles: referral notes, emails, Markdown, clinical notes, discharge summaries
- Multi-entity and negative (O-only) examples
- Optional aliases and light misspellings
- Train / validation / test splits
- Exports `train.json`, `validation.json`, `test.json`, and a Hugging Face `DatasetDict`

## Setup

```bash
cd nhs_ner_generator
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
Grog_API=your_groq_api_key
Model=llama-3.1-8b-instant
```

`GROQ_API_KEY` and `MODEL` are also supported.

Place your knowledge base Excel file at the project root (default: `New_KB_100.xlsx`).

## Usage

Generate 500 examples with Llama:

```bash
python generate_dataset.py --num-examples 500
```

Template-only mode (no API calls):

```bash
python generate_dataset.py --num-examples 500 --template-only
```

Custom paths:

```bash
python generate_dataset.py \
  --kb-path ../New_KB_100.xlsx \
  --output-dir ../output \
  --num-examples 1000 \
  --seed 42
```

## Output

```
output/
├── train.json
├── validation.json
├── test.json
├── metadata.json
├── label_list.json
└── hf_dataset/
```

### Example (positive)

```json
{
  "tokens": ["Patient", "was", "referred", "to", "BUSHEY", "FIELDS", "HOSPITAL", "1", "today", "."],
  "ner_tags": ["O", "O", "O", "O", "B-NHS_SERVICE", "I-NHS_SERVICE", "I-NHS_SERVICE", "I-NHS_SERVICE", "O", "O"]
}
```

### Example (negative)

```json
{
  "tokens": ["Patient", "was", "reviewed", "today", "."],
  "ner_tags": ["O", "O", "O", "O", "O"]
}
```

## Training with Hugging Face

```python
from datasets import load_from_disk

dataset = load_from_disk("output/hf_dataset")
print(dataset["train"][0])
```

Map string labels to IDs before token classification training.

## Project layout

```
nhs_ner_generator/
├── generate_dataset.py
├── templates.py
├── bio.py
├── augment.py
├── config.py
├── requirements.txt
└── README.md
```
