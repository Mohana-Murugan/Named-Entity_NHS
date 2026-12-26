# NHS BERT NER — train, detect, Streamlit UI

Tag NHS service names in text using a fine-tuned BERT model and `NHS_KB.xlsx`.

## Setup

```bash
cd /Users/mohana/Desktop/NHS-BERT-dataset
source .venv/bin/activate
pip install -r nhs_ner_training/requirements.txt
```

## 1. Generate dataset

```bash
python nhs_ner_training/generate_clinical_dataset.py \
  --kb-path NHS_KB.xlsx \
  --output-dir output
```

## 2. Train BERT

```bash
python nhs_ner_training/bert_ner_classifier.py \
  --dataset-dir output \
  --output-dir models/nhs_bert_ner \
  --epochs 3 \
  --batch-size 8
```

Labels: `O`, `B-NHS`, `I-NHS`

## 3. Streamlit UI

Use the project venv (not system `streamlit`):

```bash
cd nhs_ner_training
./run_app.sh
# or:
../.venv/bin/python -m streamlit run app.py --server.port 8501
```

Paste text or upload `.md` / `.txt`. Inference runs in a separate process (`infer_cli.py`) to avoid macOS PyTorch crashes.

## 4. CLI tagging

```bash
python predict.py /path/to/document.md --model-dir ../models/nhs_bert_ner
```

## Aliases / short forms

The KB loader supports:

1. Optional **`Aliases` column** on the main sheet (`alias1 | alias2`)
2. Optional **`Aliases` sheet** with columns `Code`, `Alias` (or `Aliases`)
3. **Auto short-forms** derived from canonical names (parenthetical parts, common abbreviations)

Generate a review CSV:

```bash
python nhs_ner_training/generate_clinical_dataset.py --write-alias-template
# writes NHS_KB_aliases_template.csv
```

Rebuild training data (includes aliases) then retrain:

```bash
python nhs_ner_training/generate_clinical_dataset.py --kb-path NHS_KB.xlsx --output-dir output
python nhs_ner_training/bert_ner_classifier.py --dataset-dir output --output-dir models/nhs_bert_ner --epochs 3
```

## Layout

```
nhs_ner_training/
├── generate_clinical_dataset.py  # Build BIO dataset (canonical + aliases)
├── bert_ner_classifier.py        # Train BERT NER
├── app.py / run_app.sh / infer_cli.py
├── predict.py
├── kb_entries.py                 # Alias loading + auto short-forms
├── kb_verify.py / kb_matcher.py  # Excel KB verification (aliases too)
├── result_filters.py / entity_merge.py / data_utils.py
├── config.py
└── requirements.txt
```

