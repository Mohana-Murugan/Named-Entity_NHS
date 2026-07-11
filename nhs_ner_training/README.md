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

## Layout

```
nhs_ner_training/
├── generate_clinical_dataset.py  # Build BIO dataset from NHS_KB
├── bert_ner_classifier.py        # Train BERT NER
├── app.py                        # Streamlit UI (no torch in-process)
├── run_app.sh                    # Safe launcher (venv + CPU)
├── infer_cli.py                  # Inference worker for Streamlit
├── predict.py                    # Model + file tagging
├── kb_verify.py / kb_matcher.py  # Excel KB verification
├── entity_merge.py / data_utils.py
├── config.py
├── requirements.txt
└── .streamlit/config.toml
```
