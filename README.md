# NHS BERT NER

Find NHS service names in clinical and administrative text, and link each one to its code in an Excel knowledge base.

The project covers the whole workflow: generating labelled training data from a list of NHS services, fine-tuning `bert-base-cased` for named entity recognition (NER), and running the model from a web UI or the command line.

```text
Input:   Community follow-up was coordinated by Airedale Fresh Start.
Output:  Airedale Fresh Start  →  code A0K9P, AIREDALE FRESH START
```

> **Status:** research prototype, trained only on synthetic sentences. The reported scores do not show how it performs on real clinical text. See [Results](#results) and [Limitations](#limitations).

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Knowledge base](#knowledge-base)
- [Dataset](#dataset)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)

## How it works

```text
NHS_KB.xlsx ──► dataset generator ──► output/ ──► BERT training ──► models/nhs_bert_ner/
     │                                                                      │
     │                                             your text ──► BERT tagging
     │                                                                      │
     └───────────────────── names, aliases, codes ─────────────► KB verification
                                                                            │
                                                       verified names + possible new names
```

1. **Generate.** Service names and their short forms are inserted into clinical-style sentence templates and labelled automatically.
2. **Train.** BERT learns to label each word as outside, beginning or inside an NHS name.
3. **Detect.** The model proposes names in your text, with a confidence score for each.
4. **Verify.** Each proposal is looked up in the knowledge base. Matches get a code and canonical name; confident non-matches are reported separately as possible new names.

## Installation

You need Python 3.11 or later. A GPU is optional: training uses CUDA or Apple MPS when available, and otherwise the CPU.

With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync
source .venv/bin/activate
```

Or with pip:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r nhs_ner_training/requirements.txt
```

Name the environment `.venv` and keep it in the repository root, because the web UI launcher looks for it there.

The first training run downloads `bert-base-cased` from Hugging Face.

## Quick start

These steps need a trained model in `models/nhs_bert_ner/`, including `model.safetensors` (about 430 MB). If it is missing, [generate the dataset](#generating-it) and [train a model](#training) first.

**Web UI**

```bash
./nhs_ner_training/run_app.sh
```

Open <http://localhost:8501>, click **Load sample text**, then **Find NHS names**.

**Command line**

```bash
python nhs_ner_training/predict.py path/to/note.md
```

```text
path/to/note.md
  Confirmed in Excel:
    - Bradford Dct 26 | code=A0L0H | BRADFORD DCT 26
    - Comm Mental Health (Nth3) | code=A0K1A | COMM MENTAL HEALTH (NTH3)
    - Airedale Fresh Start | code=A0K9P | AIREDALE FRESH START
```

## Knowledge base

`NHS_KB.xlsx` holds 4,703 NHS services. It supplies the names for training and the reference list for verification.

| Column | Required | Example |
|---|---|---|
| `Code` | Yes | `A0K1A` |
| `Canonical_Name` | Yes | `COMM MENTAL HEALTH (NTH3)` |
| `Aliases` | No | `CMHT North 3 \| North 3 CMHT` |

### Aliases

Clinical notes rarely use full official names, so alternative forms are collected from three places:

1. An optional `Aliases` column on the main sheet, separated by `|`, `;` or `,`.
2. An optional second sheet named `Aliases`, with `Code` and `Alias` columns.
3. Automatically derived short forms, up to eight per name. For example, `COMM MENTAL HEALTH (NTH3)` produces `CMHT NTH3`.

The supplied workbook has no manual aliases, so all current ones are derived. An alias shared by several services is not used for verification, because it cannot identify a single code.

To review the derived aliases as a CSV:

```bash
python nhs_ner_training/generate_clinical_dataset.py --write-alias-template
```

This writes `NHS_KB_aliases_template.csv`. The CSV is for review only: copy any aliases you want to keep into the workbook.

Changes to the workbook affect verification the next time you run inference. Regenerate the dataset and retrain if the model also needs to learn the new names.

## Dataset

### Format

Each split is a JSON list of tokenised sentences:

```json
{
  "tokens": ["Letter", "sent", "to", "Filton", "CLN", "requesting", "MDT", "input", "."],
  "ner_tags": [0, 0, 0, 1, 2, 0, 0, 0, 0],
  "spans": ["NHS: Filton CLN"]
}
```

| ID | Label | Meaning |
|---|---|---|
| 0 | `O` | Not part of an NHS name |
| 1 | `B-NHS` | First token of an NHS name |
| 2 | `I-NHS` | Later token of the same name |

### Supplied data

| Split | Sentences |
|---|---|
| Train | 5,840 |
| Validation | 730 |
| Test | 730 |
| **Total** | **7,300** |

Of these, 7,236 contain at least one NHS name and 64 contain none. Sentences have up to six names. Patient names come from a fixed list of 15 invented names in the generator.

The same data is saved as a Hugging Face `DatasetDict`:

```python
from datasets import load_from_disk

dataset = load_from_disk("output/hf_dataset")
print(dataset["train"][0])
```

### Generating it

```bash
python nhs_ner_training/generate_clinical_dataset.py
```

> **This overwrites `output/`.** Pass `--output-dir` to write elsewhere.

| Option | Default | Purpose |
|---|---|---|
| `--kb-path` | `NHS_KB.xlsx` | Knowledge base to use |
| `--output-dir` | `output` | Where to write the splits |
| `--extra-examples` | `1500` | Multi-name and no-name sentences added after covering each service |
| `--alias-ratio` | `0.45` | Chance of drawing from all forms of a name, not just the canonical one |
| `--seed` | `42` | Random seed |

The current generator produces 7,318 sentences with the default settings, so its output will not exactly match the supplied files.

### Other generators

| Folder | Approach | Status |
|---|---|---|
| `nhs_ner_training/` | Templates with aliases | **Recommended.** Produced the supplied data |
| `nhs_ner_generator/` | Groq-hosted LLM, or templates with misspellings | Earlier version. Its `bio.py` is still used by the others |
| `nhs_llm_datagenerator/` | Groq-hosted LLM with varied writing styles | Does not currently start; see [Troubleshooting](#troubleshooting) |

To try the earlier generator without an API key:

```bash
python nhs_ner_generator/generate_dataset.py \
  --template-only --num-examples 500 --output-dir output_rule_based
```

It also writes to `output/` by default, so keep the `--output-dir` option.

LLM generation sends service names to the Groq API and needs a `.env` file in the repository root:

```env
GROQ_API_KEY=your_key
MODEL=llama-3.1-8b-instant
```

`.env` is ignored by git. Never commit API keys.

## Training

```bash
python nhs_ner_training/bert_ner_classifier.py
```

> **This overwrites `models/nhs_bert_ner/`.** Pass `--output-dir` to keep the existing model.

| Option | Default | Purpose |
|---|---|---|
| `--dataset-dir` | `output` | Folder containing the JSON splits |
| `--output-dir` | `models/nhs_bert_ner` | Where to save the model |
| `--model-name` | `bert-base-cased` | Base BERT checkpoint |
| `--epochs` | `3` | Training epochs |
| `--batch-size` | `8` | Batch size |
| `--learning-rate` | `2e-5` | AdamW learning rate |
| `--max-length` | `128` | Maximum subword tokens per sentence |
| `--sample-size` | all | Train on a subset |
| `--seed` | `42` | Random seed |
| `--push-to-hub` | off | Hugging Face repository to upload to |

For a quick check that training works:

```bash
python nhs_ner_training/bert_ner_classifier.py \
  --sample-size 100 --epochs 1 --output-dir models/smoke_test
```

Training reads the JSON files, not `hf_dataset/`. The validation and test splits are combined into one evaluation set, which is scored once after the final epoch.

## Inference

### Web UI

```bash
./nhs_ner_training/run_app.sh         # port 8501
./nhs_ner_training/run_app.sh 8600    # another port
```

Paste text or upload a Markdown, text or HTML file of up to 200,000 characters; anything beyond that is cut off. The app shows:

- one row per verified service, with its code, number of occurrences and confidence
- each name in its surrounding text, and highlighted in the document
- a JSON export
- optionally, detections that are not in the knowledge base, and raw BIO tags

The sidebar sets the model, the knowledge base and the confidence threshold (default 0.70). The app also filters out likely false positives, such as job titles and very short names. Inference runs on the CPU in a separate process, which avoids PyTorch crashes inside Streamlit on macOS.

### Command line

`predict.py` accepts a file, or a folder that it searches recursively for Markdown and text files:

```bash
python nhs_ner_training/predict.py notes/ --output-dir results/
```

| Option | Default | Purpose |
|---|---|---|
| `--model-dir` | `models/nhs_bert_ner` | Model to use |
| `--kb-path` | `NHS_KB.xlsx` | Knowledge base to verify against |
| `--output-dir` | none | Save a `<name>.ner.json` file for each input |
| `--max-length` | `256` | Window size for long documents |
| `--stride` | `32` | Words shared between windows |
| `--plain-text` | off | Keep Markdown formatting instead of removing it |

- Possible new names are printed but not included in the JSON files.
- Input files with the same name in different folders overwrite each other's results.

### Python

Run this from `nhs_ner_training/`:

```python
from config import InferenceConfig
from predict import NHSNERTagger

tagger = NHSNERTagger(InferenceConfig(min_confidence=0.70))
result = tagger.predict_text("Referral sent to Airedale Fresh Start this morning.")

for entity in result["entities"]:
    print(entity["text"], entity["code"], entity["canonical_name"])
```

`result["entities"]` holds verified names and `result["new_names"]` holds possible new ones.

### Model detection and knowledge base scan

The command line and Python API also search the full text for every known name and alias, which catches names the model misses. This is slow on long documents, so the web UI skips it and relies on the model's detections. Results can therefore differ between the two.

## Results

The supplied model was trained for three epochs on the supplied data:

| Metric | Value |
|---|---|
| Average training loss, epochs 1 / 2 / 3 | 0.0854 / 0.0007 / 0.0002 |
| Token accuracy | 1.0000 |
| Token F1 (weighted) | 1.0000 |

**Do not read these as real-world accuracy.** The evaluation sentences closely resemble the training sentences:

- All 1,460 evaluation sentences use a sentence template that also appears in training.
- 66% of the NHS name mentions in the evaluation set (1,393 of 2,120) also appear in training, ignoring case.
- The scores count individual tokens, most of which are easy `O` labels, rather than complete names.

A meaningful estimate needs manually labelled, properly anonymised real documents, scored on complete names. Holding out whole templates and services from training would also give a harder synthetic test.

## Limitations

- **Synthetic training data.** Real notes contain phrasing, typos and layouts the model has not seen.
- **Few negative examples.** Under 1% of sentences have no NHS name, so false positives are likely on general text.
- **Missed names in long documents.** Text is split into windows by word count, but BERT's limit applies to subword tokens, so the end of a window can be cut off without being tagged. In a 720-word test with 60 mentions of one service, the model alone found 51. The web UI is affected; the command line's full scan recovers names that are in the knowledge base.
- **Ambiguous short forms.** An abbreviation shared by several services cannot be linked to a code.
- **Not for clinical use.** This has not been clinically validated. Do not use it to make decisions about care.

Handle patient data under your organisation's information governance rules. Detection runs locally, but saved results contain the text of the input document.

## Project structure

```text
.
├── NHS_KB.xlsx                      Knowledge base: codes and names
├── pyproject.toml, uv.lock          Dependencies
├── nhs_ner_training/                Main package
│   ├── generate_clinical_dataset.py   Build the dataset
│   ├── bert_ner_classifier.py         Train and evaluate
│   ├── predict.py                     Command line and Python inference
│   ├── app.py, run_app.sh             Web UI and launcher
│   ├── infer_cli.py                   Inference process used by the UI
│   ├── kb_entries.py                  Load the KB and derive aliases
│   ├── kb_matcher.py, kb_verify.py    Match and verify names
│   ├── result_filters.py              Clean text, filter and deduplicate
│   ├── entity_merge.py, data_utils.py Span and token helpers
│   └── config.py                      Inference defaults
├── nhs_ner_generator/               Earlier generator and shared BIO tagging
├── nhs_llm_datagenerator/           LLM-based generator
├── output/                          Supplied dataset
└── models/nhs_bert_ner/             Fine-tuned model and tokenizer
```

`TrainingConfig` in `config.py` refers to BioBERT but is not used by the training script. The supplied model is based on `bert-base-cased`, although some code and options still say `biobert`.

## Troubleshooting

**`Missing venv python` when starting the UI.** Create the environment as `.venv` in the repository root; see [Installation](#installation).

**The model cannot be loaded.** Check that `models/nhs_bert_ner/model.safetensors` exists. If not, train a model.

**Streamlit or PyTorch crashes on macOS.** Start the UI with `run_app.sh`, which uses the project environment and the CPU. For `predict.py`, force the CPU with:

```bash
NHS_NER_FORCE_CPU=1 python nhs_ner_training/predict.py path/to/note.md
```

**`cannot import name 'LLMGeneratorConfig' from 'config'`.** This is a known bug in `nhs_llm_datagenerator`: Python loads `nhs_ner_training/config.py` instead of the generator's own `config.py`. Use the recommended generator until it is fixed.

**A known service is not verified.** Check that its name or alias is in the workbook, and that the alias is not shared with another service.
