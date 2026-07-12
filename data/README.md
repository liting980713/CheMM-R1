---
license: cc-by-4.0
---

# CheMM-Bench Dataset

This directory contains the CheMM-Bench dataset for evaluating CheMM-R1 model performance on chemistry tasks.

## Overview

The CheMM-Bench dataset is automatically downloaded when you run `test.sh`. It contains test data for evaluating multimodal chemistry understanding capabilities.

## Directory Structure

After running `test.sh`, this directory will contain:

```
data/
├── README.md              # This file
├── test.jsonl            # Ground truth test dataset
├── test_data.zip         # Compressed test data (downloaded)
└── test_data/            # Extracted test data
    ├── images/           # Test images (chemical structures, spectra, etc.)
    └── ...               # Other test-related files
```

## Dataset Download

The dataset is automatically downloaded from HuggingFace Hub:

```bash
# Automatic download (recommended)
bash test.sh

# Manual download
hf download zzha6204/CheMM-Bench --local-dir data --repo-type dataset
```

After download, `test_data.zip` will be automatically extracted to `test_data/` folder.

## Data Format

### test.jsonl Format

Each line in `test.jsonl` is a JSON object with the following structure:

```json
{
  "images": ["path/to/image.png"],
  "conversations": [
    {
      "from": "human",
      "value": "Question or prompt text"
    },
    {
      "from": "gpt",
      "value": "Ground truth response with <answer>answer text</answer> and optional <smiles>SMILES_notation</smiles>"
    }
  ]
}
```

### Fields Description

- **images**: List of image paths (relative to data directory)
- **conversations**: Dialogue between human and model
  - `from`: Either "human" (question) or "gpt" (ground truth answer)
  - `value`: The actual text content
    - Answers are wrapped in `<answer>...</answer>` tags
    - SMILES notations are wrapped in `<smiles>...</smiles>` tags

## Usage

### For Evaluation

Use this ground truth data to evaluate model predictions:

```bash
# Run evaluation with default ground truth
python3 evaluate.py results/predictions.jsonl

# Specify custom ground truth file
python3 evaluate.py results/predictions.jsonl --ground-truth data/test.jsonl
```

### For Inference

Use as validation dataset for model inference:

```bash
# Use default test.jsonl
bash test.sh

# Use custom dataset
VAL_DATASET=data/custom_test.jsonl bash test.sh
```

## Data Statistics

The CheMM-Bench dataset includes:

- **Chemistry domains**: Organic chemistry, spectroscopy, molecular structures, IUPAC nomenclature
- **Task types**:
  - Molecular structure recognition
  - SMILES generation
  - Spectral analysis
  - Chemical property prediction
  - IUPAC naming

## Dataset Source

- **HuggingFace Repository**: [zzha6204/CheMM-Bench](https://huggingface.co/datasets/zzha6204/CheMM-Bench)
- **License**: CC-BY-4.0

## Training Data

The CheMM training data used to train CheMM-R1 — covering 48,500 reasoning steps across four chemical tasks — is released under the same HuggingFace account: [zzha6204](https://huggingface.co/zzha6204).

## Notes

- The `test_data.zip` file is automatically extracted when running `test.sh`
- Image paths in `test.jsonl` are relative to the `data/` directory
- Ground truth answers may contain special XML-style tags for structured information
