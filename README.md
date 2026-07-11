# CheMM-R1: Enhancing Chemical Structure Recognition and Elucidation with Reasoning Multimodal Large Language Models

[![Paper](https://img.shields.io/badge/ACL%202026-Findings-b31b1b.svg)](https://aclanthology.org/2026.findings-acl.1341/)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow)](https://huggingface.co/anonymous1735/CheMM-R1)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/anonymous1735/CheMM-Bench)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Official evaluation code for the paper **[CheMM-R1: Enhancing Chemical Structure Recognition and Elucidation with Reasoning Multimodal Large Language Models](https://aclanthology.org/2026.findings-acl.1341/)** (Findings of ACL 2026).

> **CheMM-R1** is a chemistry-specialized reasoning multimodal large language model trained with **CheMMGRPO**, a reinforcement learning approach using domain-specific reward functions for chemical validity, structural accuracy, format compliance, and factual correctness. It is evaluated on **CheMM-Bench**, a benchmark of chemical reasoning tasks spanning molecular structure recognition, SMILES generation, spectral analysis, and IUPAC nomenclature.

## Overview

This repository provides:

- **`chemm_eval`** — a Python package implementing the evaluation suite used in the paper:

  | Metric | Description |
  |---|---|
  | `bleu` | Corpus-level BLEU-1 over generated answers |
  | `fuzzy` | RapidFuzz similarity with exact/fuzzy match accuracy (default threshold: 90%) |
  | `answer` | Exact answer matching (accuracy, precision, recall, F1) |
  | `smiles` | Joint answer + SMILES exact matching (accuracy, precision, recall, F1) |

- **`test.sh`** — an end-to-end inference pipeline that downloads the CheMM-R1 checkpoint and the CheMM-Bench test set from HuggingFace and runs inference with [ms-swift](https://github.com/modelscope/ms-swift).

## Installation

### Evaluation only

The evaluation suite is lightweight and has no GPU requirements:

```bash
git clone <repository-url>
cd CheMM-R1-Eval
pip install -e .
```

### Full inference stack

Reproducing model predictions requires a CUDA-compatible GPU (16 GB+ VRAM recommended):

```bash
conda create -n swift python=3.10
conda activate swift
bash setup.sh   # installs ms-swift, torch, vllm, flash-attention, etc.
```

## Quick Start

### 1. Run inference

```bash
bash test.sh
```

This downloads the [CheMM-R1 model](https://huggingface.co/anonymous1735/CheMM-R1) and the [CheMM-Bench dataset](https://huggingface.co/datasets/anonymous1735/CheMM-Bench), extracts the test data, and writes predictions to `results/chemm-r1-results.jsonl`.

Common configuration via environment variables:

```bash
CUDA_VISIBLE_DEVICES=1 bash test.sh                 # select GPU
VAL_DATASET=data/custom_test.jsonl bash test.sh     # custom dataset
```

| Variable | Default | Description |
|----------|---------|-------------|
| `VAL_DATASET` | `data/test.jsonl` | Validation dataset |
| `RESULT_PATH` | `results/chemm-r1-results.jsonl` | Output path for predictions |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device ID |
| `MAX_PIXELS` | `262144` | Maximum pixels for image processing |
| `MAX_NEW_TOKENS` | `4096` | Maximum tokens to generate |
| `WRITE_BATCH_SIZE` | `100` | Batch size for writing results |

### 2. Run evaluation

```bash
python -m chemm_eval results/chemm-r1-results.jsonl
```

or, after `pip install -e .`, use the console script:

```bash
chemm-eval results/chemm-r1-results.jsonl
```

A timestamped report is written to `results/evaluation_results_<timestamp>.txt`.

**Options:**

```text
usage: chemm-eval [-h] [--ground-truth GROUND_TRUTH] [--metrics METRIC [METRIC ...]]
                  [--fuzzy-threshold FUZZY_THRESHOLD] [--output-dir OUTPUT_DIR]
                  [--json] [--version]
                  predictions_file
```

```bash
# Custom ground truth
chemm-eval results/predictions.jsonl --ground-truth data/test.jsonl

# Run a subset of metrics
chemm-eval results/predictions.jsonl --metrics bleu fuzzy

# Also save machine-readable results
chemm-eval results/predictions.jsonl --json
```

The package can also be used programmatically:

```python
from chemm_eval import load_ground_truth, load_predictions
from chemm_eval.metrics import bleu, fuzzy, exact_match, smiles

gt = load_ground_truth("data/test.jsonl")
preds = load_predictions("results/chemm-r1-results.jsonl")

print(fuzzy.evaluate(gt, preds, threshold=90.0))
print(smiles.evaluate(gt, preds))
```

## Repository Structure

```
CheMM-R1-Eval/
├── chemm_eval/               # Evaluation package
│   ├── cli.py                # Command-line interface (python -m chemm_eval)
│   ├── data.py               # JSONL loading and <answer>/<smiles> parsing
│   └── metrics/
│       ├── bleu.py           # BLEU-1
│       ├── fuzzy.py          # RapidFuzz fuzzy matching
│       ├── exact_match.py    # Exact answer matching
│       └── smiles.py         # Joint answer + SMILES matching
├── setup.sh                  # Inference environment setup
├── test.sh                   # Model/dataset download + inference
├── pyproject.toml            # Package metadata
├── requirements.txt          # Evaluation dependencies
├── model/                    # CheMM-R1 checkpoint (downloaded by test.sh)
├── data/                     # CheMM-Bench dataset (downloaded by test.sh)
└── results/                  # Predictions and evaluation reports
```

## Data Format

**Ground truth** (`data/test.jsonl`) — one JSON object per line:

```json
{
  "images": ["path/to/image.png"],
  "conversations": [
    {"from": "human", "value": "Question text"},
    {"from": "gpt", "value": "... <answer>answer text</answer> <smiles>SMILES_string</smiles>"}
  ]
}
```

**Predictions** (ms-swift inference output):

```json
{
  "images": [{"path": "path/to/image.png"}],
  "response": "... <answer>predicted answer</answer> <smiles>predicted_SMILES</smiles>"
}
```

Predictions are aligned with ground truth by image path; answers and SMILES strings are extracted from the `<answer>` and `<smiles>` tags.

## Citation

If you use CheMM-R1, CheMM-Bench, or this evaluation suite in your research, please cite:

```bibtex
@inproceedings{huang-etal-2026-chemm,
    title = "{C}he{MM}-R1: Enhancing Chemical Structure Recognition and Elucidation with Reasoning Multimodal Large Language Models",
    author = "Huang, Liting and Zhang, Zhihao and Wang, Shoujin",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    pages = "26902--26921",
    doi = "10.18653/v1/2026.findings-acl.1341"
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details. The CheMM-Bench dataset is released under CC-BY-4.0.
