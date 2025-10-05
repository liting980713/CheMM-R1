# CheMM-R1 Evaluation

Evaluation framework for CheMM-R1, a multimodal chemistry model for chemical structure understanding and analysis.

## Overview

This repository provides automated evaluation tools for CheMM-R1 model performance on chemistry tasks including:
- BLEU score evaluation for text generation
- Fuzzy matching for molecular answers
- Molecule answer evaluation (exact matching)
- Molecule SMILES evaluation

## Requirements

- Python 3.10
- CUDA-compatible GPU (recommended)
- Conda (recommended for environment management)

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd CheMM-R1-Eval
```

### 2. Set up the environment

```bash
# Create and activate conda environment
conda create -n swift python=3.10
conda activate swift

# Run setup script
bash setup.sh
```

Or install dependencies manually:

```bash
pip install -r requirements.txt
```

### 3. Install Flash Attention (If not installed already)

```bash
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install
cd ..
```

## Quick Start

### 1. Download model and dataset, run inference

```bash
bash test.sh
```

This script will:
- Download the CheMM-R1 model from HuggingFace
- Download the CheMM-Bench dataset
- Extract test data automatically
- Run inference and save results to `results/chemm-r1-results.jsonl`

### 2. Run evaluation

```bash
python3 evaluate.py results/chemm-r1-results.jsonl
```

Results will be saved to `results/evaluation_results_YYYYMMDD_HHMMSS.txt`

## Usage

### Running Inference

**Basic usage:**
```bash
bash test.sh
```

**Custom configuration:**
```bash
# Use custom GPU
CUDA_VISIBLE_DEVICES=2 bash test.sh

# Use custom dataset
VAL_DATASET=data/custom_test.jsonl bash test.sh

# Combine multiple options
CUDA_VISIBLE_DEVICES=1 VAL_DATASET=data/my_test.jsonl bash test.sh
```

### Running Evaluation

**Basic usage (default ground truth: data/test.jsonl):**
```bash
python3 evaluate.py <predictions_file>
```

**Custom ground truth file:**
```bash
python3 evaluate.py <predictions_file> --ground-truth <ground_truth_file>
```

**Example:**
```bash
python3 evaluate.py results/chemm-r1-results.jsonl --ground-truth data/test.jsonl
```

### Individual Evaluation Scripts

You can also run individual evaluation metrics:

```bash
# BLEU score evaluation
python3 evaluate_bleu_score.py data/test.jsonl results/predictions.jsonl

# Fuzzy matching evaluation
python3 evaluate_fuzzy_answers.py data/test.jsonl results/predictions.jsonl

# Molecule answer evaluation
python3 evaluate_molecule_answers.py data/test.jsonl results/predictions.jsonl

# Molecule SMILES evaluation
python3 evaluate_molecule_smiles.py data/test.jsonl results/predictions.jsonl
```

## Project Structure

```
CheMM-R1-Eval/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── setup.sh                          # Environment setup script
├── test.sh                           # Model download and inference script
├── evaluate.py                       # Main evaluation orchestrator
├── evaluate_bleu_score.py           # BLEU score evaluation
├── evaluate_fuzzy_answers.py        # Fuzzy matching evaluation
├── evaluate_molecule_answers.py     # Molecule answer evaluation
├── evaluate_molecule_smiles.py      # Molecule SMILES evaluation
├── model/                           # Downloaded model (created by test.sh)
├── data/                            # Downloaded dataset (created by test.sh)
│   ├── test.jsonl                  # Ground truth test data
│   └── test_data/                  # Extracted test images/data
├── logs/                            # Inference logs (created by test.sh)
└── results/                         # Inference and evaluation results
    ├── chemm-r1-results.jsonl      # Model predictions
    └── evaluation_results_*.txt     # Evaluation results
```

## Evaluation Metrics

### 1. BLEU Score
Measures text generation quality using BLEU-1 score for generated chemical descriptions.

### 2. Fuzzy Matching
Uses RapidFuzz to calculate similarity scores between predicted and ground truth answers. Reports:
- Mean/median fuzzy scores
- Exact match accuracy
- Fuzzy match accuracy (threshold: 90%)

### 3. Molecule Answer Evaluation
Exact string matching for molecule-related answers. Reports:
- Accuracy
- Precision
- Recall
- F1-score

### 4. Molecule SMILES Evaluation
Evaluates both molecular structure answers and SMILES notation. Reports:
- Accuracy
- Precision
- Recall
- F1-score

## Configuration Options

### test.sh Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VAL_DATASET` | `data/test.jsonl` | Path to validation dataset |
| `RESULT_PATH` | `results/chemm-r1-results.jsonl` | Output path for predictions |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device ID |
| `MAX_PIXELS` | `262144` | Maximum pixels for image processing |
| `MAX_NEW_TOKENS` | `4096` | Maximum tokens to generate |
| `WRITE_BATCH_SIZE` | `100` | Batch size for writing results |

### evaluate.py Arguments

```bash
python3 evaluate.py [-h] [--ground-truth GROUND_TRUTH] predictions_file

positional arguments:
  predictions_file      Path to predictions JSONL file

optional arguments:
  -h, --help           Show help message and exit
  --ground-truth PATH  Path to ground truth file (default: data/test.jsonl)
```

## Data Format

### Input Format (Ground Truth)

```json
{
  "images": ["path/to/image.png"],
  "conversations": [
    {"from": "human", "value": "Question text"},
    {"from": "gpt", "value": "Ground truth <answer>answer text</answer> <smiles>SMILES_string</smiles>"}
  ]
}
```

### Output Format (Predictions)

```json
{
  "images": [{"path": "path/to/image.png"}],
  "response": "Model response <answer>predicted answer</answer> <smiles>predicted_SMILES</smiles>"
}
```

## Troubleshooting

### CUDA Out of Memory
- Reduce `MAX_PIXELS` or `WRITE_BATCH_SIZE`
- Use a GPU with more memory
- Process smaller batches

### Conda Environment Not Found
The script will continue with the current environment if `swift` conda environment is not found.

## License

This project is licensed under the MIT License - see LICENSE for details.

