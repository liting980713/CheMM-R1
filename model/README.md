---
license: mit
---

# CheMM-R1 Model

This directory contains the CheMM-R1 model checkpoint for multimodal chemistry understanding.

## Overview

CheMM-R1 is a vision-language model specifically designed for chemistry tasks, including molecular structure recognition, SMILES generation, spectral analysis, and chemical property prediction.

## Model Download

The model is automatically downloaded when you run `test.sh`:

```bash
# Automatic download (recommended)
bash test.sh

# Manual download
huggingface-cli download --local-dir model --repo-id anonymous1735/CheMM-R1
```

## Model Architecture

- **Base Model**: Qwen2.5-VL-3B
- **Training**: Fine-tuned with GRPO (Generalized Reinforcement Policy Optimization)
- **Modalities**: Vision + Language
- **Specialization**: Chemistry domain understanding

## Directory Structure

After download, this directory will contain:

```
model/
├── README.md              # This file
├── config.json           # Model configuration
├── model.safetensors.*   # Model weights
├── tokenizer.json        # Tokenizer configuration
├── tokenizer_config.json # Tokenizer settings
├── preprocessor_config.json # Image preprocessor config
├── generation_config.json   # Generation settings
└── ...                   # Other model files
```

## Model Capabilities

CheMM-R1 can perform the following chemistry tasks:

1. **Molecular Structure Recognition**
   - Identify chemical structures from images
   - Generate IUPAC names from structures

2. **SMILES Generation**
   - Convert molecular structures to SMILES notation
   - Validate and correct SMILES strings

3. **Spectroscopic Analysis**
   - Interpret NMR spectra
   - Analyze IR and Mass spectra
   - Identify compounds from spectral data

4. **Chemical Property Prediction**
   - Predict molecular properties
   - Estimate chemical reactivity
   - Determine functional groups

## Usage

### Inference with test.sh

```bash
# Basic inference
bash test.sh

# Custom configuration
CUDA_VISIBLE_DEVICES=1 MAX_NEW_TOKENS=4096 bash test.sh
```

### Direct Inference with Swift

```bash
CUDA_VISIBLE_DEVICES=0 \
swift infer \
  --use_hf true \
  --model "model" \
  --infer_backend pt \
  --result_path "results.jsonl" \
  --max_new_tokens 4096 \
  --val_dataset "data/test.jsonl"
```

### Inference Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `model` | Path to model directory |
| `--max_new_tokens` | 4096 | Maximum tokens to generate |
| `--infer_backend` | pt | Inference backend (pt/vllm) |
| `--attn_impl` | flash_attn | Attention implementation |
| `MAX_PIXELS` | 262144 | Max pixels for image processing |

## Model Specifications

- **Model Size**: ~3B parameters
- **Input**:
  - Images: Chemical structures, spectra, diagrams
  - Text: Questions, prompts, descriptions
- **Output**:
  - Text responses with structured tags
  - `<answer>...</answer>` for main answers
  - `<smiles>...</smiles>` for SMILES notation

## Requirements

- **Python**: 3.10+
- **CUDA**: 11.8+ (for GPU acceleration)
- **Memory**:
  - GPU: 16GB+ VRAM recommended
  - RAM: 32GB+ recommended
- **Dependencies**: See `requirements.txt`

## Performance

CheMM-R1 achieves strong performance on CheMM-Bench:

- **Molecular Recognition**: High accuracy on structure identification
- **SMILES Generation**: Accurate chemical notation generation
- **Spectral Analysis**: Reliable spectroscopic interpretation
- **Multi-task Learning**: Robust across diverse chemistry tasks

## Model Source

- **HuggingFace Repository**: [anonymous1735/CheMM-R1](https://huggingface.co/anonymous1735/CheMM-R1)
- **License**: MIT
- **Base Model**: Qwen2.5-VL-3B

## Troubleshooting

### Out of Memory Issues

- Reduce `MAX_PIXELS` (e.g., 131072)
- Reduce `max_new_tokens` (e.g., 2048)
- Use a GPU with more VRAM

### Slow Inference

- Install Flash Attention for faster attention computation
- Use `--infer_backend vllm` for optimized inference
- Reduce batch size with `--write_batch_size`

### Model Not Found

Make sure the model is downloaded:
```bash
huggingface-cli download --local-dir model --repo-id anonymous1735/CheMM-R1
```

## Notes

- The model expects images in standard formats (PNG, JPG, etc.)
- Answers are structured with XML-style tags for easy parsing
- The model is optimized for chemistry-specific tasks
- Flash Attention is recommended for optimal performance
