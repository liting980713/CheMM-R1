#!/bin/bash

# CheMM-R1 Evaluation Test Script
# This script downloads the model and dataset, then runs inference

set -e  # Exit on error

# Configuration - Modify these variables as needed
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/model"
DATA_DIR="${SCRIPT_DIR}/data"
LOG_DIR="${SCRIPT_DIR}/logs"
RESULTS_DIR="${SCRIPT_DIR}/results"

# Inference settings
VAL_DATASET="${VAL_DATASET:-${DATA_DIR}/test.jsonl}"
RESULT_PATH="${RESULT_PATH:-${RESULTS_DIR}/chemm-r1-results.jsonl}"
GPU_DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
MAX_PIXELS="${MAX_PIXELS:-262144}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
WRITE_BATCH_SIZE="${WRITE_BATCH_SIZE:-100}"

# Create necessary directories
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DATASET_NAME=$(basename "$VAL_DATASET" .jsonl)
LOG_FILE="$LOG_DIR/test_chemm_r1_${DATASET_NAME}_${TIMESTAMP}.log"

echo "CheMM-R1 Evaluation Pipeline" | tee "$LOG_FILE"
echo "============================" | tee -a "$LOG_FILE"
echo "Started at: $(date)" | tee -a "$LOG_FILE"
echo "Running on: $(hostname)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Download model if not exists
if [ ! -d "$MODEL_DIR" ]; then
    echo "Downloading CheMM-R1 model..." | tee -a "$LOG_FILE"
    huggingface-cli download --local-dir "$MODEL_DIR" --repo-id anonymous1735/CheMM-R1 | tee -a "$LOG_FILE"
else
    echo "Model directory already exists: $MODEL_DIR" | tee -a "$LOG_FILE"
fi

# Download dataset if not exists
if [ ! -d "$DATA_DIR" ]; then
    echo "Downloading CheMM-Bench dataset..." | tee -a "$LOG_FILE"
    hf download anonymous1735/CheMM-Bench --local-dir "$DATA_DIR" --repo-type dataset | tee -a "$LOG_FILE"
else
    echo "Data directory already exists: $DATA_DIR" | tee -a "$LOG_FILE"
fi

# Unzip test_data.zip if it exists and hasn't been extracted yet
if [ -f "$DATA_DIR/test_data.zip" ]; then
    echo "Found test_data.zip, extracting..." | tee -a "$LOG_FILE"
    unzip -q -o "$DATA_DIR/test_data.zip" -d "$DATA_DIR" | tee -a "$LOG_FILE"
    echo "Test data extracted successfully" | tee -a "$LOG_FILE"
elif [ -d "$DATA_DIR/test_data" ]; then
    echo "Test data already extracted: $DATA_DIR/test_data" | tee -a "$LOG_FILE"
else
    echo "Warning: test_data.zip not found in $DATA_DIR" | tee -a "$LOG_FILE"
fi

# Check if conda environment exists and activate it
if command -v conda &> /dev/null; then
    echo "Activating conda environment 'grpo'..." | tee -a "$LOG_FILE"
    eval "$(conda shell.bash hook)"
    conda activate swift 2>/dev/null || echo "Warning: Could not activate 'grpo' environment. Continuing with current environment." | tee -a "$LOG_FILE"
else
    echo "Warning: conda not found. Continuing with current environment." | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "Configuration:" | tee -a "$LOG_FILE"
echo "  Model directory: $MODEL_DIR" | tee -a "$LOG_FILE"
echo "  Data directory: $DATA_DIR" | tee -a "$LOG_FILE"
echo "  Validation dataset: $VAL_DATASET" | tee -a "$LOG_FILE"
echo "  Result path: $RESULT_PATH" | tee -a "$LOG_FILE"
echo "  GPU device: $GPU_DEVICE" | tee -a "$LOG_FILE"
echo "  Log file: $LOG_FILE" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Run inference
echo "Starting inference..." | tee -a "$LOG_FILE"
CUDA_VISIBLE_DEVICES=$GPU_DEVICE \
MAX_PIXELS=$MAX_PIXELS \
swift infer \
 --use_hf true \
 --model "$MODEL_DIR" \
 --infer_backend pt \
 --result_path "$RESULT_PATH" \
 --max_new_tokens $MAX_NEW_TOKENS \
 --write_batch_size $WRITE_BATCH_SIZE \
 --attn_impl flash_attn \
 --val_dataset "$VAL_DATASET" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "Inference completed at: $(date)" | tee -a "$LOG_FILE"
echo "Results saved to: $RESULT_PATH" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "To run evaluation, execute:" | tee -a "$LOG_FILE"
echo "  python3 evaluate.py $RESULT_PATH" | tee -a "$LOG_FILE"