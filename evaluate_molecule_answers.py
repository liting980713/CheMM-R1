#!/usr/bin/env python3
"""
Script to evaluate molecular weight predictions against ground truth.
Compares answers extracted from <answer></answer> tags between:
- Ground truth: molecule_test.jsonl (from "human" conversation)
- Predictions: sft-qwen2-5-vl-3b-molecule-molecule_test.json (from "response")

Matching is done using image paths.
"""

import json
import re
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
import sys

def extract_answer_from_text(text):
    """Extract answer from <answer></answer> tags."""
    if not text:
        return None
    
    # Find content between <answer> and </answer> tags
    pattern = r'<answer>(.*?)</answer>'
    matches = re.findall(pattern, text, re.DOTALL)
    
    if matches:
        # Return the last match (in case there are multiple)
        return matches[-1].strip()
    return None

def normalize_image_path(path):
    """Normalize image path for matching."""
    if isinstance(path, list) and len(path) > 0:
        path = path[0]
    
    if isinstance(path, dict) and 'path' in path:
        path = path['path']
    
    return path.strip() if path else None

def load_ground_truth(jsonl_file):
    """Load ground truth data from JSONL file."""
    ground_truth = {}
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                
                # Extract image path
                image_path = normalize_image_path(item.get('images', []))
                if not image_path:
                    continue
                
                # Find the gpt conversation and extract answer (ground truth)
                conversations = item.get('conversations', [])
                gpt_answer = None
                
                for conv in conversations:
                    if conv.get('from') == 'gpt':
                        gpt_text = conv.get('value', '')
                        gpt_answer = extract_answer_from_text(gpt_text)
                        break
                
                if gpt_answer is not None:
                    ground_truth[image_path] = gpt_answer
                    
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    return ground_truth

def load_predictions(jsonl_file):
    """Load predictions from JSONL file."""
    predictions = {}
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                
                # Extract image path
                images = item.get('images', [])
                image_path = None
                
                if images:
                    if isinstance(images[0], dict):
                        image_path = images[0].get('path')
                    else:
                        image_path = images[0]
                
                if not image_path:
                    continue
                    
                # Extract answer from response
                response = item.get('response', '')
                predicted_answer = extract_answer_from_text(response)
                
                if predicted_answer is not None:
                    predictions[image_path] = predicted_answer
                    
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    return predictions

def compare_answers(ground_truth, predictions):
    """Compare answers and return lists for evaluation."""
    y_true = []
    y_pred = []
    
    # Find common image paths
    common_paths = set(ground_truth.keys()) & set(predictions.keys())
    
    print(f"Ground truth items: {len(ground_truth)}")
    print(f"Prediction items: {len(predictions)}")
    print(f"Common items: {len(common_paths)}")
    
    if len(common_paths) == 0:
        print("No common image paths found!")
        return [], []
    
    mismatches = []
    matches = []
    
    for path in sorted(common_paths):
        gt_answer = ground_truth[path].strip()
        pred_answer = predictions[path].strip()
        
        # Check if answers match exactly
        is_match = gt_answer == pred_answer
        
        y_true.append(gt_answer)
        y_pred.append(pred_answer)
        
        if is_match:
            matches.append((path, gt_answer, pred_answer))
        else:
            mismatches.append((path, gt_answer, pred_answer))
    
    # Show some examples
    print(f"\nFirst 5 matches:")
    for i, (path, gt, pred) in enumerate(matches[:5]):
        print(f"  {i+1}. {path}: GT='{gt}' PRED='{pred}'")
    
    print(f"\nFirst 5 mismatches:")
    for i, (path, gt, pred) in enumerate(mismatches[:5]):
        print(f"  {i+1}. {path}: GT='{gt}' PRED='{pred}'")
    
    return y_true, y_pred

def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    if len(y_true) == 0:
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
    
    # Convert to binary classification (exact match vs no match)
    y_true_binary = [1] * len(y_true)  # All ground truth are considered "correct"
    y_pred_binary = [1 if pred == true else 0 for pred, true in zip(y_pred, y_true)]
    
    accuracy = accuracy_score(y_true_binary, y_pred_binary)
    
    # For precision, recall, F1: treat this as binary classification
    # where 1 = correct prediction, 0 = incorrect prediction
    if sum(y_pred_binary) == 0:  # No positive predictions
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    else:
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def main():
    import sys

    # File paths from command line arguments or defaults
    if len(sys.argv) >= 3:
        ground_truth_file = sys.argv[1]
        predictions_file = sys.argv[2]
    else:
        ground_truth_file = 'combine_test.jsonl'
        predictions_file = 'qwen2-5-vl-3b-answer-only-grpo-v0-combine_test-smiles.jsonl'

    print("Loading ground truth data...")
    ground_truth = load_ground_truth(ground_truth_file)
    
    print("Loading prediction data...")
    predictions = load_predictions(predictions_file)
    
    print("Comparing answers...")
    y_true, y_pred = compare_answers(ground_truth, predictions)
    
    if len(y_true) == 0:
        print("No valid comparisons found!")
        return
    
    print("Calculating metrics...")
    metrics = calculate_metrics(y_true, y_pred)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Total comparisons: {len(y_true)}")
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"F1-Score:  {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    main()