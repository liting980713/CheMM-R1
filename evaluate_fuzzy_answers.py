#!/usr/bin/env python3
"""
Script to evaluate molecular answers using RapidFuzz fuzzy matching.
Compares answers extracted from <answer></answer> tags between:
- Ground truth: combine_test.jsonl (from "gpt" conversation)
- Predictions: qwen2-5-vl-3b-both-grpo-v23-40k-combine_test-smiles.jsonl (from "response")

Matching is done using image paths and fuzzy string matching with RapidFuzz.
"""

import json
import re
from rapidfuzz import fuzz
import numpy as np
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

def compare_answers_fuzzy(ground_truth, predictions, threshold=90.0):
    """Compare answers using fuzzy matching and return detailed results."""
    fuzzy_scores = []
    exact_matches = 0
    fuzzy_matches = 0
    
    # Find common image paths
    common_paths = set(ground_truth.keys()) & set(predictions.keys())
    
    print(f"Ground truth items: {len(ground_truth)}")
    print(f"Prediction items: {len(predictions)}")
    print(f"Common items: {len(common_paths)}")
    
    if len(common_paths) == 0:
        print("No common image paths found!")
        return [], [], []
    
    detailed_results = []
    
    for path in sorted(common_paths):
        gt_answer = ground_truth[path].strip()
        pred_answer = predictions[path].strip()
        
        # Calculate fuzzy similarity score using RapidFuzz
        score = fuzz.ratio(gt_answer, pred_answer)
        fuzzy_scores.append(score)
        
        # Check exact match
        is_exact_match = gt_answer == pred_answer
        if is_exact_match:
            exact_matches += 1
        
        # Check fuzzy match above threshold
        is_fuzzy_match = score >= threshold
        if is_fuzzy_match:
            fuzzy_matches += 1
        
        detailed_results.append({
            'path': path,
            'ground_truth': gt_answer,
            'prediction': pred_answer,
            'fuzzy_score': score,
            'exact_match': is_exact_match,
            'fuzzy_match': is_fuzzy_match
        })
    
    # Sort by fuzzy score (descending)
    detailed_results.sort(key=lambda x: x['fuzzy_score'], reverse=True)
    
    # Show some examples
    print(f"\nTop 5 highest scoring matches:")
    for i, result in enumerate(detailed_results[:5]):
        print(f"  {i+1}. Score: {result['fuzzy_score']:.1f}% | {result['path']}")
        print(f"      GT:   '{result['ground_truth'][:100]}{'...' if len(result['ground_truth']) > 100 else ''}'")
        print(f"      PRED: '{result['prediction'][:100]}{'...' if len(result['prediction']) > 100 else ''}'")
        print()
    
    print(f"Bottom 5 lowest scoring matches:")
    for i, result in enumerate(detailed_results[-5:]):
        print(f"  {i+1}. Score: {result['fuzzy_score']:.1f}% | {result['path']}")
        print(f"      GT:   '{result['ground_truth'][:100]}{'...' if len(result['ground_truth']) > 100 else ''}'")
        print(f"      PRED: '{result['prediction'][:100]}{'...' if len(result['prediction']) > 100 else ''}'")
        print()
    
    return fuzzy_scores, detailed_results, common_paths

def calculate_fuzzy_metrics(fuzzy_scores, detailed_results, threshold=90.0):
    """Calculate evaluation metrics based on fuzzy matching."""
    if len(fuzzy_scores) == 0:
        return {
            'mean_fuzzy_score': 0.0,
            'median_fuzzy_score': 0.0,
            'exact_match_accuracy': 0.0,
            'fuzzy_match_accuracy': 0.0,
            'threshold_used': threshold
        }
    
    # Calculate fuzzy score statistics
    mean_score = np.mean(fuzzy_scores)
    median_score = np.median(fuzzy_scores)
    
    # Calculate exact match accuracy
    exact_matches = sum(1 for result in detailed_results if result['exact_match'])
    exact_match_accuracy = exact_matches / len(detailed_results)
    
    # Calculate fuzzy match accuracy (above threshold)
    fuzzy_matches = sum(1 for result in detailed_results if result['fuzzy_match'])
    fuzzy_match_accuracy = fuzzy_matches / len(detailed_results)
    
    return {
        'mean_fuzzy_score': mean_score,
        'median_fuzzy_score': median_score,
        'exact_match_accuracy': exact_match_accuracy,
        'fuzzy_match_accuracy': fuzzy_match_accuracy,
        'exact_matches': exact_matches,
        'fuzzy_matches': fuzzy_matches,
        'total_comparisons': len(detailed_results),
        'threshold_used': threshold
    }

def main():
    import sys

    # File paths from command line arguments or defaults
    if len(sys.argv) >= 3:
        ground_truth_file = sys.argv[1]
        predictions_file = sys.argv[2]
    else:
        ground_truth_file = 'iupac_test.jsonl'
        predictions_file = 'qwen2-5-vl-3b-answer-only-grpo-v0-combine_test-smiles.jsonl'

    fuzzy_threshold = 90.0  # Threshold for considering a fuzzy match as "correct"
    
    print("RapidFuzz Evaluation Script")
    print("="*50)
    print(f"Ground Truth File: {ground_truth_file}")
    print(f"Predictions File: {predictions_file}")
    print(f"Fuzzy Threshold: {fuzzy_threshold}%")
    print("="*50)
    
    print("\nLoading ground truth data...")
    ground_truth = load_ground_truth(ground_truth_file)
    
    print("Loading prediction data...")
    predictions = load_predictions(predictions_file)
    
    print("Comparing answers with RapidFuzz fuzzy matching...")
    fuzzy_scores, detailed_results, common_paths = compare_answers_fuzzy(
        ground_truth, predictions, threshold=fuzzy_threshold
    )
    
    if len(fuzzy_scores) == 0:
        print("No valid comparisons found!")
        return
    
    print("Calculating fuzzy metrics...")
    metrics = calculate_fuzzy_metrics(fuzzy_scores, detailed_results, threshold=fuzzy_threshold)
    
    print("\n" + "="*60)
    print("RAPIDFUZZ EVALUATION RESULTS")
    print("="*60)
    print(f"Total comparisons: {metrics['total_comparisons']}")
    print(f"Fuzzy threshold: {metrics['threshold_used']}%")
    print()
    print(f"Mean fuzzy score:      {metrics['mean_fuzzy_score']:.2f}%")
    print(f"Median fuzzy score:    {metrics['median_fuzzy_score']:.2f}%")
    print()
    print(f"Exact matches:         {metrics['exact_matches']:>4} / {metrics['total_comparisons']} ({metrics['exact_match_accuracy']*100:.2f}%)")
    print(f"Fuzzy matches (≥{fuzzy_threshold}%): {metrics['fuzzy_matches']:>4} / {metrics['total_comparisons']} ({metrics['fuzzy_match_accuracy']*100:.2f}%)")
    print("="*60)
    
    # Additional statistics - score distribution
    score_ranges = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 90), (90, 95), (95, 100)]
    print("\nScore distribution:")
    for low, high in score_ranges:
        count = sum(1 for score in fuzzy_scores if low <= score < high)
        percentage = count / len(fuzzy_scores) * 100
        print(f"  {low:>2}%-{high:>3}%: {count:>4} ({percentage:>5.1f}%)")
    
    # Perfect matches (100%)
    perfect_count = sum(1 for score in fuzzy_scores if score == 100.0)
    perfect_percentage = perfect_count / len(fuzzy_scores) * 100
    print(f"  100%:     {perfect_count:>4} ({perfect_percentage:>5.1f}%)")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main() 