#!/usr/bin/env python3
"""
Overall evaluation script that runs all 4 evaluation methods and saves results to a file.
Uses a single ground truth file: data/test.jsonl
"""

import os
import sys
import subprocess
from datetime import datetime
import argparse

def ensure_results_dir():
    """Create results directory if it doesn't exist."""
    os.makedirs('results', exist_ok=True)

def run_evaluation_script(script_name, description, ground_truth_file, predictions_file):
    """Run an evaluation script and capture its output."""
    print(f"\n{'='*70}")
    print(f"Running {description}...")
    print(f"Ground Truth: {ground_truth_file}")
    print(f"Predictions: {predictions_file}")
    print(f"{'='*70}\n")

    try:
        result = subprocess.run(
            ['python3', script_name, ground_truth_file, predictions_file],
            capture_output=True,
            text=True,
            timeout=300  # 5 minutes timeout
        )

        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"

        if result.returncode != 0:
            output += f"\n[ERROR] Script exited with code {result.returncode}"

        return output

    except subprocess.TimeoutExpired:
        return f"[ERROR] Script timed out after 5 minutes"
    except Exception as e:
        return f"[ERROR] Failed to run script: {str(e)}"

def main():
    """Run all evaluation scripts and save results."""

    parser = argparse.ArgumentParser(description='Run all CheMM-R1 evaluations')
    parser.add_argument('predictions_file', help='Path to predictions JSONL file')
    parser.add_argument('--ground-truth', default='data/test.jsonl',
                        help='Path to ground truth file (default: data/test.jsonl)')

    args = parser.parse_args()

    # Ensure results directory exists
    ensure_results_dir()

    # Generate timestamp for results file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"results/evaluation_results_{timestamp}.txt"

    print(f"CheMM-R1 Evaluation Suite")
    print(f"{'='*70}")
    print(f"Ground Truth file: {args.ground_truth}")
    print(f"Predictions file: {args.predictions_file}")
    print(f"Results will be saved to: {results_file}")
    print(f"{'='*70}")

    # Check if input files exist
    for file_path in [args.predictions_file, args.ground_truth]:
        if not os.path.exists(file_path):
            print(f"[WARNING] File not found: {file_path}")

    # List of evaluation scripts with descriptions
    evaluations = [
        ('evaluate_bleu_score.py', 'BLEU Score Evaluation'),
        ('evaluate_fuzzy_answers.py', 'Fuzzy Matching Evaluation'),
        ('evaluate_molecule_answers.py', 'Molecule Answer Evaluation'),
        ('evaluate_molecule_smiles.py', 'Molecule SMILES Evaluation')
    ]

    # Collect all results
    all_results = []
    all_results.append("="*70)
    all_results.append("CheMM-R1 EVALUATION RESULTS")
    all_results.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    all_results.append(f"Ground Truth file: {args.ground_truth}")
    all_results.append(f"Predictions file: {args.predictions_file}")
    all_results.append("="*70)
    all_results.append("")

    # Run each evaluation
    for script_name, description in evaluations:
        # Check if script exists
        if not os.path.exists(script_name):
            output = f"[WARNING] Script not found: {script_name}"
            print(output)
            all_results.append(f"\n{description}")
            all_results.append("-"*70)
            all_results.append(output)
            all_results.append("")
            continue

        # Run the evaluation
        output = run_evaluation_script(script_name, description, args.ground_truth, args.predictions_file)

        # Print to console
        print(output)

        # Add to results
        all_results.append(f"\n{description}")
        all_results.append("-"*70)
        all_results.append(output)
        all_results.append("")

    # Write all results to file
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_results))

    print(f"\n{'='*70}")
    print(f"All evaluations completed!")
    print(f"Results saved to: {results_file}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
