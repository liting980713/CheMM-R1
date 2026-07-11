"""Fuzzy string matching evaluation of generated answers using RapidFuzz."""

import numpy as np
from rapidfuzz import fuzz

from chemm_eval.data import matched_pairs

NAME = "Fuzzy Matching Evaluation"

DEFAULT_THRESHOLD = 90.0

SCORE_RANGES = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 90), (90, 95), (95, 100)]


def evaluate(ground_truth, predictions, threshold: float = DEFAULT_THRESHOLD):
    """Score answer pairs with fuzz.ratio and report match rates."""
    pairs = matched_pairs(ground_truth, predictions)
    if not pairs:
        return {
            "total_comparisons": 0,
            "threshold": threshold,
            "mean_fuzzy_score": 0.0,
            "median_fuzzy_score": 0.0,
            "exact_matches": 0,
            "fuzzy_matches": 0,
            "exact_match_accuracy": 0.0,
            "fuzzy_match_accuracy": 0.0,
            "score_distribution": [],
        }

    scores = []
    exact_matches = 0
    for _, gt, pred in pairs:
        gt_answer = gt["answer"]
        pred_answer = pred["answer"]
        scores.append(fuzz.ratio(gt_answer, pred_answer))
        if gt_answer == pred_answer:
            exact_matches += 1

    fuzzy_matches = sum(1 for s in scores if s >= threshold)
    total = len(pairs)

    distribution = [
        (low, high, sum(1 for s in scores if low <= s < high))
        for low, high in SCORE_RANGES
    ]
    distribution.append((100, 100, sum(1 for s in scores if s == 100.0)))

    return {
        "total_comparisons": total,
        "threshold": threshold,
        "mean_fuzzy_score": float(np.mean(scores)),
        "median_fuzzy_score": float(np.median(scores)),
        "exact_matches": exact_matches,
        "fuzzy_matches": fuzzy_matches,
        "exact_match_accuracy": exact_matches / total,
        "fuzzy_match_accuracy": fuzzy_matches / total,
        "score_distribution": distribution,
    }


def report(results) -> str:
    total = results["total_comparisons"]
    threshold = results["threshold"]
    lines = [
        "FUZZY MATCHING EVALUATION RESULTS",
        "-" * 50,
        f"Total comparisons: {total}",
        f"Fuzzy threshold:   {threshold}%",
        f"Mean fuzzy score:   {results['mean_fuzzy_score']:.2f}%",
        f"Median fuzzy score: {results['median_fuzzy_score']:.2f}%",
        f"Exact matches:          {results['exact_matches']:>5} / {total} "
        f"({results['exact_match_accuracy'] * 100:.2f}%)",
        f"Fuzzy matches (>={threshold:g}%): {results['fuzzy_matches']:>5} / {total} "
        f"({results['fuzzy_match_accuracy'] * 100:.2f}%)",
    ]
    if results["score_distribution"]:
        lines.append("Score distribution:")
        for low, high, count in results["score_distribution"]:
            label = "100%" if low == high == 100 else f"{low:>2}%-{high:>3}%"
            pct = count / total * 100 if total else 0.0
            lines.append(f"  {label:<9} {count:>5} ({pct:>5.1f}%)")
    return "\n".join(lines)
