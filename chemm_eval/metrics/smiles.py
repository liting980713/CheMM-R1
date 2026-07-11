"""Joint answer + SMILES exact-match evaluation."""

from chemm_eval.data import matched_pairs
from chemm_eval.metrics.exact_match import _classification_metrics

NAME = "Molecule SMILES Evaluation"


def evaluate(ground_truth, predictions):
    """Exact matching over answer and SMILES pairs jointly.

    A prediction counts as correct only when both the answer and the SMILES
    string exactly match the ground truth.
    """
    pairs = matched_pairs(ground_truth, predictions, require_smiles=True)
    if not pairs:
        return {"total_comparisons": 0, "accuracy": 0.0, "precision": 0.0,
                "recall": 0.0, "f1_score": 0.0}

    correct = [
        1 if gt["answer"] == pred["answer"] and gt["smiles"] == pred["smiles"] else 0
        for _, gt, pred in pairs
    ]
    results = _classification_metrics(correct)
    results["total_comparisons"] = len(pairs)
    return results


def report(results) -> str:
    lines = [
        "MOLECULE SMILES EVALUATION RESULTS (answer + SMILES exact match)",
        "-" * 50,
        f"Total comparisons: {results['total_comparisons']}",
        f"Accuracy:  {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)",
        f"Precision: {results['precision']:.4f} ({results['precision'] * 100:.2f}%)",
        f"Recall:    {results['recall']:.4f} ({results['recall'] * 100:.2f}%)",
        f"F1-Score:  {results['f1_score']:.4f} ({results['f1_score'] * 100:.2f}%)",
    ]
    return "\n".join(lines)
