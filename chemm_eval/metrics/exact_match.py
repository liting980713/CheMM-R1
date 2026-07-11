"""Exact-match evaluation of generated answers."""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from chemm_eval.data import matched_pairs

NAME = "Molecule Answer Evaluation"


def _classification_metrics(correct_flags):
    """Binary classification metrics where 1 = correct prediction."""
    y_true = [1] * len(correct_flags)
    if sum(correct_flags) == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}
    return {
        "accuracy": accuracy_score(y_true, correct_flags),
        "precision": precision_score(y_true, correct_flags, zero_division=0),
        "recall": recall_score(y_true, correct_flags, zero_division=0),
        "f1_score": f1_score(y_true, correct_flags, zero_division=0),
    }


def evaluate(ground_truth, predictions):
    """Exact string matching between ground-truth and predicted answers."""
    pairs = matched_pairs(ground_truth, predictions)
    if not pairs:
        return {"total_comparisons": 0, "accuracy": 0.0, "precision": 0.0,
                "recall": 0.0, "f1_score": 0.0}

    correct = [1 if gt["answer"] == pred["answer"] else 0 for _, gt, pred in pairs]
    results = _classification_metrics(correct)
    results["total_comparisons"] = len(pairs)
    return results


def report(results) -> str:
    lines = [
        "MOLECULE ANSWER EVALUATION RESULTS (exact match)",
        "-" * 50,
        f"Total comparisons: {results['total_comparisons']}",
        f"Accuracy:  {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)",
        f"Precision: {results['precision']:.4f} ({results['precision'] * 100:.2f}%)",
        f"Recall:    {results['recall']:.4f} ({results['recall'] * 100:.2f}%)",
        f"F1-Score:  {results['f1_score']:.4f} ({results['f1_score'] * 100:.2f}%)",
    ]
    return "\n".join(lines)
