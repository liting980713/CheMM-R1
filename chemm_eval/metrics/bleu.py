"""BLEU-1 evaluation of generated answers."""

from nltk.translate.bleu_score import corpus_bleu

from chemm_eval.data import matched_pairs

NAME = "BLEU Score Evaluation"


def evaluate(ground_truth, predictions):
    """Compute corpus-level BLEU-1 over answer pairs."""
    pairs = matched_pairs(ground_truth, predictions)
    if not pairs:
        return {"total_comparisons": 0, "bleu_score": 0.0}

    references = [[gt["answer"].split()] for _, gt, _ in pairs]
    candidates = [pred["answer"].split() for _, _, pred in pairs]
    bleu_score = corpus_bleu(references, candidates, weights=(1.0,))

    return {
        "total_comparisons": len(pairs),
        "bleu_score": bleu_score,
    }


def report(results) -> str:
    lines = [
        "BLEU SCORE EVALUATION RESULTS",
        "-" * 50,
        f"Total comparisons: {results['total_comparisons']}",
        f"BLEU-1 score:      {results['bleu_score']:.4f}",
    ]
    return "\n".join(lines)
