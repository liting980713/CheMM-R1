"""Evaluation metrics for CheMM-Bench."""

from chemm_eval.metrics import bleu, exact_match, fuzzy, smiles

METRICS = {
    "bleu": bleu,
    "fuzzy": fuzzy,
    "answer": exact_match,
    "smiles": smiles,
}

__all__ = ["METRICS", "bleu", "exact_match", "fuzzy", "smiles"]
