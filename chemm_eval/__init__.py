"""CheMM-R1 evaluation toolkit.

Evaluation suite for CheMM-R1 (Findings of ACL 2026) on the CheMM-Bench
benchmark: BLEU, fuzzy matching, exact answer matching, and joint
answer + SMILES matching.
"""

__version__ = "1.0.0"

from chemm_eval.data import load_ground_truth, load_predictions

__all__ = ["load_ground_truth", "load_predictions", "__version__"]
