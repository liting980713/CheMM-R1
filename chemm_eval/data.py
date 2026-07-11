"""Shared data loading and parsing utilities.

Ground-truth files follow the conversation format (``images`` +
``conversations``); prediction files are ms-swift inference outputs
(``images`` + ``response``). Records are keyed by image path, and answers /
SMILES strings are extracted from ``<answer>`` / ``<smiles>`` tags.
"""

import json
import re
from typing import Dict, Optional

ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SMILES_PATTERN = re.compile(r"<smiles>(.*?)</smiles>", re.DOTALL)


def extract_tag(text: Optional[str], pattern: re.Pattern) -> Optional[str]:
    """Extract the last occurrence of a tagged span from text."""
    if not text:
        return None
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def extract_answer(text: Optional[str]) -> Optional[str]:
    """Extract the answer from <answer></answer> tags."""
    return extract_tag(text, ANSWER_PATTERN)


def extract_smiles(text: Optional[str]) -> Optional[str]:
    """Extract the SMILES string from <smiles></smiles> tags."""
    return extract_tag(text, SMILES_PATTERN)


def normalize_image_path(images) -> Optional[str]:
    """Normalize the image field of a record to a single path string."""
    path = images
    if isinstance(path, list):
        if not path:
            return None
        path = path[0]
    if isinstance(path, dict):
        path = path.get("path")
    return path.strip() if path else None


def _iter_jsonl(jsonl_file: str):
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num} of {jsonl_file}: {e}")


def load_ground_truth(jsonl_file: str) -> Dict[str, Dict[str, Optional[str]]]:
    """Load ground-truth records keyed by image path.

    Returns a mapping of image path -> {"answer": str | None, "smiles": str | None},
    extracted from the "gpt" turn of each conversation.
    """
    ground_truth = {}
    for item in _iter_jsonl(jsonl_file):
        image_path = normalize_image_path(item.get("images", []))
        if not image_path:
            continue
        for conv in item.get("conversations", []):
            if conv.get("from") == "gpt":
                text = conv.get("value", "")
                ground_truth[image_path] = {
                    "answer": extract_answer(text),
                    "smiles": extract_smiles(text),
                }
                break
    return ground_truth


def load_predictions(jsonl_file: str) -> Dict[str, Dict[str, Optional[str]]]:
    """Load prediction records keyed by image path.

    Returns a mapping of image path -> {"answer": str | None, "smiles": str | None},
    extracted from the "response" field.
    """
    predictions = {}
    for item in _iter_jsonl(jsonl_file):
        image_path = normalize_image_path(item.get("images", []))
        if not image_path:
            continue
        response = item.get("response", "")
        predictions[image_path] = {
            "answer": extract_answer(response),
            "smiles": extract_smiles(response),
        }
    return predictions


def matched_pairs(ground_truth, predictions, require_smiles: bool = False):
    """Align ground truth and predictions on image path.

    Only records where both sides have a non-empty answer (and, when
    ``require_smiles`` is set, a non-empty SMILES string) are kept.
    Returns a list of (path, gt_record, pred_record) sorted by path.
    """

    def valid(record):
        if record["answer"] is None:
            return False
        if require_smiles and record["smiles"] is None:
            return False
        return True

    gt_valid = {p: r for p, r in ground_truth.items() if valid(r)}
    pred_valid = {p: r for p, r in predictions.items() if valid(r)}
    common = sorted(set(gt_valid) & set(pred_valid))
    return [(p, gt_valid[p], pred_valid[p]) for p in common]
