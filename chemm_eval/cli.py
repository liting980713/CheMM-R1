"""Command-line interface for the CheMM-R1 evaluation suite.

Usage:
    python -m chemm_eval results/chemm-r1-results.jsonl
    python -m chemm_eval results/chemm-r1-results.jsonl --metrics bleu fuzzy
    chemm-eval results/chemm-r1-results.jsonl --ground-truth data/test.jsonl
"""

import argparse
import json
import os
import sys
from datetime import datetime

from chemm_eval import __version__
from chemm_eval.data import load_ground_truth, load_predictions
from chemm_eval.metrics import METRICS, fuzzy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chemm-eval",
        description="Evaluate model predictions on CheMM-Bench.",
    )
    parser.add_argument("predictions_file", help="Path to predictions JSONL file")
    parser.add_argument(
        "--ground-truth",
        default="data/test.jsonl",
        help="Path to ground-truth JSONL file (default: data/test.jsonl)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=sorted(METRICS),
        default=sorted(METRICS),
        metavar="METRIC",
        help=f"Metrics to run (default: all). Choices: {', '.join(sorted(METRICS))}",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=fuzzy.DEFAULT_THRESHOLD,
        help=f"Similarity threshold for a fuzzy match (default: {fuzzy.DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for the evaluation report (default: results)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also save results as JSON next to the text report",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    for path in (args.predictions_file, args.ground_truth):
        if not os.path.exists(path):
            print(f"Error: file not found: {path}", file=sys.stderr)
            return 1

    print("CheMM-R1 Evaluation Suite")
    print("=" * 70)
    print(f"Ground truth: {args.ground_truth}")
    print(f"Predictions:  {args.predictions_file}")
    print(f"Metrics:      {', '.join(args.metrics)}")
    print("=" * 70)

    ground_truth = load_ground_truth(args.ground_truth)
    predictions = load_predictions(args.predictions_file)
    print(f"Loaded {len(ground_truth)} ground-truth and {len(predictions)} prediction records.")

    all_results = {}
    report_sections = [
        "=" * 70,
        "CheMM-R1 EVALUATION RESULTS",
        f"Generated:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Ground truth: {args.ground_truth}",
        f"Predictions:  {args.predictions_file}",
        "=" * 70,
    ]

    for name in args.metrics:
        metric = METRICS[name]
        kwargs = {"threshold": args.fuzzy_threshold} if name == "fuzzy" else {}
        results = metric.evaluate(ground_truth, predictions, **kwargs)
        all_results[name] = results

        section = metric.report(results)
        print(f"\n{section}")
        report_sections.append(f"\n{section}")

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = os.path.join(args.output_dir, f"evaluation_results_{timestamp}.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_sections) + "\n")

    print(f"\n{'=' * 70}")
    print(f"Report saved to: {report_file}")

    if args.json:
        json_file = os.path.join(args.output_dir, f"evaluation_results_{timestamp}.json")
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"JSON results saved to: {json_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
