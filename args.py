"""Command-line options of TR-QuantBench."""

from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tr-quantbench",
        description="TR-QuantBench: Turkish-Focused Quantization Calibration and Tokenization Analysis",
    )

    p.add_argument(
        "--task",
        required=True,
        choices=[
            "data_prep_calibration",
            "data_prep_eval",
            "baseline",
            "tokenizer",
            "quant_eval",
            "aggregate",
            "generate_slurm_tasks",
            "list_experiments",
        ],
        help="Which pipeline step to execute.",
    )

    p.add_argument(
        "--model",
        default="llama-3.1-8b-instruct",
        choices=["llama-3.1-8b-instruct", "qwen-2.5-7b-instruct"],
    )
    p.add_argument("--models-config", default="experiments/models.yaml")

    p.add_argument(
        "--calibration",
        default="english",
        choices=["english", "multilingual", "turkish"],
    )
    p.add_argument("--calibration-config", default="experiments/calibration.yaml")

    p.add_argument("--method", default="gptq", choices=["gptq", "awq"])
    p.add_argument("--quantization-config", default="experiments/quantization.yaml")

    p.add_argument(
        "--evaluations",
        nargs="+",
        default=["belebele", "perplexity"],
        choices=["belebele", "perplexity", "mmlu"],
    )
    p.add_argument("--eval-config", default="experiments/evaluation.yaml")
    p.add_argument(
        "--device",
        default="cuda",
        help='"cuda" or "cpu"; main.py falls back to cpu if CUDA unavailable.',
    )

    p.add_argument(
        "--ids",
        nargs="+",
        default=[],
        help="Experiment IDs to run (overrides default selection).",
    )
    p.add_argument(
        "--all",
        dest="all_experiments",
        action="store_true",
        help="Include extension experiments when selecting from the grid.",
    )
    p.add_argument("--experiments-file", default="experiments/grid.yaml")
    p.add_argument(
        "--results-dir",
        default="results",
        help="Root directory containing baseline/, quantized/, tokenizer/ result trees.",
    )

    return p


def args_parser() -> argparse.Namespace:
    """Parse every command-line option."""
    return _build_parser().parse_args()
