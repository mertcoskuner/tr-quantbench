"""
Single argument parser for the entire project.

Every command-line argument the project understands is declared here.
parse_arguments() returns a fully-populated RunParams dataclass which is
then threaded through main.py and the dispatch functions.

No other file in this project may call argparse.
"""

from __future__ import annotations

import argparse

from params import (
    CalibrationParams,
    EvaluationParams,
    ModelParams,
    PipelineParams,
    QuantizationParams,
    RunParams,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tr-quantbench",
        description="TR-QuantBench: Turkish-Focused Quantization Calibration and Tokenization Analysis",
    )

    # -- Pipeline step selector ----------------------------------------------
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

    # -- Model ---------------------------------------------------------------
    p.add_argument(
        "--model",
        default="llama-3.1-8b-instruct",
        choices=["llama-3.1-8b-instruct", "qwen-2.5-7b-instruct"],
    )
    p.add_argument("--models-config", default="configs/models.yaml")

    # -- Calibration ---------------------------------------------------------
    p.add_argument(
        "--calibration",
        default="english",
        choices=["english", "multilingual", "turkish"],
    )
    p.add_argument("--calibration-config", default="configs/calibration.yaml")

    # -- Quantization --------------------------------------------------------
    p.add_argument("--method", default="gptq", choices=["gptq", "awq"])
    p.add_argument("--quantization-config", default="configs/quantization.yaml")

    # -- Evaluation ----------------------------------------------------------
    p.add_argument(
        "--evaluations",
        nargs="+",
        default=["belebele", "perplexity"],
        choices=["belebele", "perplexity", "mmlu"],
    )
    p.add_argument("--eval-config", default="configs/evaluation.yaml")
    p.add_argument("--device", default="cuda",
                   help='"cuda" or "cpu"; main.py falls back to cpu if CUDA unavailable.')

    # -- Experiment grid selection ------------------------------------------
    p.add_argument("--ids", nargs="+", default=[],
                   help="Experiment IDs to run (overrides default selection).")
    p.add_argument("--all", dest="all_experiments", action="store_true",
                   help="Include extension experiments when selecting from the grid.")
    p.add_argument("--experiments-file", default="experiments.yaml")
    p.add_argument("--results-dir", default="results",
                   help="Root directory containing baseline/, quantized/, tokenizer/ result trees.")

    return p


def parse_arguments() -> RunParams:
    """Parse argv once and return the typed RunParams container."""
    a = _build_parser().parse_args()

    return RunParams(
        model=ModelParams(
            key=a.model,
            config_path=a.models_config,
        ),
        calibration=CalibrationParams(
            condition=a.calibration,
            config_path=a.calibration_config,
        ),
        quantization=QuantizationParams(
            method=a.method,
            config_path=a.quantization_config,
        ),
        evaluation=EvaluationParams(
            tasks=tuple(a.evaluations),
            config_path=a.eval_config,
            device=a.device,
        ),
        pipeline=PipelineParams(
            task=a.task,
            ids=tuple(a.ids),
            all_experiments=a.all_experiments,
            experiments_file=a.experiments_file,
            results_dir=a.results_dir,
        ),
    )
