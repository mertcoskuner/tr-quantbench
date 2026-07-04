from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Task = Literal[
    "data_prep_calibration",
    "data_prep_eval",
    "baseline",
    "tokenizer",
    "quant_eval",
    "aggregate",
    "generate_slurm_tasks",
    "list_experiments",
]


@dataclass(frozen=True)
class PipelineParams:
    """Which pipeline step to dispatch and how to select experiments."""

    task: Task
    ids: tuple[str, ...] = ()
    all_experiments: bool = False
    experiments_file: str = "experiments.yaml"
    results_dir: str = "results"
