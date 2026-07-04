from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EvalTask = Literal["belebele", "perplexity", "mmlu"]


@dataclass(frozen=True)
class EvaluationParams:
    """Which evaluation tasks to run and where the eval config lives."""

    tasks: tuple[EvalTask, ...] = ("belebele", "perplexity")
    config_path: str = "configs/evaluation.yaml"
    device: str = "cuda"
