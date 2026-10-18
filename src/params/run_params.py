from __future__ import annotations

from dataclasses import dataclass

from .calibration_params import CalibrationParams
from .evaluation_params import EvaluationParams
from .model_params import ModelParams
from .pipeline_params import PipelineParams
from .quantization_params import QuantizationParams


@dataclass(frozen=True)
class RunParams:
    """Top-level parameter container, built once by ``get_run_params`` and passed to
    every step.
    """

    model: ModelParams
    calibration: CalibrationParams
    quantization: QuantizationParams
    evaluation: EvaluationParams
    pipeline: PipelineParams


def get_run_params(a) -> RunParams:
    """Build the typed RunParams container from parsed arguments."""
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
