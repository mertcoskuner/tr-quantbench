from __future__ import annotations

from dataclasses import dataclass

from .calibration_params import CalibrationParams
from .evaluation_params import EvaluationParams
from .model_params import ModelParams
from .pipeline_params import PipelineParams
from .quantization_params import QuantizationParams


@dataclass(frozen=True)
class RunParams:
    """Top-level container — built once in arguments.py, passed everywhere."""

    model: ModelParams
    calibration: CalibrationParams
    quantization: QuantizationParams
    evaluation: EvaluationParams
    pipeline: PipelineParams
