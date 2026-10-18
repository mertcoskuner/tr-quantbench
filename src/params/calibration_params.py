from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CalibCondition = Literal["english", "multilingual", "turkish"]


@dataclass(frozen=True)
class CalibrationParams:
    """Selects a single calibration condition (sources/seed/budget live in the YAML)."""

    condition: CalibCondition
    config_path: str
