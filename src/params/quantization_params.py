from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

QuantMethod = Literal["gptq", "awq"]


@dataclass(frozen=True)
class QuantizationParams:
    """Quantization method selector (bits/group_size/etc. live in the YAML)."""

    method: QuantMethod
    config_path: str
