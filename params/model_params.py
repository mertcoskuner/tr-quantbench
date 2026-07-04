from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelKey = Literal["llama-3.1-8b-instruct", "qwen-2.5-7b-instruct"]


@dataclass(frozen=True)
class ModelParams:
    """Identifies a model and where to read its config."""

    key: ModelKey
    config_path: str
