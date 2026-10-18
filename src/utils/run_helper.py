"""Seeding, quantized-artifact paths and the run banner."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.params.run_params import RunParams


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def quant_artifact_dir(
    root: str | os.PathLike, model_key: str, method: str, calibration: str
) -> Path:
    """Return ``results/quantized/{model}/{method}/{calibration}/`` for the run."""
    return Path(root) / "quantized" / model_key / method / calibration


def announce(params: "RunParams") -> None:
    """Print a one-line header describing the run."""
    p = params
    print(
        f"[tr-quantbench] task={p.pipeline.task}  model={p.model.key}  "
        f"method={p.quantization.method}  calibration={p.calibration.condition}  "
        f"evals={','.join(p.evaluation.tasks)}"
    )
