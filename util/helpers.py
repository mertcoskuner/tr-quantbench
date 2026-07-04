"""
Shared utilities: config loading, seeding, IO, run announcements.

Heavy imports (torch, numpy) are in the functions that need them so
that lightweight tasks start instantly.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator

import yaml

if TYPE_CHECKING:
    from params import RunParams



def load_yaml(path: str | os.PathLike) -> dict:
    """
    Here we will use a helper function to load our yaml configurations.

    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {path} must be a mapping, got {type(data).__name__}")
    return data


def set_seed(seed: int) -> None:
    """Set seeds for python, numpy, torch (CPU + CUDA) for reproducibility."""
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


def ensure_dir(path: str | os.PathLike) -> Path:
    """Create the directory at `path` (and any missing parents) and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | os.PathLike, obj: Any, indent: int = 2) -> None:
    """Write `obj` as pretty JSON to `path`, creating parent directories as needed."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)


def write_jsonl(path: str | os.PathLike, items: Iterable[Any]) -> int:
    """Write each item in `items` as one JSON object per line; return the count written."""
    p = Path(path)
    ensure_dir(p.parent)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


def read_jsonl(path: str | os.PathLike) -> Iterator[Any]:
    """Yield decoded JSON objects from a JSONL file, skipping blank lines."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def quant_artifact_dir(root: str | os.PathLike, model_key: str, method: str, calibration: str) -> Path:
    """results/quantized/{model}/{method}/{calibration}/"""
    return Path(root) / "quantized" / model_key / method / calibration


def announce(params: "RunParams") -> None:
    """Print a one-line header describing the run so the user can see what kicked off."""
    p = params
    print(
        f"[tr-quantbench] task={p.pipeline.task}  model={p.model.key}  "
        f"method={p.quantization.method}  calibration={p.calibration.condition}  "
        f"evals={','.join(p.evaluation.tasks)}"
    )
