"""Data preparation entry points: calibration corpora and evaluation corpora."""

from __future__ import annotations

from params import RunParams
from src.data.calibration import build_calibration_set
from src.data.evaluation import prepare_belebele, prepare_mmlu, prepare_perplexity
from util import load_yaml, set_seed


def run_data_prep_calibration(params: RunParams) -> None:
    """
    Build the calibration JSONL for the condition selected in `params.calibration`.

    Reads source weights from configs/calibration.yaml and writes the condition's
    output_path with one document per line tagged by source.
    """
    calib_cfg = load_yaml(params.calibration.config_path)
    seed = int(calib_cfg.get("seed", 42))
    set_seed(seed)

    out = build_calibration_set(
        condition=params.calibration.condition,
        calib_config=calib_cfg,
        seed=seed,
    )
    print(f"[data_prep_calibration] done -> {out}")


def run_data_prep_eval(params: RunParams) -> None:
    """
    Materialize Belebele (TR + EN), the held-out perplexity corpus, and MMLU/TR-MMLU
    (when enabled). Each preparer logs its own outputs; this wrapper just orchestrates.
    """
    eval_cfg = load_yaml(params.evaluation.config_path)
    seed = int(eval_cfg.get("seed", 42))
    set_seed(seed)

    belebele_paths = prepare_belebele(eval_cfg)
    perplexity_paths = prepare_perplexity(eval_cfg, seed=seed)
    mmlu_paths = prepare_mmlu(eval_cfg)

    print(
        f"[data_prep_eval] done — "
        f"belebele={len(belebele_paths)}  "
        f"perplexity={len(perplexity_paths)}  "
        f"mmlu={len(mmlu_paths)}"
    )
