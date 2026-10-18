"""FP16 baseline: load the configured model, run eval tasks, write results JSON."""

from __future__ import annotations

from pathlib import Path

from src.params.run_params import RunParams
from src.models.loader import load_model
from src.utils.eval_helper import run_evaluations
from src.utils.io_helper import load_yaml, write_json
from src.utils.run_helper import set_seed


def run_baseline(params: RunParams) -> None:
    """Evaluate the FP16 model on every task and write
    ``results/baseline/{model}/results.json``.
    """
    models_cfg = load_yaml(params.model.config_path)
    eval_cfg = load_yaml(params.evaluation.config_path)

    seed = int(eval_cfg.get("seed", 42))
    set_seed(seed)

    model, tokenizer = load_model(
        params.model.key,
        models_cfg,
        device=params.evaluation.device,
    )

    eval_results = run_evaluations(
        model=model,
        tokenizer=tokenizer,
        tasks=params.evaluation.tasks,
        eval_config=eval_cfg,
        device=params.evaluation.device,
    )

    out_path = Path("results") / "baseline" / params.model.key / "results.json"
    payload = {
        "model": params.model.key,
        "kind": "baseline",
        "dtype": models_cfg["models"][params.model.key].get("dtype", "float16"),
        "evaluations": eval_results,
    }
    write_json(out_path, payload)

    print(f"[baseline] {params.model.key} -> {out_path}")
