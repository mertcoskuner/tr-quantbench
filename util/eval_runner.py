"""Run a set of evaluation tasks against a single (model, tokenizer) pair.

Eval task implementations live in src/evaluation/. They are imported lazily so
this module can be imported even before those files have content.

Each task module is expected to expose `evaluate(model, tokenizer, config, device)`
returning a JSON-serializable dict.
"""

from __future__ import annotations

from typing import Any, Mapping


def load_task(task_name: str):
    """Lazily import the evaluator function for `task_name` from src/evaluation/.

    Returns the module's `evaluate(model, tokenizer, config, device)` callable.
    Raises ValueError for unknown task names and NotImplementedError if the
    target module exists but has not defined `evaluate` yet.
    """
    if task_name == "belebele":
        from src.evaluation import belebele as mod
    elif task_name == "perplexity":
        from src.evaluation import perplexity as mod
    elif task_name == "mmlu":
        from src.evaluation import mmlu as mod
    else:
        raise ValueError(f"Unknown evaluation task: {task_name}")
    if not hasattr(mod, "evaluate"):
        raise NotImplementedError(
            f"src/evaluation/{task_name}.py does not define evaluate(model, tokenizer, config, device)."
        )
    return mod.evaluate


def run_evaluations(
    model,
    tokenizer,
    tasks: tuple[str, ...],
    eval_config: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Run each task and return {task_name: result_dict}.

    eval_config is the full evaluation YAML; each task reads its own subsection.
    """
    results: dict[str, Any] = {}
    for task in tasks:
        if task == "mmlu" and not eval_config.get("mmlu", {}).get("enabled", False):
            results[task] = {"skipped": True, "reason": "mmlu.enabled is false in evaluation.yaml"}
            continue
        evaluate = load_task(task)
        results[task] = evaluate(model, tokenizer, eval_config.get(task, {}), device)
    return results
