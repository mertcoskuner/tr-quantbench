"""Per-task and per-language degradation of a quantized model against its FP16 baseline
(pure compute, no I/O).
"""

from __future__ import annotations

from typing import Mapping


def compute_degradation(
    baseline_results: Mapping,
    quantized_results: Mapping,
) -> dict:
    """Per-task / per-language baseline vs quantized comparison."""
    by_task: dict[str, dict] = {}

    for task in ("belebele", "mmlu"):
        if task not in baseline_results or task not in quantized_results:
            continue
        b_lang = baseline_results[task].get("by_language", {})
        q_lang = quantized_results[task].get("by_language", {})
        per_lang: dict[str, dict] = {}
        for lang in b_lang:
            if lang not in q_lang:
                continue
            b_acc = float(b_lang[lang].get("accuracy", 0.0))
            q_acc = float(q_lang[lang].get("accuracy", 0.0))
            per_lang[lang] = {
                "baseline": b_acc,
                "quantized": q_acc,
                "delta": b_acc - q_acc,
            }
        by_task[task] = {"by_language": per_lang}

    if "perplexity" in baseline_results and "perplexity" in quantized_results:
        b_lang = baseline_results["perplexity"].get("by_language", {})
        q_lang = quantized_results["perplexity"].get("by_language", {})
        per_lang_ppl: dict[str, dict] = {}
        for lang in b_lang:
            if lang not in q_lang:
                continue
            b_ppl = float(b_lang[lang].get("ppl", float("nan")))
            q_ppl = float(q_lang[lang].get("ppl", float("nan")))
            relative = (q_ppl - b_ppl) / b_ppl if b_ppl else float("nan")
            per_lang_ppl[lang] = {
                "baseline": b_ppl,
                "quantized": q_ppl,
                "delta": q_ppl - b_ppl,
                "relative": relative,
            }
        by_task["perplexity"] = {"by_language": per_lang_ppl}

    return {"by_task": by_task}
